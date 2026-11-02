#!/usr/bin/env python3
"""DAgger trajectories of the DL record (DL-D) with upstream StreamVLN's collector, in resumable parts.

Part I of K of the selected train episodes (ordered by house) goes to <output>/part_III_of_KKK. As upstream's
streamvln_dagger.py does, the released checkpoint is loaded, upstream's VLNEvaluator supplies the prompt and
the preprocessing, and StreamVLNDAggerCollector.update_dataset walks the episodes with dagger_p 0. The
wrapper adds only what a single process on a shared GPU needs: a one-process process group, the arguments
the collector and the evaluator read, the absolute scene folder, and resuming. The video measurements
(top-down map, collisions) are dropped, since no video is saved; they do not enter the trajectories.
An episode counts as done when upstream wrote its line in result.json and, if it was kept, its entry in
annotations_0.json (written after every kept episode, commit_freq 1). Image folders of kept episodes without
an entry are removed before the episodes are collected again.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import parse_part, part, read_dataset, remaining, write_dataset  # noqa: E402


def video_of(scene, dataset, episode_id):
    return f'images/{scene}_{dataset}_{int(episode_id):06d}'


def done_episodes(out, dataset):
    """Episodes finished in earlier jobs of this part: a result line, and an annotation entry if kept."""
    annotated = set()
    path = out / 'annotations_0.json'
    if path.exists():
        annotated = {row['video'] for row in json.loads(path.read_text())}
    done = set()
    results = out / 'result.json'
    for line in results.read_text().splitlines() if results.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row['save'] or video_of(row['scene'], dataset, row['episode_id']) in annotated:
            done.add(str(row['episode_id']))
    return done, annotated


def stale_folders(out, annotated):
    """Image folders that no annotation entry refers to: kept episodes cut off before their entry was written."""
    images = out / 'images'
    if not images.exists():
        return []
    return [p for p in sorted(images.iterdir()) if f'images/{p.name}' not in annotated]


def expert_lengths(expert_root, target):
    """Upstream reads each episode's expert action count from a list of {'id', 'actions'}; built from DL-E's parts."""
    rows = []
    for path in sorted(Path(expert_root).glob('part_*/annotations.json')):
        rows += [{'id': r['id'], 'actions': r['actions']} for r in json.loads(path.read_text())]
    target.write_text(json.dumps(rows))
    return len(rows)


def collector_args(args, out, shard, gt):
    """The attributes upstream's collector and evaluator read from their argparse namespace."""
    return SimpleNamespace(
        local_rank=0, model_path=str(args.model), habitat_config_path=str(args.config), eval_split='train',
        output_path=str(out), num_future_steps=4, num_frames=32, save_video=False, num_history=8,
        model_max_length=4096, dagger_p=0.0, dagger_update_size=10 ** 9, dagger_commit_freq=1,
        dagger_dataset='R2R', force_expert=False, dagger_data_it=0, dagger_output_path=str(out),
        dagger_data_path=str(shard), dagger_gt_annotations_path=str(gt), dagger_save_video=False,
        world_size=1, rank=0, gpu=0, device='cuda', sim_gpu_id=0, adaptive_alpha=args.adaptive_alpha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', required=True, type=Path, help='clean StreamVLN checkout')
    parser.add_argument('--config', required=True, type=Path, help="habitat config, upstream's config/vln_dagger.yaml")
    parser.add_argument('--scenes-dir', required=True, type=Path, help='folder that holds mp3d/')
    parser.add_argument('--data', required=True, type=Path, help='train.json.gz of select_train_episodes.py')
    parser.add_argument('--expert', required=True, type=Path, help='output folder of generate_expert.py')
    parser.add_argument('--model', required=True, type=Path, help='released StreamVLN checkpoint')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--part', required=True, help='I/K')
    parser.add_argument('--adaptive-alpha', type=float, default=None,
                        help='use the changed collector of adaptive_dagger.py with this decay (DL5 record)')
    args = parser.parse_args(argv)
    index, count = parse_part(args.part)
    out = args.output / f'part_{index:03d}_of_{count:03d}'
    out.mkdir(parents=True, exist_ok=True)
    dataset = read_dataset(args.data)
    episodes = part(dataset['episodes'], index, count)
    done, annotated = done_episodes(out, 'r2r')
    todo = remaining(episodes, done)
    stale = stale_folders(out, annotated)
    print(json.dumps({'part': args.part, 'episodes': len(episodes), 'to_do': len(todo),
                      'stale_image_folders': len(stale)}), flush=True)
    for folder in stale:
        shutil.rmtree(folder)
    if todo:
        shard = out / 'todo.json.gz'
        write_dataset(dict(dataset, episodes=todo), shard)
        gt = out / 'expert_lengths.json'
        print(json.dumps({'expert_annotations': expert_lengths(args.expert, gt)}), flush=True)
        run(collector_args(args, out, shard, gt), args.upstream, args.scenes_dir, out)
    done, _ = done_episodes(out, 'r2r')
    finished = done & {str(e['episode_id']) for e in episodes}
    kept = len(json.loads((out / 'annotations.json').read_text())) if (out / 'annotations.json').exists() else 0
    print(json.dumps({'part': args.part, 'episodes': len(episodes), 'finished': len(finished), 'kept': kept}),
          flush=True)


def run(cargs, upstream, scenes_dir, out):
    sys.path[:0] = [str(upstream), str(upstream / 'streamvln')]
    import torch
    import torch.distributed as dist
    import transformers
    from habitat.config import read_write
    from model.stream_video_vln import StreamVLNForCausalLM
    if cargs.adaptive_alpha is None:
        from streamvln_dagger import StreamVLNDAggerCollector
    else:
        from adaptive_dagger import load_collector
        StreamVLNDAggerCollector = load_collector(upstream)
    from streamvln_eval import VLNEvaluator

    init = out / 'process_group'
    init.unlink(missing_ok=True)
    dist.init_process_group('gloo', init_method=f'file://{init}', rank=0, world_size=1)
    tokenizer = transformers.AutoTokenizer.from_pretrained(cargs.model_path, model_max_length=cargs.model_max_length,
                                                           padding_side='right')
    config = transformers.AutoConfig.from_pretrained(cargs.model_path)
    model = StreamVLNForCausalLM.from_pretrained(cargs.model_path, attn_implementation='flash_attention_2',
                                                 torch_dtype=torch.bfloat16, config=config, low_cpu_mem_usage=False)
    model.model.num_history = cargs.num_history
    model.requires_grad_(False)
    model.to(cargs.local_rank)
    model.eval()
    model.reset(1)
    evaluator = VLNEvaluator(config_path=cargs.habitat_config_path, split=cargs.eval_split, env_num=1,
                             output_path=cargs.output_path, model=model, tokenizer=tokenizer, epoch=0, args=cargs)
    collector = StreamVLNDAggerCollector(args=cargs, rank=0, world_size=1)
    with read_write(collector.config):
        collector.config.habitat.dataset.scenes_dir = str(scenes_dir)
        for name in ('top_down_map', 'collisions'):
            collector.config.habitat.task.measurements.pop(name, None)
    collector.update_dataset(evaluator=evaluator)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
