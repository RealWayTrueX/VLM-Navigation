"""Episode selection, parts, resuming and LoRA targets of the DAgger round (DL record)."""
import gzip
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'integrations/streamvln/training'))
import adaptive_dagger  # noqa: E402
import collect_dagger  # noqa: E402
import dl_common  # noqa: E402
import generate_expert  # noqa: E402
import mix_folders  # noqa: E402
import select_train_episodes  # noqa: E402


def episode(house, episode_id):
    return {'episode_id': episode_id, 'scene_id': f'mp3d/{house}/{house}.glb', 'trajectory_id': episode_id}


class ExpertTargets(unittest.TestCase):
    TOKENS = {0: 10, 1: 11, 2: 12, 3: 13}

    def test_only_the_targets_of_action_tokens_change(self):
        # 11 in a human turn is ignored by the loss (-100); 99 closes an assistant turn
        labels = [-100, -100, 11, 11, 99, -100, 12, 99]
        self.assertEqual(dl_common.expert_targets(labels, [3, 1, 0], self.TOKENS, -100),
                         [-100, -100, 13, 11, 99, -100, 10, 99])

    def test_a_sample_must_hold_one_action_token_per_target(self):
        with self.assertRaises(ValueError):
            dl_common.expert_targets([11, 12, 99], [1], self.TOKENS, -100)

    def test_dataset_uses_the_expert_only_for_rollouts_that_record_it(self):
        class Tensor(list):
            def tolist(self):
                return list(self)

            def new_tensor(self, values):
                return Tensor(values)

        class Tokenizer:
            def encode(self, text):
                return {'STOP': [10], 'F': [11], 'L': [12], 'R': [13]}[text]

        class Upstream:
            tokenizer = Tokenizer()
            idx2actions = {'0': 'STOP', '1': 'F', '2': 'L', '3': 'R'}
            # one rollout with a dropped initial turn (valid_idx 1), and one expert trajectory
            nav_data = [{'actions': [-1, 2, 1, 1], 'expert_actions': [-1, 2, 3, 1]}, {'actions': [-1, 1]}]
            data_list = [(0, 0, 0, 1), (1, 0, 0, 0)]

            def __getitem__(self, i):
                if i == 0:  # actions after valid_idx: 1, 1, then the final STOP
                    return Tensor([5, 11, 11, 10]), Tensor([-100, 11, 11, 10]), 'images', Tensor([0, 1, 2]), 'task'
                return Tensor([5, 11, 10]), Tensor([-100, 11, 10]), 'images', Tensor([0, 1]), 'task'

        data = dl_common.with_expert_targets(Upstream, -100)()
        ids, labels, *_ = data[0]
        self.assertEqual(list(ids), [5, 11, 11, 10])  # the dialogue keeps what was executed
        self.assertEqual(list(labels), [-100, 13, 11, 10])  # the targets are the expert's
        self.assertEqual(list(data[1][1]), [-100, 11, 10])


class AdaptiveCollector(unittest.TestCase):
    SOURCE = ''.join(old for old, _ in adaptive_dagger.PATCHES)

    def test_every_change_applies(self):
        patched = adaptive_dagger.patched_source(self.SOURCE)
        self.assertIn('1.0 - self.args.adaptive_alpha ** (step_id / max(1, ref_actions_len))', patched)
        self.assertIn('expert_actions.append(expert_action)', patched)
        self.assertNotIn('accumulated_error > 12', patched)
        self.assertNotIn('RELATIVE_PATH_LENGTH_THRESHOLD', patched)

    def test_a_missing_or_repeated_anchor_fails(self):
        with self.assertRaises(ValueError):
            adaptive_dagger.patched_source(self.SOURCE.replace('        actions = [-1]\n', ''))
        with self.assertRaises(ValueError):
            adaptive_dagger.patched_source(self.SOURCE + '            actions.append(action)\n')


class Parts(unittest.TestCase):
    def test_parts_cover_every_episode_once_in_house_order(self):
        episodes = [episode('b', 3), episode('a', 10), episode('b', 1), episode('a', 2), episode('c', 7)]
        parts = [dl_common.part(episodes, i, 3) for i in (1, 2, 3)]
        ids = [[e['episode_id'] for e in p] for p in parts]
        self.assertEqual(ids, [[2, 10], [1], [3, 7]])
        self.assertEqual(sorted(i for p in ids for i in p), [1, 2, 3, 7, 10])

    def test_part_is_parsed_and_checked(self):
        self.assertEqual(dl_common.parse_part('2/24'), (2, 24))
        for text in ('0/3', '4/3', '1-3', '1/'):
            with self.assertRaises(ValueError):
                dl_common.parse_part(text)

    def test_done_ids_ignore_a_cut_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'summary.json'
            path.write_text('{"id": 4, "actions": []}\n{"id": 9, "act')
            self.assertEqual(dl_common.done_ids(path, 'id'), {'4'})
            self.assertEqual(dl_common.done_ids(Path(d) / 'missing.json', 'id'), set())
            self.assertEqual([e['episode_id'] for e in dl_common.remaining([episode('a', 4), episode('a', 9)], {'4'})],
                             [9])

    def test_budget(self):
        self.assertFalse(dl_common.budget_exceeded(100.0, 159.0, 60))
        self.assertTrue(dl_common.budget_exceeded(100.0, 160.0, 60))

    def test_dataset_files_are_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            data = {'episodes': [episode('a', 1)], 'instruction_vocab': {'word_list': []}}
            dl_common.write_dataset(data, Path(d) / 'x.json.gz')
            dl_common.write_dataset(data, Path(d) / 'y.json.gz')
            self.assertEqual((Path(d) / 'x.json.gz').read_bytes(), (Path(d) / 'y.json.gz').read_bytes())
            self.assertEqual(dl_common.read_dataset(Path(d) / 'x.json.gz'), data)


class LoraTargets(unittest.TestCase):
    def test_only_language_model_projections(self):
        names = {
            'base_model.model.model.layers.0.self_attn.q_proj': True,
            'base_model.model.model.layers.27.mlp.down_proj': True,
            'base_model.model.model.layers.3.self_attn.o_proj': True,
            'base_model.model.model.vision_tower.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj': False,
            'base_model.model.model.mm_projector.0': False,
            'base_model.model.model.vision_resampler.k_proj': False,
            'base_model.model.lm_head': False,
            'base_model.model.model.layers.0.self_attn.rotary_emb': False,
        }
        for name, expected in names.items():
            self.assertEqual(bool(re.fullmatch(dl_common.LM_TARGETS, name)), expected, name)


class Selection(unittest.TestCase):
    def test_keeps_houses_on_disk_and_reports_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            dataset = {'episodes': [episode('a', 1), episode('b', 2), episode('c', 3), episode('a', 4)],
                       'instruction_vocab': {}}
            archive = d / 'R2R_VLNCE_v1-3.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(select_train_episodes.MEMBER, gzip.compress(json.dumps(dataset).encode()))
            for house in ('a', 'c'):
                (d / 'scenes' / house).mkdir(parents=True)
            select_train_episodes.main(['--archive', str(archive), '--scenes', str(d / 'scenes'),
                                        '--output', str(d / 'out')])
            kept = dl_common.read_dataset(d / 'out/train/train.json.gz')
            self.assertEqual([e['episode_id'] for e in kept['episodes']], [1, 3, 4])
            self.assertIn('instruction_vocab', kept)
            summary = json.loads((d / 'out/train/selection.json').read_text())
            self.assertEqual((summary['episodes_kept'], summary['episodes_left_out'], summary['houses_left_out']),
                             (3, 1, {'b': 1}))


class Resuming(unittest.TestCase):
    def test_expert_annotations_come_from_every_summary_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'summary.json'
            rows = [{'id': 7, 'video': 'images/a_r2r_000007', 'instructions': ['go'], 'actions': [-1, 1, 1],
                     'trajectory_id': 7, 'scene_id': 'a'},
                    {'id': 2, 'video': 'images/a_r2r_000002', 'instructions': ['turn'], 'actions': [-1, 2],
                     'trajectory_id': 2, 'scene_id': 'a'}]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows) + '{"id": 3')
            self.assertEqual(generate_expert.annotations_from_summary(path),
                             [{'id': 2, 'video': 'images/a_r2r_000002', 'instructions': ['turn'], 'actions': [-1, 2]},
                              {'id': 7, 'video': 'images/a_r2r_000007', 'instructions': ['go'],
                               'actions': [-1, 1, 1]}])

    def test_dagger_episode_done_only_with_its_annotation_if_kept(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            results = [{'scene': 'a', 'episode_id': '5', 'save': 0}, {'scene': 'a', 'episode_id': '6', 'save': 1},
                       {'scene': 'b', 'episode_id': '7', 'save': 1}]
            (out / 'result.json').write_text(''.join(json.dumps(r) + '\n' for r in results))
            (out / 'annotations_0.json').write_text(json.dumps([{'video': 'images/a_r2r_000006'}]))
            for name in ('a_r2r_000006', 'b_r2r_000007'):
                (out / 'images' / name / 'rgb').mkdir(parents=True)
            done, annotated = collect_dagger.done_episodes(out, 'r2r')
            self.assertEqual(done, {'5', '6'})
            self.assertEqual([p.name for p in collect_dagger.stale_folders(out, annotated)], ['b_r2r_000007'])

    def test_expert_lengths_merge_every_part(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, rows in (('part_001_of_002', [{'id': 1, 'video': 'v1', 'instructions': [], 'actions': [-1, 1]}]),
                               ('part_002_of_002', [{'id': 2, 'video': 'v2', 'instructions': [], 'actions': [-1]}])):
                (root / name).mkdir()
                (root / name / 'annotations.json').write_text(json.dumps(rows))
            self.assertEqual(collect_dagger.expert_lengths(root, root / 'gt.json'), 2)
            self.assertEqual(json.loads((root / 'gt.json').read_text()),
                             [{'id': 1, 'actions': [-1, 1]}, {'id': 2, 'actions': [-1]}])


class Mixing(unittest.TestCase):
    def test_segments_as_the_dataset_counts_them(self):
        self.assertEqual([mix_folders.segments(n) for n in (3, 4, 31, 32, 33, 64, 65)], [0, 1, 1, 1, 2, 2, 3])

    def test_repeat_balances_up_to_eight(self):
        self.assertEqual([mix_folders.repeat(e, d) for e, d in ((20000, 1500), (1000, 900), (1000, 3000), (500, 0))],
                         [8, 1, 1, 0])

    def test_dagger_folders_are_listed_repeatedly_after_all_parts_finish(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def part(source, name, lengths):
                (root / source / name).mkdir(parents=True)
                rows = [{'id': i, 'video': f'v{i}', 'instructions': [], 'actions': [-1] * n} for i, n in enumerate(lengths)]
                (root / source / name / 'annotations.json').write_text(json.dumps(rows))
            part('expert', 'part_001_of_002', [40, 40, 40])
            part('expert', 'part_002_of_002', [70])
            part('dagger', 'part_001_of_001', [40])
            args = ['--expert', str(root / 'expert'), '--dagger', str(root / 'dagger'), '--expert-parts', '2',
                    '--dagger-parts', '1', '--summary', str(root / 'mix.json')]
            import contextlib, io
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                mix_folders.main(args)
            listing = out.getvalue().strip().split(',')
            self.assertEqual([Path(f).parent.name for f in listing], ['dagger'] * 5 + ['expert'] * 2)
            summary = json.loads((root / 'mix.json').read_text())
            self.assertEqual((summary['expert_segments'], summary['dagger_segments'], summary['dagger_repeat']), (9, 2, 5))
            part('dagger2', 'part_001_of_001', [40, 40])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                mix_folders.main(args + ['--dagger', str(root / 'dagger2')])  # both rounds: 6 segments, r = 2
            listing = out.getvalue().strip().split(',')
            self.assertEqual([Path(f).parent.name for f in listing], ['dagger', 'dagger2'] * 2 + ['expert'] * 2)
            summary = json.loads((root / 'mix.json').read_text())
            self.assertEqual((summary['dagger_trajectories'], summary['dagger_segments'], summary['dagger_repeat']), (3, 6, 2))
            (root / 'dagger' / 'part_002_of_002').mkdir()
            with self.assertRaises(SystemExit):
                mix_folders.main(args[:7] + ['2'] + args[8:])


if __name__ == '__main__':
    unittest.main()
