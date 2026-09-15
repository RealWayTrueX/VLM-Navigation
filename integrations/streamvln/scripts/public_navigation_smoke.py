#!/usr/bin/env python3
"""Unscored real public-scene StreamVLN model/simulator loop diagnostic.

This is modified_config: a hand-written public-scene instruction and a 48-step
limit, not an R2R episode. It invokes the existing VLNEvaluator._eval_episode;
the policy, prompt, observation processing, action parser, and STOP handling
are inherited. Goal measurements are disabled and no SR/SPL is calculated.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
sys.path[:0] = [str(ROOT / 'src/StreamVLN'), str(ROOT / 'src/StreamVLN/streamvln'), str(Path(__file__).resolve().parent)]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Initialize a real Habitat Env and verify sensor values, without loading a policy')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'weights/streamvln_v1_3')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/vln_r2r.yaml')
    parser.add_argument('--observation', type=Path, default=ROOT / 'outputs/demos/public_render_gpu1/observation_step_000.npz')
    parser.add_argument('--scene', type=Path, default=ROOT / 'data/public/habitat-test-scenes_v1.0/skokloster-castle.glb')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/public_navigation_diagnostic')
    parser.add_argument('--instruction', default='Turn left, then move forward and stop.')
    parser.add_argument('--max-steps', type=int, default=48)
    parser.add_argument('--seed', type=int, default=20260915)
    parser.add_argument('--sim-gpu-id', type=int, default=0)
    parser.add_argument('--expected-physical-gpu', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 48:
        parser.error('Public diagnostic is bounded to 1-48 steps')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'result.json').exists():
        parser.error('Choose a new output directory to preserve previous diagnostic evidence')
    if not args.prepare_only and (args.output_dir / 'trace_public.jsonl').exists():
        parser.error('An earlier policy trace exists; use a new directory for another diagnostic attempt')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    report = {
        'test': 'public_scene_model_simulator_loop', 'r2r_benchmark': False,
        'experiment_type': 'modified_config', 'status': 'started',
        'instruction': args.instruction, 'instruction_source': 'Hand-written installation diagnostic',
        'max_episode_steps': args.max_steps, 'official_max_episode_steps': 500,
        'model_policy': 'Existing VLNEvaluator._eval_episode, unchanged by this script',
        'scoring': 'Disabled; public scene has no R2R reference goal or benchmark success labels',
        'scene': str(args.scene), 'seed': args.seed, 'model_dir': str(args.model_dir),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'habitat_gpu_device_id': args.sim_gpu_id,
    }
    env, evaluator = None, None
    total_start = time.perf_counter()
    try:
        import habitat
        import numpy as np
        import torch
        from habitat.core.dataset import Dataset
        from habitat.tasks.vln.vln import VLNEpisode, InstructionData
        from habitat_baselines.config.default import get_config
        from habitat_extensions import measures  # register official measurement configs
        from omegaconf import OmegaConf
        from export_demo import StreamVideoWriter, label_frame, verify_video
        from render_smoke import gl_identity, gpu_process_identity

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(0)
        recorded = np.load(args.observation, allow_pickle=False)
        config = get_config(str(args.config))
        with habitat.config.read_write(config):
            config.habitat.seed = args.seed
            config.habitat.environment.max_episode_steps = args.max_steps
            config.habitat.simulator.habitat_sim_v0.gpu_device_id = args.sim_gpu_id
            config.habitat.task.measurements = {}
            config.habitat.dataset.split = 'public_diagnostic'
        episode = VLNEpisode(
            episode_id='public_installation_000', scene_id=str(args.scene),
            start_position=recorded['agent_position'].astype(float).tolist(),
            start_rotation=recorded['agent_rotation_xyzw'].astype(float).tolist(),
            goals=[], reference_path=[], trajectory_id=0,
            instruction=InstructionData(instruction_text=args.instruction, instruction_tokens=None),
        )
        dataset = Dataset()
        dataset.episodes = [episode]
        if not args.prepare_only:
            import transformers
            from model.stream_video_vln import StreamVLNForCausalLM
            from streamvln_eval import VLNEvaluator
            model_start = time.perf_counter()
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(args.model_dir), model_max_length=4096, padding_side='right', local_files_only=True)
            model_config = transformers.AutoConfig.from_pretrained(str(args.model_dir), local_files_only=True)
            model = StreamVLNForCausalLM.from_pretrained(
                str(args.model_dir), attn_implementation='flash_attention_2',
                torch_dtype=torch.bfloat16, config=model_config,
                low_cpu_mem_usage=False, local_files_only=True)
            model.model.num_history = 8
            model.requires_grad_(False)
            model.to(0)
            model.eval()
            model.reset(1)
            model.reset_for_env(0)
            report['model_load_seconds'] = time.perf_counter() - model_start
            eval_args = SimpleNamespace(local_rank=0, sim_gpu_id=args.sim_gpu_id,
                                        save_video=False, num_frames=32, num_history=8, num_future_steps=4)
            evaluator = VLNEvaluator(config_path=str(args.config), split='public_diagnostic',
                                     env_num=1, output_path=str(args.output_dir),
                                     model=model, tokenizer=tokenizer, args=eval_args)
            # The constructor adds task visualization measurements. Use the
            # separately resolved public config without any goal metrics.
            evaluator.config = config
            evaluator.video_writer = None
            evaluator.trace_path = args.output_dir / 'trace_public.jsonl'
            config_dict = OmegaConf.to_container(config, resolve=True)
            signature = hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()
            evaluator.active_episode = dict(
                run_id=args.output_dir.name, config_fingerprint=signature,
                episode_key='habitat_public_installation/public_installation_000',
                scene_id=str(args.scene), episode_id=episode.episode_id, instruction_id=None,
                seed=args.seed, rank=0, dataset='habitat_public_installation',
                split='public_diagnostic', steps=0, actions=[], trajectory=[],
                episode_instruction=args.instruction, save_video=True,
            )
        report['resolved_config'] = OmegaConf.to_container(config, resolve=True)
        begin_env = time.perf_counter()
        env = habitat.Env(config=config, dataset=dataset)
        # Match the evaluator's per-episode reseeding after model/environment
        # construction, including its randomized prompt conjunction selection.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        env.seed(args.seed)
        env.current_episode = episode
        observation = env.reset()
        report['environment_initialize_reset_seconds'] = time.perf_counter() - begin_env
        report['opengl'] = gl_identity()
        report['gpu_processes'] = gpu_process_identity()
        graphics_ids = {p['physical_minor_number'] for p in report['gpu_processes'] if p['type'] in {'G', 'C+G'}}
        if report['opengl'].get('vendor') != 'NVIDIA Corporation' or str(args.expected_physical_gpu) not in graphics_ids:
            raise RuntimeError('Expected NVIDIA physical rendering GPU could not be verified')
        report['sensor_shapes'] = {key: list(value.shape) for key, value in observation.items() if isinstance(value, np.ndarray)}
        report['initial_observation_matches_saved_raw_rgb'] = bool(np.array_equal(observation['rgb'], recorded['rgb']))
        report['initial_depth_matches_saved_normalized'] = bool(np.allclose(observation['depth'], recorded['depth_normalized'], atol=1e-6))
        report['initial_gps'] = observation['gps'].tolist()
        report['initial_compass'] = observation['compass'].tolist()
        if not report['initial_observation_matches_saved_raw_rgb'] or not report['initial_depth_matches_saved_normalized']:
            raise RuntimeError('Habitat-Lab Env sensors differ from the saved raw simulator observation')
        np.savez_compressed(args.output_dir / 'initial_habitat_env_observation.npz',
                            **{key: value for key, value in observation.items() if isinstance(value, np.ndarray)})
        if args.prepare_only:
            report['status'] = 'prepared_environment_only'
            report['policy_executed'] = False
            write_json(args.output_dir / 'preparation.json', report)
            print(json.dumps(report, indent=2))
            return

        class ObservedEnv:
            """Transparent instrumentation: forwards each policy action once."""
            def __init__(self, original, writer, log):
                self.original, self.writer, self.log = original, writer, log
                self.steps = 0
                self.previous = None

            def __getattr__(self, name):
                return getattr(self.original, name)

            def capture(self, obs, action):
                rgb = obs['rgb']
                state = self.original.sim.get_agent_state()
                row = {'step': self.steps, 'action': action,
                       'position': state.position.tolist(),
                       'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
                       'rgb_change_mae': None if self.previous is None else float(np.abs(rgb.astype(float) - self.previous).mean()),
                       'episode_over': bool(self.original.episode_over)}
                self.log.write(json.dumps(row) + '\n')
                self.log.flush()
                label = {None: 'START', 0: 'STOP', 1: 'MOVE FORWARD', 2: 'TURN LEFT', 3: 'TURN RIGHT'}[action]
                terminal = []
                if self.original.episode_over:
                    ending = 'STOP executed' if action == 0 else 'public diagnostic step limit' if self.steps >= args.max_steps else 'environment ended'
                    terminal = [f'END: {ending} | unscored']
                frame = label_frame(rgb, [
                    'PUBLIC MODEL LOOP | NOT R2R BENCHMARK',
                    f'modified_config: maximum {args.max_steps} steps | unscored',
                    args.instruction,
                    f'Step {self.steps}: {label} | display 6 fps',
                ] + terminal)
                self.writer.write(frame)
                self.previous = rgb.astype(float)

            def step(self, action):
                obs = self.original.step(action)
                self.steps += 1
                self.capture(obs, int(action))
                return obs

        video = args.output_dir / 'public_model_loop_not_r2r.mp4'
        height, width = observation['rgb'].shape[:2]
        loop_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(0)
        with StreamVideoWriter(video, width, height, 6) as writer, (args.output_dir / 'observations.jsonl').open('w') as obslog:
            instrumented = ObservedEnv(env, writer, obslog)
            instrumented.capture(observation, None)
            intrinsic = evaluator.get_intrinsic_matrix(evaluator.sim_sensors_config.rgb_sensor)
            result = evaluator._eval_episode(instrumented, episode, 0, observation, intrinsic)
        result.pop('metrics', None)
        report.update(result)
        report.update({
            'status': 'diagnostic_completed', 'policy_executed': True,
            'scoring': 'Disabled; no SR, failure rate, SPL, or benchmark goal metrics computed',
            'video_path': str(video), 'video_verification': verify_video(video),
            'loop_wall_seconds': time.perf_counter() - loop_start,
            'loop_wall_timing_scope': 'Policy loop, simulator stepping, MP4 encoding, full decode verification, and inspection-frame extraction',
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(0),
            'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(0),
            'total_wall_seconds': time.perf_counter() - total_start,
        })
        write_json(args.output_dir / 'result.json', report)
        print(json.dumps(report, indent=2))
    except Exception as exc:
        report.update(status='technical_error', error_type=type(exc).__name__,
                      error_message=str(exc), traceback=traceback.format_exc())
        write_json(args.output_dir / 'error.json', report)
        raise
    finally:
        if evaluator is not None and evaluator.video_writer is not None:
            evaluator.video_writer.close()
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
