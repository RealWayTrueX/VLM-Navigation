"""Paired G1 analysis on fabricated records; not navigation results."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_memory_probe import (analyze, first_divergence, main, mcnemar_exact,  # noqa: E402
                                  outcome_category)
from eval_support import append_jsonl, atomic_json, episode_key, fingerprint, sha256_file, stable_seed  # noqa: E402

EPISODES = [{'scene_id': f'mp3d/scene{i % 2}/scene{i % 2}.glb', 'episode_id': str(i)} for i in range(4)]


def metrics(category, distance=None):
    table = {'success': (1, 1, 1.5), 'stop_after_entering': (0, 1, 3.5), 'stop_never_entered_far': (0, 0, 8.0),
             'stop_never_entered_near': (0, 0, 3.5), 'limit_never_entered': (0, 0, 9.0),
             'limit_after_entering': (0, 1, 2.0)}
    success, oracle, default = table[category]
    return {'success': success, 'spl': 0.8 * success, 'oracle_success': oracle,
            'distance_to_goal': default if distance is None else distance}


def make_run(root, name, mode, episodes, seed=20260915, renderer=None):
    run = Path(root) / name
    run.mkdir()
    manifest = {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen', 'episodes': EPISODES}
    atomic_json(run / 'manifest.json', manifest)
    identity = {'manifest_sha256': sha256_file(run / 'manifest.json'), 'annotation_sha256': 'annotation',
                'config_sha256': 'config', 'model': [], 'model_integrity': None,
                'parameters': {'num_frames': 32, 'num_history': 8, 'num_future_steps': 4,
                               'model_max_length': 4096, 'seed': seed, 'memory_mode': mode}}
    if renderer is not None:  # runs from before the renderer option do not record it
        identity['parameters']['renderer'] = renderer
    signature = fingerprint(identity)
    atomic_json(run / 'run_metadata.json', {'run_id': name, 'config_fingerprint': signature, 'identity': identity})
    for index, (actions, category) in enumerate(episodes):
        ep = EPISODES[index]
        key = episode_key(ep)
        termination = 'max_episode_steps' if category.startswith('limit') else 'stop'
        row = dict(ep, episode_key=key, instruction_id=None, dataset='R2R_VLNCE_v1-3', split='val_unseen',
                   run_id=name, config_fingerprint=signature, status='completed', termination_reason=termination,
                   metrics=metrics(category), steps=len(actions), actions=actions,
                   trajectory=[{'position': [0, 0, 0]}] * (len(actions) + 1), seed=stable_seed(seed, key),
                   episode_instruction='private instruction text', elapsed_seconds=10.0,
                   inference_seconds=2.0, inference_calls=len(actions) // 4 + 1, peak_gpu_allocated_bytes=100,
                   memory_probe={'mode': mode, 'sessions': [{'step': s} for s in range(32, len(actions), 32)]})
        append_jsonl(run / f'rank_{index % 2}.jsonl', row)
    (run / 'exitcode').write_text('0\n')
    (run / 'launcher_exitcode').write_text('0\n')
    return run


def chunk(prefix, length, tail_action=1):
    return prefix + [tail_action] * (length - len(prefix) - 1) + [0]


BASE = [chunk([], 20), chunk([], 40), chunk([2] * 32, 40), [1] * 500]
BASE_CATS = ['success', 'success', 'stop_after_entering', 'limit_never_entered']


class AnalysisRules(unittest.TestCase):
    def test_outcome_partition_uses_recorded_metrics(self):
        self.assertEqual(outcome_category({'metrics': metrics('success'), 'termination_reason': 'stop'}), 'success')
        self.assertEqual(outcome_category({'metrics': metrics('stop_after_entering'), 'termination_reason': 'stop'}),
                         'stop_after_entering')
        self.assertEqual(outcome_category({'metrics': metrics('stop_never_entered_near'), 'termination_reason': 'stop'}),
                         'stop_never_entered_near')
        self.assertEqual(outcome_category({'metrics': metrics('stop_never_entered_far', 4.0),
                                           'termination_reason': 'stop'}), 'stop_never_entered_far')
        self.assertEqual(outcome_category({'metrics': metrics('stop_after_entering'),
                                           'termination_reason': 'max_episode_steps'}), 'limit_after_entering')
        with self.assertRaises(ValueError):
            outcome_category({'metrics': metrics('stop_never_entered_far'), 'termination_reason': 'crash'})

    def test_divergence_and_exact_mcnemar(self):
        self.assertIsNone(first_divergence([1, 2, 0], [1, 2, 0]))
        self.assertEqual(first_divergence([1, 2, 0], [1, 3, 0]), 1)
        self.assertEqual(first_divergence([1, 2, 0], [1, 2]), 2)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(5, 0), 0.0625)
        self.assertEqual(mcnemar_exact(1, 1), 1.0)


class PairedReport(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='memory_probe_analysis_')
        self.root = Path(self.temporary.name)
        self.baseline = make_run(self.root, 'baseline', 'uniform', list(zip(BASE, BASE_CATS)))

    def tearDown(self):
        self.temporary.cleanup()

    def probe(self, name='probe_none', mode='none', episodes=None, **kwargs):
        if episodes is None:
            episodes = [(BASE[0], 'success'),
                        (BASE[1][:35] + [3, 0], 'stop_never_entered_far'),   # diverges 3 actions after memory
                        (BASE[2], 'stop_after_entering'),                    # memory changed nothing
                        (BASE[3][:33] + [2] * 6 + [0], 'success')]           # diverges 1 action after memory
        return make_run(self.root, name, mode, episodes, **kwargs)

    def test_paired_flips_exposure_and_determinism(self):
        report = analyze(self.baseline, [self.probe()], resamples=200)
        summary = report['probes'][0]['summary']
        self.assertEqual(summary['episodes'], 4)
        self.assertEqual(summary['success_flips'], {'gained': 1, 'lost': 1, 'mcnemar_exact_p': 1.0})
        exposed = summary['memory_exposed']
        self.assertEqual(exposed['episodes'], 3)
        self.assertEqual(exposed['identical_action_sequences'], 1)
        self.assertEqual(exposed['first_divergence_after_memory']['within_first_chunk_0_3'], 2)
        self.assertEqual(summary['determinism_check']['prefix_mismatches'], 0)
        self.assertEqual(summary['category_transitions']['limit_never_entered']['success'], 1)
        self.assertEqual(summary['category_transitions']['success']['stop_never_entered_far'], 1)
        self.assertAlmostEqual(summary['metrics']['success']['paired']['delta'], 0.0)
        self.assertEqual(report['probes'][0]['memory_statistics']['sessions'], 3)  # steps 37, 40, 40

    def test_stop_endpoints_forced_stop_scoring_and_subsets(self):
        probe = self.probe()
        subset = {('scene1', '1'), ('scene1', '3'), ('scene0', '99')}
        report = analyze(self.baseline, [probe], resamples=100, subsets={'memory_critical_failures': subset})
        st = report['probes'][0]['summary']['stop_endpoints']
        # Baseline: episode 3 hit the limit (never entered, 9 m); probe: nobody hits the limit.
        self.assertEqual(st['baseline']['limit_hits'], 1)
        self.assertEqual(st['probe']['limit_hits'], 0)
        self.assertEqual(st['baseline']['stoppers'], 3)
        self.assertAlmostEqual(st['baseline']['sr_among_stoppers'], 2 / 3)
        self.assertEqual(st['baseline']['reached_goal_without_stopping'], 0)
        self.assertAlmostEqual(st['baseline']['forced_stop_sr'], 0.5)
        self.assertAlmostEqual(st['probe']['forced_stop_sr'], 0.5)
        sub = report['probes'][0]['summary']['subsets']['memory_critical_failures']
        self.assertEqual(sub['episodes'], 2)
        self.assertEqual(sub['requested'], 3)
        self.assertEqual(sub['success_flips'], {'gained': 1, 'lost': 1, 'mcnemar_exact_p': 1.0})
        text = __import__('analyze_memory_probe').markdown(report)
        self.assertIn('STOP endpoints', text)
        self.assertIn('memory_critical_failures', text)

    def test_limit_hit_inside_goal_counts_only_under_forced_stop_scoring(self):
        episodes = [(BASE[0], 'success'), (BASE[1], 'success'), (BASE[2], 'stop_after_entering'),
                    ([1] * 500, 'limit_after_entering')]
        probe = self.probe('probe_limit', 'none', episodes)  # limit episode ends 2.0 m from the goal
        report = analyze(self.baseline, [probe], resamples=50)
        st = report['probes'][0]['summary']['stop_endpoints']
        self.assertEqual(st['probe']['limit_hits'], 1)
        self.assertEqual(st['probe']['reached_goal_without_stopping'], 1)
        self.assertAlmostEqual(st['probe']['forced_stop_sr'], 0.75)
        self.assertAlmostEqual(report['probes'][0]['summary']['metrics']['success']['probe'], 0.5)

    def test_memory_critical_members_reads_public_failure_modes(self):
        from analyze_memory_probe import memory_critical_members
        members = memory_critical_members(CODE_ROOT / 'doc/analysis/failure_modes_2026-09-17.json')
        self.assertGreater(len(members), 100)
        self.assertTrue(all(isinstance(scene, str) and isinstance(ep, str) for scene, ep in members))

    def test_prefix_difference_is_reported_as_nondeterminism(self):
        changed = list(BASE[0])
        changed[10] = 3
        episodes = [(changed, 'success'), (BASE[1], 'success'), (BASE[2], 'stop_after_entering'),
                    (BASE[3], 'limit_never_entered')]
        report = analyze(self.baseline, [self.probe('probe_uniform', 'uniform', episodes)], resamples=50)
        check = report['probes'][0]['summary']['determinism_check']
        self.assertEqual(check['prefix_mismatches'], 1)
        self.assertEqual(check['unexposed_mismatches'], 1)

    def test_baseline_must_be_uniform_and_protocols_must_match(self):
        with self.assertRaisesRegex(ValueError, 'uniform'):
            analyze(self.probe(), [self.baseline], resamples=10)
        other = self.probe('probe_seed', seed=1)
        with self.assertRaisesRegex(ValueError, 'not comparable'):
            analyze(self.baseline, [other], resamples=10)
        report = analyze(self.baseline, [other], resamples=10, allow_protocol_difference=True)
        self.assertEqual(report['probes'][0]['protocol_differences'], ['parameters.seed'])

    def test_renderer_must_match_and_unrecorded_means_gpu(self):
        report = analyze(self.baseline, [self.probe('probe_gpu', renderer='gpu')], resamples=10)
        self.assertEqual(report['probes'][0]['protocol_differences'], [])
        with self.assertRaisesRegex(ValueError, 'not comparable'):
            analyze(self.baseline, [self.probe('probe_llvmpipe', renderer='llvmpipe')], resamples=10)

    def test_cli_writes_private_and_sanitized_outputs_once(self):
        probe = self.probe()
        out, public, text = self.root / 'out', self.root / 'public.json', self.root / 'public.md'
        argv = ['--baseline-run', str(self.baseline), '--probe-run', str(probe), '--output-dir', str(out),
                '--public-output', str(public), '--public-markdown', str(text), '--resamples', '50']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 0)
        self.assertNotIn('private instruction text', (out / 'report.json').read_text())
        published = public.read_text()
        self.assertNotIn('private instruction text', published)
        self.assertNotIn(str(self.root), published)
        cases = json.loads(published)['probes'][0]['cases']
        self.assertEqual(len(cases), 4)
        self.assertNotIn('episode_key', cases[0])
        self.assertIn('Determinism check', text.read_text())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(argv)



@unittest.skipUnless(__import__('shutil').which('ffmpeg') and __import__('shutil').which('ffprobe'),
                     'ffmpeg is optional for video composition')
class ComparisonVideos(unittest.TestCase):
    def test_side_by_side_holds_last_frame_and_refuses_overwrite(self):
        import subprocess
        from compose_probe_videos import frame_count, main as compose_main, video_path
        with tempfile.TemporaryDirectory(prefix='probe_videos_') as directory:
            root = Path(directory)
            key = episode_key(EPISODES[1])
            runs = []
            for name, mode, frames, size in (('base', 'uniform', 8, '64x48'), ('none', 'none', 12, '64x60')):
                run = root / name
                (run / 'videos').mkdir(parents=True)
                atomic_json(run / 'run_metadata.json', {'identity': {'parameters': {'memory_mode': mode}}})
                subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                                f'testsrc=size={size}:rate=6', '-frames:v', str(frames), '-pix_fmt', 'yuv420p',
                                str(video_path(run, key))], check=True)
                runs.append(run)
            out = root / 'out'
            argv = ['--baseline-run', str(runs[0]), '--probe-run', str(runs[1]), '--output-dir', str(out),
                    '--episode-key', key, '--height', '60']
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compose_main(argv), 0)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest[0]['columns_left_to_right'], ['uniform', 'none'])
            self.assertEqual(manifest[0]['source_frame_counts'], [8, 12])
            self.assertEqual(frame_count(out / manifest[0]['file']), 12)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                compose_main(argv)

    def test_column_titles_draw_a_header_and_tags_name_the_columns(self):
        import subprocess
        from compose_probe_videos import FONT, HEADER, main as compose_main, video_path
        filters = subprocess.run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True).stdout
        if ' drawtext ' not in filters or not FONT.exists():
            self.skipTest('drawtext and the DejaVu font are optional')
        with tempfile.TemporaryDirectory(prefix='probe_videos_') as directory:
            root = Path(directory)
            key = episode_key(EPISODES[1])
            runs = []
            for name in ('base', 'tuned'):
                run = root / name
                (run / 'videos').mkdir(parents=True)
                atomic_json(run / 'run_metadata.json', {'identity': {'parameters': {'memory_mode': 'uniform'}}})
                subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                                'testsrc=size=80x60:rate=6', '-frames:v', '6', '-pix_fmt', 'yuv420p',
                                str(video_path(run, key))], check=True)
                runs.append(run)
            argv = ['--baseline-run', str(runs[0]), '--probe-run', str(runs[1]), '--episode-key', key,
                    '--height', '60', '--column-title', 'Baseline: released', '--column-title', 'Fine-tuned, 3 rounds']
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                compose_main(argv + ['--output-dir', str(root / 'bad'), '--column-tag', 'base'])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compose_main(argv + ['--output-dir', str(root / 'out'), '--column-tag', 'base',
                                                      '--column-tag', 'tuned']), 0)
            item = json.loads((root / 'out' / 'manifest.json').read_text())[0]
            self.assertEqual(item['columns_left_to_right'], ['base', 'tuned'])
            self.assertEqual(item['column_titles'], ['Baseline: released', 'Fine-tuned, 3 rounds'])
            self.assertTrue(item['file'].endswith('_base_vs_tuned.mp4'))
            height = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                              'stream=height', '-of', 'csv=p=0', str(root / 'out' / item['file'])],
                                             text=True)
            self.assertEqual(int(height), 60 + HEADER)


class ComparisonVideoGraph(unittest.TestCase):
    def test_titles_add_a_header_bar_above_each_column_only_when_given(self):
        from compose_probe_videos import HEADER, filter_graph
        plain = filter_graph(2, 60)
        self.assertNotIn('drawtext', plain)
        self.assertTrue(plain.endswith('[v0][v1]hstack=inputs=2[out]'))
        titled = filter_graph(2, 60, ['/t/a.txt', '/t/b.txt'], font='/f.ttf')
        self.assertEqual(titled.count('drawtext'), 2)
        self.assertIn(f'pad=iw:ih+{HEADER}:0:{HEADER}', titled)
        self.assertIn("textfile='/t/b.txt'", titled)


if __name__ == '__main__':
    unittest.main()
