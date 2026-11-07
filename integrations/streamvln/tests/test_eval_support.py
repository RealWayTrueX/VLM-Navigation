"""Synthetic record/AST checks only: these are not navigation benchmark runs."""
import ast
import copy
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_support import (append_jsonl, atomic_json, completed_keys, episode_key,
                          load_manifest, stable_seed, valid_completed, read_records, prepare_run, scene_grouped_keys, stable_model_integrity, fingerprint)
from summarize_results import summarize


class EvaluationRecords(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / 'tmp')
        self.run = Path(self.temporary.name)
        self.manifest = {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                         'episodes': [{'scene_id': f'mp3d/scene{i%2}/scene{i%2}.glb',
                                       'episode_id': str(i)} for i in range(5)]}
        atomic_json(self.run / 'manifest.json', self.manifest)
        atomic_json(self.run / 'run_metadata.json', {'run_id': 'synthetic', 'config_fingerprint': 'test-fingerprint'})
        self.keys = [episode_key(ep) for ep in self.manifest['episodes']]

    def tearDown(self):
        self.temporary.cleanup()

    def completion(self, index, success=1):
        ep = self.manifest['episodes'][index]
        return dict(ep, episode_key=self.keys[index], dataset=self.manifest['dataset'],
                    split=self.manifest['split'], run_id='synthetic', instruction_id=None,
                    config_fingerprint='test-fingerprint', status='completed',
                    termination_reason='stop', metrics={'success': success, 'spl': 0.5 * success,
                    'oracle_success': 1, 'distance_to_goal': 1.5 if success else 4.5},
                    steps=2, actions=[1, 0], trajectory=[{'position': [0, 0, 0]}] * 3,
                    seed=stable_seed(20260915, self.keys[index]), episode_instruction='Move and stop')

    def test_unbalanced_ranks_weighted_merge_and_duplicate(self):
        for index in range(5):
            append_jsonl(self.run / f'rank_{index%2}.jsonl', self.completion(index, index != 0))
        append_jsonl(self.run / 'rank_0.jsonl', self.completion(0, 0))
        result = summarize(self.run)
        self.assertEqual(result['expected'], 5)
        self.assertEqual(result['completed'], 5)
        self.assertEqual(result['metrics']['sr'], 0.8)
        self.assertEqual(result['coverage'], 1)
        self.assertEqual(len(result['duplicate_completed']), 1)
        self.assertTrue(result['ready_for_full_claim'])

    def test_partial_error_recovery_and_bad_tail(self):
        append_jsonl(self.run / 'rank_0.jsonl', self.completion(0))
        failed = dict(self.completion(1), status='technical_error', error_type='cuda_oom')
        append_jsonl(self.run / 'rank_1.jsonl', failed)
        append_jsonl(self.run / 'rank_0.jsonl', dict(self.completion(2), status='started'))
        with (self.run / 'rank_0.jsonl').open('a') as stream:
            stream.write('{"truncated":')
        wrong = dict(self.completion(3), config_fingerprint='different')
        append_jsonl(self.run / 'rank_0.jsonl', wrong)
        partial = summarize(self.run)
        self.assertEqual((partial['completed'], partial['technical_error'], partial['missing'], partial['incomplete']), (1, 1, 2, 1))
        self.assertEqual(len(partial['record_problems']), 2)
        self.assertEqual(completed_keys(self.run, 'test-fingerprint'), {self.keys[0]})
        append_jsonl(self.run / 'rank_1.jsonl', self.completion(1))
        resumed = summarize(self.run)
        self.assertEqual(resumed['technical_error'], 0)
        self.assertEqual(resumed['technical_error_attempts'], 1)
        self.assertEqual(resumed['completed'], 2)
        self.assertEqual(len(completed_keys(self.run, 'test-fingerprint')), 2)

    def test_invalid_completion_never_skipped(self):
        for metric in ('success', 'spl', 'oracle_success', 'distance_to_goal'):
            row = self.completion(0)
            row['metrics'][metric] = float('nan')
            self.assertFalse(valid_completed(row, 'test-fingerprint'))
        row = self.completion(0)
        row['trajectory'] = []
        self.assertFalse(valid_completed(row, 'test-fingerprint'))
        row = self.completion(0)
        row['actions'] = [5, 0]
        self.assertFalse(valid_completed(row, 'test-fingerprint'))
        row = self.completion(0)
        row['metrics']['spl'] = 1.5
        self.assertFalse(valid_completed(row, 'test-fingerprint'))

    def test_conflicting_repeats_are_flagged_not_selected_for_success(self):
        append_jsonl(self.run / 'rank_0.jsonl', self.completion(0, 0))
        append_jsonl(self.run / 'rank_1.jsonl', self.completion(0, 1))
        result = summarize(self.run)
        self.assertEqual(result['metrics']['sr'], 0)
        self.assertEqual(result['conflicting_completed'], [self.keys[0]])
        self.assertFalse(result['ready_for_full_claim'])

    def test_identity_seed_and_stable_disjoint_partition(self):
        _, keys = load_manifest(self.run / 'manifest.json')
        self.assertFalse(set(keys[0::2]) & set(keys[1::2]))
        self.assertEqual(set(keys[0::2]) | set(keys[1::2]), set(keys))
        ep = dict(self.manifest['episodes'][0])
        ep['scene_id'] = str(ROOT / 'data/scene_datasets' / ep['scene_id'])
        self.assertEqual(episode_key(ep), keys[0])
        ep['instruction_id'] = 3
        self.assertNotEqual(episode_key(ep), keys[0])
        code = 'from eval_support import stable_seed; print(stable_seed(42, "abc"))'
        outputs = []
        for seed in ('1', '999'):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
            outputs.append(subprocess.check_output([sys.executable, '-c', code], env=env))
        self.assertEqual(outputs[0], outputs[1])

    def test_scene_grouping_preserves_rank_membership_and_resume_order(self):
        episodes = [{'scene_id': f'mp3d/scene{i%3}/scene{i%3}.glb',
                     'episode_id': str(i)} for i in range(15)]
        keys = [episode_key(episode) for episode in episodes]
        for rank in range(2):
            assigned = keys[rank::2]
            ordered = scene_grouped_keys(assigned)
            self.assertEqual(set(ordered), set(assigned))
            self.assertEqual(len(ordered), len(assigned))
            scenes = [json.loads(key)[2] for key in ordered]
            self.assertEqual(scenes, sorted(scenes))
            for scene in set(scenes):
                self.assertEqual([key for key in ordered if json.loads(key)[2] == scene],
                                 [key for key in assigned if json.loads(key)[2] == scene])
            completed = {assigned[0], assigned[-2]}
            remaining = scene_grouped_keys([key for key in assigned if key not in completed])
            self.assertEqual(remaining, [key for key in ordered if key not in completed])
            self.assertEqual({key: stable_seed(20260915, key) for key in ordered},
                             {key: stable_seed(20260915, key) for key in assigned})

    def test_prepare_run_requires_matching_provenance_for_resume(self):
        fixture = self.run / 'fixture'
        for folder in ('src/StreamVLN', 'scripts', 'configs', 'weights/model',
                       'data/datasets/r2r/val_unseen'):
            (fixture / folder).mkdir(parents=True, exist_ok=True)
        source = fixture / 'src/StreamVLN/eval.py'
        source.write_text('original source')
        (fixture / 'scripts/run_eval.sh').write_text('wrapper')
        (fixture / 'configs/vln_r2r.yaml').write_text('baseline config')
        (fixture / 'weights/model/config.json').write_text('{}')
        (fixture / 'data/datasets/r2r/val_unseen/val_unseen.json.gz').write_bytes(b'annotation bytes')
        args = SimpleNamespace(project_root=str(fixture),
            run_dir=str(self.run / 'immutable_run'), manifest=str(self.run / 'manifest.json'),
            model=str(fixture / 'weights/model'), config=str(fixture / 'configs/vln_r2r.yaml'),
            seed=20260915, save_video=False, gpus='0,1', sim_gpu_ids='0,1', resume=False)
        def command_output(command, **kwargs):
            if command[:2] == ['git', 'ls-files']:
                return 'eval.py\n'
            if command[:2] == ['git', 'rev-parse']:
                return 'test-commit\n'
            return 'test-package==1.0\n'
        with patch('eval_support.subprocess.check_output', side_effect=command_output), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(prepare_run(args), 0)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                prepare_run(args)
            args.resume = True
            self.assertEqual(prepare_run(args), 0)
            # A compatibility report is diagnostic; tokenizer bytes are already
            # hashed from the actual model directory.
            (fixture / 'docs').mkdir()
            atomic_json(fixture / 'docs/model_tokenizer_compatibility.json',
                        {'verified_embedding_shapes': {'model.embed_tokens.weight': [152064, 3584]}})
            self.assertEqual(prepare_run(args), 0)
            source.write_text('changed source')
            with self.assertRaisesRegex(ValueError, 'Resume rejected'):
                prepare_run(args)

    def test_model_integrity_identity_ignores_metadata_but_keeps_content(self):
        report = {'complete': True, 'repos': {'benchmark': ['official/model', 'rev1'],
                  'tokenizer': ['official/tokenizer', 'rev2']},
                  'artifacts': [dict(role=role, filename=name, bytes=10,
                  sha256=role + '-original', source_integrity_verified=True,
                  path='/cache/' + name, seconds=1.0)
                  for role, name in [('benchmark', 'weights.safetensors'),
                                     ('tokenizer', 'tokenizer.json')]]}
        expected = fingerprint(stable_model_integrity(report))
        updated = copy.deepcopy(report)
        updated['artifacts'].reverse()
        updated['validation_scope'] = 'new diagnostic information'
        updated['verified_embedding_shapes'] = {'model.embed_tokens.weight': [152064, 3584]}
        for artifact in updated['artifacts']:
            artifact.update(seconds=0.001, path='/other/cache/' + artifact['filename'])
        self.assertEqual(fingerprint(stable_model_integrity(updated)), expected)
        for artifact in updated['artifacts']:
            old_sha = artifact['sha256']
            artifact['sha256'] = 'modified-content'
            self.assertNotEqual(fingerprint(stable_model_integrity(updated)), expected)
            artifact['sha256'] = old_sha

    def test_complete_coverage_with_wrong_config_record_needs_integrity_review(self):
        for index in range(5):
            append_jsonl(self.run / f'rank_{index%2}.jsonl', self.completion(index))
        append_jsonl(self.run / 'rank_0.jsonl', dict(self.completion(0), config_fingerprint='wrong'))
        summary = summarize(self.run)
        self.assertEqual(summary['coverage'], 1)
        self.assertEqual(len(summary['record_problems']), 1)
        self.assertFalse(summary['ready_for_full_claim'])

    def test_duplicate_manifest_rejected(self):
        self.manifest['episodes'].append(self.manifest['episodes'][0])
        atomic_json(self.run / 'manifest.json', self.manifest)
        with self.assertRaises(ValueError):
            load_manifest(self.run / 'manifest.json')


class SourceProtocol(unittest.TestCase):
    def test_prompt_template_and_action_parser_unchanged(self):
        repo = ROOT / 'src/StreamVLN'
        old = ast.parse(subprocess.check_output(['git', 'show', 'HEAD:streamvln/streamvln_eval.py'], cwd=repo, text=True))
        new = ast.parse((repo / 'streamvln/streamvln_eval.py').read_text())
        def methods(tree):
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'VLNEvaluator')
            return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
        old_methods, new_methods = methods(old), methods(new)
        for name in ('preprocess_qwen', 'parse_actions', 'preprocess_depth_image', 'preprocess_instrinsic',
                     'get_axis_align_matrix', 'xyz_yaw_to_tf_matrix', 'get_intrinsic_matrix'):
            self.assertEqual(ast.dump(old_methods[name]), ast.dump(new_methods[name]), name)
        def generation_calls(tree):
            calls = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'generate':
                    # Patch v4 also returns the raw logits (decision log-probabilities); greedy decoding is
                    # unchanged, which the HPC-M0 run with VLN_DECISION_LOGPROBS=0 checks on real episodes.
                    # Patch v6 adds **gate_generation, which is empty unless the stop gate masks STOP.
                    node = copy.deepcopy(node)
                    node.keywords = [keyword for keyword in node.keywords if keyword.arg != 'output_logits' and not (
                        keyword.arg is None and getattr(keyword.value, 'id', None) == 'gate_generation')]
                    calls.append(ast.dump(node))
            return calls
        self.assertEqual(generation_calls(old), generation_calls(new))
        source = (repo / 'streamvln/streamvln_eval.py').read_text()
        self.assertNotIn('all_gather', source)
        if 'gate_generation' in source:
            self.assertIn("gate_generation = {'bad_words_ids': [self.action_token_ids['STOP']]} if stop_masked else {}",
                          source)
            self.assertIn('return self.active and step < self.masked_until',
                          (Path(__file__).resolve().parents[1] / 'scripts/stop_gate.py').read_text())


if __name__ == '__main__':
    unittest.main()
