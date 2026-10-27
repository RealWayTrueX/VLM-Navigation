import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CODE = Path(__file__).resolve().parents[1]


def summary():
    return {
        'episodes': 4,
        'scenes': 1,
        'metrics': {
            name: {
                'baseline': 0.5,
                'probe': 0.6,
                'paired': {'delta': 0.1, 'ci95': [0.0, 0.2]},
                'paired_scene_clusters': {'delta': 0.1, 'ci95': [-0.1, 0.3]},
            }
            for name in ('success', 'spl', 'oracle_success', 'distance')
        },
        'success_flips': {'gained': 1, 'lost': 0, 'mcnemar_exact_p': 1.0},
        'memory_exposed': {
            'episodes': 2,
            'success_baseline': 0.5,
            'success_probe': 0.5,
            'success_delta': {'delta': 0.0, 'ci95': [-0.01, 0.01]},
            'success_flips': {'gained': 0, 'lost': 0, 'mcnemar_exact_p': 1.0},
            'identical_action_sequences': 2,
            'identical_fraction': 1.0,
            'first_divergence_after_memory': {
                'episodes': 0,
                'median_actions': None,
                'within_first_chunk_0_3': 0,
                'actions_4_31': 0,
                'actions_32_plus': 0,
            },
        },
        'determinism_check': {'prefix_mismatches': 0, 'unexposed_episodes': 2, 'unexposed_mismatches': 0},
        'category_transitions': {a: {b: 0 for b in (
            'success', 'stop_after_entering', 'limit_after_entering',
            'stop_never_entered_near', 'stop_never_entered_far', 'limit_never_entered',
        )} for a in (
            'success', 'stop_after_entering', 'limit_after_entering',
            'stop_never_entered_near', 'stop_never_entered_far', 'limit_never_entered',
        )},
        'per_scene': {'scene-a': {'episodes': 4, 'sr_baseline': 0.5, 'sr_probe': 0.5}},
        'resources': {
            'elapsed_seconds': {'baseline': 1.0, 'probe': 1.1},
            'inference_calls': {'baseline': 2.0, 'probe': 2.0},
        },
    }


def probe(mode):
    return {
        'run_id': f'g1_full_{mode}',
        'mode': mode,
        'description': mode,
        'summary': summary(),
        'memory_statistics': {'mode': mode},
    }


class MemoryProbeHtmlTests(unittest.TestCase):
    def test_bilingual_report_applies_equivalence_rule_and_escapes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'report.json'
            output = root / 'report.html'
            report = {
                'schema_version': 1,
                'generated_utc': '2026-10-11T00:00:00+00:00',
                'baseline': {'run_id': 'baseline<script>', 'episodes': 4},
                'probes': [probe('none'), probe('foreign'), probe('oracle')],
            }
            source.write_text(json.dumps(report))
            subprocess.run([
                sys.executable, str(CODE / 'scripts/render_memory_probe_html.py'),
                '--report', str(source), '--output', str(output),
            ], check=True, capture_output=True, text=True)
            html = output.read_text()
            self.assertIn('lang="en"', html)
            self.assertIn('lang="zh-CN"', html)
            self.assertIn('baseline&lt;script&gt;', html)
            self.assertNotIn('baseline<script>', html)
            self.assertIn('memory_content_unused', html)
            self.assertIn('优先转向外部核验或检索', html)

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'report.json'
            output = root / 'report.html'
            source.write_text(json.dumps({'schema_version': 1, 'baseline': {'run_id': 'b', 'episodes': 1}, 'probes': [probe('none')]}))
            output.write_text('keep')
            result = subprocess.run([
                sys.executable, str(CODE / 'scripts/render_memory_probe_html.py'),
                '--report', str(source), '--output', str(output),
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
