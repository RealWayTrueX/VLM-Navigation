"""Scoring and pairing of the second navigator's memory ladder (analyze_lightnav_memory.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analyze_lightnav_memory as alm  # noqa: E402


def row(house, episode, success, steps, oracle=True, forced=None):
    return {'scene_id': f'/scenes/mp3d/{house}/{house}.glb', 'habitat_episode_id': str(episode), 'success': float(success),
            'spl': 0.5 * success, 'oracle_success': oracle, 'final_distance': 1.0 if success else 5.0, 'steps': steps,
            'forced_stop': steps >= 500 if forced is None else forced}


def write_run(root, name, rows):
    shard = Path(root) / name / 'shard_0'
    shard.mkdir(parents=True)
    (shard / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return str(Path(root) / name)


class LadderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.base = [row('aaa', 1, 1, 60), row('aaa', 2, 1, 80), row('bbb', 3, 0, 70, oracle=False), row('bbb', 4, 1, 90)]

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, **runs):
        out = Path(self.root) / 'out.json'
        argv = ['--baseline', 'nocache=' + write_run(self.root, 'nocache', self.base), '--expected-episodes', '4',
                '--output', str(out)]
        for mode, rows in runs.items():
            argv += ['--run', f'{mode}=' + write_run(self.root, mode, rows)]
        self.assertEqual(alm.main(argv), 0)
        return json.loads(out.read_text())

    def test_step_limit_counts_as_failure_and_is_kept_as_forced_sr(self):
        removed = [row('aaa', 1, 1, 500), row('aaa', 2, 0, 500), row('bbb', 3, 0, 70, oracle=False), row('bbb', 4, 1, 90)]
        report = self.run_tool(removed=removed)
        cond = report['conditions'][0]
        self.assertAlmostEqual(cond['sr'], 0.25)
        self.assertAlmostEqual(cond['forced_stop_sr'], 0.5)
        self.assertAlmostEqual(cond['never_stop'], 0.5)
        self.assertEqual(cond['near_goal_no_stop'], 2)
        self.assertEqual((cond['gained'], cond['lost']), (0, 2))
        self.assertAlmostEqual(cond['delta_sr']['delta'], -0.5)

    def test_wrong_stop_near_goal_needs_the_goal_area_and_a_stop(self):
        black = [row('aaa', 1, 0, 60, oracle=True), row('aaa', 2, 1, 80), row('bbb', 3, 0, 70, oracle=False), row('bbb', 4, 1, 90)]
        cond = self.run_tool(black=black)['conditions'][0]
        self.assertEqual(cond['wrong_stop_near_goal'], 1)
        self.assertAlmostEqual(cond['sr_among_stoppers'], 0.5)

    def test_missing_episode_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_tool(shuffle=self.base[:3])

    def test_duplicate_episode_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_tool(reverse=self.base + [self.base[0]])


if __name__ == '__main__':
    unittest.main()
