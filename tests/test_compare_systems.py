"""Pairing of two systems, each a set of runs, with misaligned episodes as failures (DL2 record)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_systems  # noqa: E402

SCENE = 'mp3d/aaa/aaa.glb'


def key(episode):
    return json.dumps(['R2R_VLNCE_v1-3', 'val_unseen', SCENE, episode, None], separators=(',', ':'))


def row(episode, success):
    return {'status': 'completed', 'episode_key': key(episode), 'metrics': {'success': float(success), 'spl': 0.5 * success}}


def misaligned(episode):
    return {'status': 'technical_error', 'episode_key': key(episode), 'error_message': 'memory_session_misaligned: x'}


class CompareSystems(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.write('base', [row('1', 1), row('2', 0), row('3', 1), row('4', 0)])
        self.write('a1', [row('1', 1), row('2', 0)])
        self.write('a2', [misaligned('3'), row('4', 1)])
        self.write('b1', [row('1', 1), row('2', 1), row('3', 1), row('4', 1)])

    def tearDown(self):
        self.dir.cleanup()

    def write(self, name, rows):
        (self.root / name).mkdir()
        (self.root / name / 'rank_0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def compare(self, *extra):
        output = self.root / f'report{len(list(self.root.glob("report*")))}.json'
        with contextlib.redirect_stdout(io.StringIO()):
            compare_systems.main(['--baseline-run', str(self.root / 'base'), '--a', str(self.root / 'a1'),
                                  str(self.root / 'a2'), '--b', str(self.root / 'b1'), '--output', str(output), *extra])
        return json.loads(output.read_text())

    def test_misaligned_episodes_count_as_failures_of_their_system(self):
        report = self.compare('--count-as-failure', 'memory_session_misaligned')
        self.assertEqual((report['episodes'], report['counted_as_failure_a'], report['counted_as_failure_b']), (4, 1, 0))
        self.assertEqual((report['sr_a'], report['sr_b'], report['gained'], report['lost']), (0.5, 1.0, 2, 0))
        self.assertAlmostEqual(report['delta_sr_b_minus_a']['delta'], 0.5)

    def test_an_episode_without_an_outcome_is_refused(self):
        with self.assertRaises(SystemExit):
            self.compare()  # episode 3 of system A has neither a completed record nor a counted failure

    def test_conflicting_completed_records_are_refused(self):
        self.write('b2', [row('1', 0)])
        with self.assertRaises(SystemExit):
            compare_systems.main(['--baseline-run', str(self.root / 'base'), '--a', str(self.root / 'b1'),
                                  '--b', str(self.root / 'b1'), str(self.root / 'b2'), '--output', str(self.root / 'x.json')])


if __name__ == '__main__':
    unittest.main()
