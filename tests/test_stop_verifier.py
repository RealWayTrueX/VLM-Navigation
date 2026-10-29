"""Stop verifier (SV record): prompt parsing, decision rule, gate logic, evidence selection and the
service over a real Unix socket, all with stub models; no GPU, simulator or model weights."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import prepare_sv_dev  # noqa: E402
import prepare_sv2_dev  # noqa: E402
import stop_gate  # noqa: E402
import sv_checklists  # noqa: E402
import verifier_prompts as vp  # noqa: E402
import verifier_protocol  # noqa: E402

ARRAYS = all(importlib.util.find_spec(name) for name in ('numpy', 'PIL'))


class PromptParsing(unittest.TestCase):
    def test_extract_json_tolerates_fences_and_prose(self):
        self.assertEqual(vp.extract_json('```json\n{"a": {"b": 1}}\n```'), {'a': {'b': 1}})
        self.assertEqual(vp.extract_json('Sure. {"arrival": "unknown"} Done.'), {'arrival': 'unknown'})
        self.assertIsNone(vp.extract_json('no json {here'))
        self.assertEqual(vp.extract_json('{broken} then {"ok": true}'), {'ok': True})

    def test_checklist_is_trimmed_and_falls_back(self):
        conditions, parsed = vp.parse_checklist('{"conditions": ["in the kitchen", " ", "by the island", '
                                                '"a", "b", "c"]}')
        self.assertTrue(parsed)
        self.assertEqual(conditions, ['in the kitchen', 'by the island', 'a', 'b'])
        self.assertEqual(vp.parse_checklist('I cannot tell.'), ([vp.FALLBACK_CONDITION], False))

    def test_verdict_reads_ids_and_treats_anything_else_as_unknown(self):
        verdict = vp.parse_verdict('{"conditions": [{"id": 2, "state": "Supported"}, {"id": 9, '
                                   '"state": "supported"}, {"id": 1, "state": "maybe"}], "arrival": '
                                   '"contradicted"}', 3)
        self.assertEqual(verdict, {'states': ['unknown', 'supported', 'unknown'], 'arrival': 'contradicted',
                                   'parsed': True})
        self.assertEqual(vp.parse_verdict('{"conditions": ["supported", "unknown"]}', 2)['states'],
                         ['supported', 'unknown'])
        self.assertEqual(vp.parse_verdict('nothing', 2),
                         {'states': ['unknown', 'unknown'], 'arrival': 'unknown', 'parsed': False})

    def test_decision_rule(self):
        self.assertEqual(vp.decide(['supported', 'supported'], 'supported'), 'accept')
        self.assertEqual(vp.decide(['supported', 'contradicted'], 'supported'), 'reject')
        self.assertEqual(vp.decide(['supported'], 'contradicted'), 'reject')
        self.assertEqual(vp.decide(['supported', 'unknown'], 'supported'), 'unresolved')
        self.assertEqual(vp.decide([], 'supported'), 'accept')  # arrival-only variant
        self.assertEqual(vp.decide([], 'unknown'), 'unresolved')

    def test_prompts_name_conditions_and_pictures(self):
        text = vp.verify_prompt('Go to the kitchen.', ['in the kitchen', 'by the island'], [12, 4])
        self.assertIn('1. in the kitchen\n2. by the island', text)
        self.assertIn('Picture 2 is an earlier view from the same trip, taken 12 steps before now.', text)
        self.assertIn('{"conditions": [{"id": 1, "state": "supported"}]', text)
        self.assertEqual(len(vp.prompt_sha256()), 64)

    def test_checklist_prompt_versions(self):
        current = vp.checklist_prompt(' Stop by the bed. ')
        self.assertEqual(current, vp.checklist_prompt('Stop by the bed.', vp.PROMPT_VERSION))
        self.assertIn('"Stop by the bed."', current)
        self.assertIn('{"stop_text": "wait next to the bathroom sink", "conditions": ["The robot is next to a '
                      'bathroom sink."]}', vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v4'))
        self.assertIn('{"place": "the doorway of the office on the right", "conditions": ["The robot is in the '
                      'doorway of the office on the right."]}', current)
        self.assertIn('{"place": "the doorway of the office", "conditions": ["The robot is in the doorway of an '
                      'office."]}', vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v5'))
        self.assertIn('"conditions": ["The robot is in a room with bookshelves.", "The robot is next to a tall '
                      'clock."]}', vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v4'))
        self.assertIn('{"stop_text": "into the dining room and wait by the table", "conditions": ["The robot is '
                      'in a dining room.", "The robot is next to a table."]}',
                      vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v3'))
        self.assertIn('{"conditions": ["The robot is in the doorway of a bathroom."]}',
                      vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v2'))
        self.assertNotIn('Examples', vp.checklist_prompt('Stop by the bed.', 'sv-prompts-v1'))
        conditions, parsed = vp.parse_checklist('{"stop_text": "stop by the bed", "conditions": ["The robot is '
                                                'next to a bed."]}')
        self.assertEqual((conditions, parsed), (['The robot is next to a bed.'], True))
        self.assertEqual(vp.CHECKLIST_PROMPT, vp.CHECKLIST_PROMPTS[vp.PROMPT_VERSION])


class StubClient:
    def __init__(self, decisions=()):
        self.decisions, self.requests = list(decisions), []

    def request(self, op, **fields):
        self.requests.append((op, fields))
        if op == 'begin_episode':
            return {'conditions': ['in the kitchen']}
        if op == 'verify':
            stage = {'states': ['unknown'], 'arrival': 'unknown', 'decision': 'unresolved', 'parsed': True}
            return {'decision': self.decisions.pop(0), 'stage': 2, 'evidence_steps': [4, 8], 'stage1': stage,
                    'stage2': stage, 'seconds': 0.1}
        return {}


class DevelopmentEpisodes(unittest.TestCase):
    def episodes(self, per_scene):
        return [{'scene_id': f'mp3d/S{scene:02d}/S{scene:02d}.glb', 'episode_id': str(1000 - 10 * index - scene)}
                for scene in range(12) for index in range(per_scene)]

    def test_six_seeded_scenes_all_episodes_in_numeric_order(self):
        drawn, chosen = prepare_sv_dev.select(self.episodes(5))
        self.assertEqual(len(drawn), 6)
        self.assertEqual((drawn, chosen), prepare_sv_dev.select(self.episodes(5)))
        self.assertEqual(len(chosen), 30)
        self.assertEqual({prepare_sv_dev.scene_name(e['scene_id']) for e in chosen}, set(drawn))
        self.assertEqual([int(e['episode_id']) for e in chosen], sorted(int(e['episode_id']) for e in chosen))
        self.assertNotEqual(drawn, prepare_sv_dev.select(self.episodes(5), seed=1)[0])

    def test_more_than_150_episodes_are_subsampled(self):
        drawn, chosen = prepare_sv_dev.select(self.episodes(40))
        self.assertEqual(len(chosen), 150)
        self.assertEqual(drawn, prepare_sv_dev.select(self.episodes(5))[0])  # the scene draw comes first

    def test_sv2_keeps_every_scene_and_episode_in_numeric_order(self):
        scenes, chosen = prepare_sv2_dev.select_all(self.episodes(40))
        self.assertEqual(len(scenes), 12)
        self.assertEqual(len(chosen), 480)
        self.assertEqual([int(e['episode_id']) for e in chosen], sorted(int(e['episode_id']) for e in chosen))
        _, dev = prepare_sv_dev.select(self.episodes(5))
        self.assertTrue({e['episode_id'] for e in dev} <= {e['episode_id'] for e in prepare_sv2_dev.select_all(
            self.episodes(5))[1]})

    def test_checklists_per_prompt_version_on_val_seen_only(self):
        class Judge:
            prompts = []

            def ask(self, prompt, images=()):
                self.prompts.append(prompt)
                return '```json\n{"conditions": ["The robot is in a kitchen."]}\n```'

        episodes = [{'scene_id': 'mp3d/S01/S01.glb', 'episode_id': 7,
                     'instruction': {'instruction_text': 'Walk into the kitchen and stop.'}},
                    {'scene_id': 'mp3d/S02/S02.glb', 'episode_id': 9,
                     'instruction': {'instruction_text': 'Wait by the bed.'}}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with gzip.open(root / 'val_seen.json.gz', 'wt') as stream:
                json.dump({'episodes': episodes}, stream)
            for split in ('val_seen', 'val_unseen'):
                (root / f'{split}.json').write_text(json.dumps({
                    'dataset': 'R2R_VLNCE_v1-3', 'split': split,
                    'episodes': [{'scene_id': e['scene_id'], 'episode_id': str(e['episode_id'])} for e in episodes]}))
            count = sv_checklists.write_checklists(Judge(), root / 'val_seen.json', root / 'val_seen.json.gz',
                                                   ['sv-prompts-v1', 'sv-prompts-v2'], root / 'out.jsonl')
            rows = [json.loads(line) for line in (root / 'out.jsonl').read_text().splitlines()]
            self.assertEqual((count, [row['prompt_version'] for row in rows]),
                             (4, ['sv-prompts-v1', 'sv-prompts-v2'] * 2))
            self.assertEqual({row['instruction'] for row in rows[2:]}, {'Wait by the bed.'})
            self.assertTrue(all(row['parsed'] and row['conditions'] == ['The robot is in a kitchen.'] for row in rows))
            self.assertNotEqual(Judge.prompts[0], Judge.prompts[1])
            with self.assertRaises(FileExistsError):
                sv_checklists.write_checklists(Judge(), root / 'val_seen.json', root / 'val_seen.json.gz',
                                               ['sv-prompts-v2'], root / 'out.jsonl')
            with self.assertRaisesRegex(ValueError, 'development episodes only'):
                sv_checklists.write_checklists(Judge(), root / 'val_unseen.json', root / 'val_seen.json.gz',
                                               ['sv-prompts-v2'], root / 'other.jsonl')


@mock.patch.object(verifier_protocol, 'encode_image', lambda rgb: 'image')
class GateLogic(unittest.TestCase):
    def test_fallback_is_the_best_movement(self):
        self.assertEqual(stop_gate.fallback_action({0: -0.1, 1: -2.0, 2: -0.5, 3: -1.0}), 2)
        self.assertEqual(stop_gate.fallback_action({}), 1)
        self.assertEqual(stop_gate.fallback_action(None), 1)

    def test_disabled_gate_changes_nothing(self):
        gate = stop_gate.StopGate()
        gate.begin_episode('key', 'Go.')
        gate.add_keyframe(0, None)
        self.assertEqual(gate.review_stop(5, None, {1: -1.0}, 1.2), (0, None))
        self.assertFalse(gate.stop_masked(6))
        self.assertIsNone(gate.end_episode())

    def test_reject_masks_stop_then_accept(self):
        client = StubClient(['reject', 'accept'])
        gate = stop_gate.StopGate('recent', client, suppress_steps=4, max_rejections=2)
        gate.begin_episode('key', 'Go to the kitchen.')
        gate.add_keyframe(0, None)
        action, event = gate.review_stop(10, None, {1: -3.0, 2: -1.0, 3: -2.0}, 4.5)
        self.assertEqual((action, event['decision'], event['masked_until_step']), (2, 'reject', 15))
        self.assertTrue(gate.stop_masked(14))
        self.assertFalse(gate.stop_masked(15))
        action, event = gate.review_stop(20, None, {1: -1.0}, 2.0)
        self.assertEqual((action, event['decision']), (0, 'accept'))
        summary = gate.end_episode()
        self.assertEqual((summary['proposed_stops'], summary['rejected'], summary['accepted']), (2, 1, 1))
        self.assertEqual([event['goal_distance_m'] for event in summary['events']], [4.5, 2.0])
        self.assertEqual([op for op, _ in client.requests],
                         ['begin_episode', 'add_keyframe', 'verify', 'verify', 'end_episode'])
        self.assertNotIn('goal_distance_m', json.dumps([fields for _, fields in client.requests]))

    def test_rejection_cap_accepts_without_asking(self):
        client = StubClient(['reject'])
        gate = stop_gate.StopGate('jepa', client, suppress_steps=2, max_rejections=1)
        gate.begin_episode('key', 'Go.')
        self.assertEqual(gate.review_stop(3, None, {1: 0.0}, 5.0)[0], 1)
        action, event = gate.review_stop(9, None, {1: 0.0}, 5.0)
        self.assertEqual((action, event['reason']), (0, 'rejection_cap'))
        self.assertEqual(sum(op == 'verify' for op, _ in client.requests), 1)

    def test_stop_while_masked_moves_without_asking_or_counting(self):
        client = StubClient(['reject'])
        gate = stop_gate.StopGate('recent', client, suppress_steps=4, max_rejections=1)
        gate.begin_episode('key', 'Go.')
        self.assertEqual(gate.review_stop(10, None, {1: -1.0, 2: -0.5}, 4.0)[0], 2)
        # e.g. an invalid output at step 12 becomes STOP under the official rule; no STOP alternatives
        action, event = gate.review_stop(12, None, None, 3.5)
        self.assertEqual((action, event['decision'], event['masked_until_step']), (1, 'masked', 15))
        self.assertEqual(sum(op == 'verify' for op, _ in client.requests), 1)
        self.assertEqual(gate.review_stop(15, None, {1: 0.0}, 3.0)[1]['reason'], 'rejection_cap')
        summary = gate.end_episode()
        self.assertEqual({key: summary[key] for key in ('proposed_stops', 'rejected', 'accepted', 'masked',
                                                         'verifier_calls')},
                         {'proposed_stops': 2, 'rejected': 1, 'accepted': 1, 'masked': 1, 'verifier_calls': 1})

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            stop_gate.StopGate('recent')
        with self.assertRaises(ValueError):
            stop_gate.StopGate('none', unresolved='maybe')


@unittest.skipUnless(ARRAYS, 'numpy and Pillow are optional for evidence selection and the service')
class EvidenceAndService(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from PIL import Image
        import jepa_memory
        import verifier_server
        self.np, self.Image, self.jm, self.vs = np, Image, jepa_memory, verifier_server

    def test_recent_and_retrieved_selection(self):
        np = self.np
        steps = [0, 4, 8, 12, 16]
        self.assertEqual(self.jm.select_recent(steps, 16, 2), [3, 2])
        bank = np.eye(5, dtype=np.float32)
        bank[1] = bank[0]  # step 4 duplicates step 0
        current = np.asarray([0.9, 0.0, 0.1, 0.0, 0.0], dtype=np.float32)
        # steps 8 and 12 are the two latest before 16 and excluded; 0 and its duplicate 4 rank highest
        self.assertEqual(self.jm.select_retrieved(bank, steps, current, 16, k=2, tau=0.95), [0])
        self.assertEqual(self.jm.select_retrieved(bank, steps, current, 16, k=2, tau=1.0), [0, 1])
        self.assertEqual(self.jm.select_retrieved(bank, steps, current, 8, k=2), [])

    def make_verifier(self, replies, audit_dir=None):
        np, Image = self.np, self.Image

        class Judge:
            def __init__(self):
                self.prompts = []

            def ask(self, prompt, images=()):
                self.prompts.append((prompt, len(images)))
                return replies.pop(0)

        class Encoder:
            def embed(self, images):
                rows = [np.asarray(image, dtype=np.float32).mean(axis=(0, 1)) for image in images]
                return np.stack([row / np.linalg.norm(row) for row in rows])

        judge = Judge()
        return self.vs.Verifier(judge, Encoder(), audit_dir, {'name': 'stub'}), judge

    def image(self, colour):
        return verifier_protocol.encode_image(self.Image.new('RGB', (64, 48), colour))

    def request(self, verifier, op, **fields):
        return verifier.handle(dict(fields, op=op, protocol=verifier_protocol.PROTOCOL))

    def test_two_stage_verification_with_recent_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            verifier, judge = self.make_verifier([
                '{"conditions": ["in the kitchen", "by the island"]}',
                '{"conditions": [{"id": 1, "state": "supported"}, {"id": 2, "state": "unknown"}], '
                '"arrival": "supported"}',
                '{"conditions": [{"id": 1, "state": "supported"}, {"id": 2, "state": "supported"}], '
                '"arrival": "supported"}',
                '{"conditions": [{"id": 1, "state": "supported"}, {"id": 2, "state": "supported"}], '
                '"arrival": "supported"}'], directory)
            begin = self.request(verifier, 'begin_episode', episode_key='e1', instruction='Go to the kitchen.',
                                 mode='recent', capacity=3)
            self.assertEqual(begin['conditions'], ['in the kitchen', 'by the island'])
            for step, colour in [(0, 'red'), (4, 'green'), (8, 'blue'), (12, 'white')]:
                self.request(verifier, 'add_keyframe', episode_key='e1', step=step, image=self.image(colour))
            self.assertEqual(verifier.episodes['e1']['steps'], [4, 8, 12])  # capacity 3, oldest dropped
            reply = self.request(verifier, 'verify', episode_key='e1', step=14, image=self.image('white'))
            self.assertEqual((reply['decision'], reply['stage'], reply['evidence_steps']), ('accept', 2, [12, 8]))
            self.assertEqual([count for _, count in judge.prompts], [0, 1, 3])
            self.assertIn('taken 2 steps before now', judge.prompts[2][0])
            saved = sorted(path.name for path in (Path(directory) / 'images').iterdir())
            self.assertEqual(saved, sorted(reply['images']))
            self.assertEqual([name.split('_')[0] for name in reply['images']], ['000001'] * 3)
            # the same episode and step in a later run of the service keeps the earlier pictures
            again = self.request(verifier, 'verify', episode_key='e1', step=14, image=self.image('white'))
            self.assertEqual((again['stage'], [name.split('_')[0] for name in again['images']]), (1, ['000002']))
            self.assertEqual(len(list((Path(directory) / 'images').iterdir())), 4)
            rows = [json.loads(line) for line in (Path(directory) / 'requests.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 7)
            self.assertEqual(rows[-1]['reply']['images'], again['images'])

    def test_unresolved_policy_and_jepa_retrieval(self):
        verifier, judge = self.make_verifier([
            '{"conditions": ["by the red sofa"]}',
            '{"conditions": [{"id": 1, "state": "unknown"}], "arrival": "unknown"}',
            '{"conditions": [{"id": 1, "state": "unknown"}], "arrival": "unknown"}'])
        self.request(verifier, 'begin_episode', episode_key='e2', instruction='Stop by the red sofa.', mode='jepa')
        for step, colour in [(0, (250, 10, 10)), (4, (10, 250, 10)), (8, (10, 10, 250)), (12, (10, 10, 240))]:
            self.request(verifier, 'add_keyframe', episode_key='e2', step=step, image=self.image(colour))
        reply = self.request(verifier, 'verify', episode_key='e2', step=16, image=self.image((240, 20, 20)),
                             unresolved='accept')
        # steps 12 and 8 are the two latest and excluded; the red frame (step 0) is most similar
        self.assertEqual(reply['evidence_steps'], [0, 4])
        self.assertEqual((reply['decision'], reply['unresolved_policy_applied']), ('accept', True))

    def test_service_round_trip_over_a_unix_socket(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            verifier, _ = self.make_verifier(['{"conditions": ["at the door"]}',
                                              '{"conditions": [{"id": 1, "state": "contradicted"}], '
                                              '"arrival": "supported"}'], Path(directory) / 'audit')
            path = str(Path(directory) / 'v.sock')
            server = self.vs.serve(verifier, path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.assertEqual(verifier_protocol.wait_until_ready(path, 10, 0.1, note='run start r1'),
                                 {'name': 'stub'})
                first = json.loads((Path(directory) / 'audit/requests.jsonl').read_text().splitlines()[0])
                self.assertEqual((first['op'], first['note']), ('ping', 'run start r1'))
                client = verifier_protocol.VerifierClient(path, timeout=10)
                gate = stop_gate.StopGate('recent', client, suppress_steps=8, max_rejections=2)
                gate.begin_episode('e3', 'Stop at the door.')
                gate.add_keyframe(0, self.np.zeros((48, 64, 3), dtype=self.np.uint8))
                action, event = gate.review_stop(7, self.np.zeros((48, 64, 3), dtype=self.np.uint8),
                                                 {1: -0.2, 2: -1.0}, 6.0)
                self.assertEqual((action, event['decision'], event['stage']), (1, 'reject', 1))
                with self.assertRaises(RuntimeError):
                    client.request('verify', episode_key='unknown-episode', step=1, image='')
                self.assertEqual(gate.end_episode()['rejected'], 1)
                client.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == '__main__':
    unittest.main()
