"""Validate the physical action contract without loading Torch or a model."""
import importlib.util
import unittest

from vln_robot.contracts import Observation
from vln_robot.policies.streamvln import StreamVLNPolicy


@unittest.skipIf(importlib.util.find_spec('numpy') is None, 'optional NumPy validation')
class StreamVLNCalibrationTests(unittest.TestCase):
    def test_wrong_physical_action_scale_fails_before_inference(self):
        import numpy as np
        # No model is constructed: calibration must fail before model access.
        policy = StreamVLNPolicy.__new__(StreamVLNPolicy)
        policy._active, policy._step = True, 0
        policy._np, policy._torch = np, None
        base = dict(rgb=None, depth_m=None, gps=None, compass=None, height=0,
                    camera_height=1.25, intrinsic=None, depth_min_m=0,
                    depth_max_m=10, forward_step_m=0.25, turn_angle_deg=15)
        for change in ({'forward_step_m': 1.0}, {'turn_angle_deg': 90.0}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, 'action semantics'):
                    policy.act(Observation(sensors=dict(base, **change)))


if __name__ == '__main__':
    unittest.main()
