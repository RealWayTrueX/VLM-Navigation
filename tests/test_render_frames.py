"""Renderer frame comparison on synthetic arrays; no rendering."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ARRAYS = all(importlib.util.find_spec(name) for name in ('numpy', 'PIL'))
if ARRAYS:
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from compare_render_frames import compare, main


@unittest.skipUnless(ARRAYS, 'numpy and Pillow are optional for renderer frame comparison')
class RenderFrameComparison(unittest.TestCase):
    def test_identical_and_shifted_frames(self):
        rgb = np.full((4, 5, 3), 100, dtype=np.uint8)
        depth = np.full((4, 5, 1), 0.2, dtype=np.float32)
        same = compare(rgb, rgb.copy(), depth, depth.copy(), max_depth=10.0)
        self.assertEqual(same['rgb_values_differing'], 0.0)
        self.assertTrue(math.isinf(same['rgb_psnr_db']))
        other, other_depth = rgb.copy(), depth.copy()
        other[0, 0, 0] = 120  # one of 60 values, by 20 levels
        other_depth[0, 0, 0] = 0.25  # 0.5 m at a 10 m range
        changed = compare(rgb, other, depth, other_depth, max_depth=10.0)
        self.assertAlmostEqual(changed['rgb_values_differing'], 1 / 60)
        self.assertAlmostEqual(changed['rgb_values_differing_over_8'], 1 / 60)
        self.assertEqual(changed['rgb_max_absolute'], 20)
        self.assertAlmostEqual(changed['depth_max_absolute_m'], 0.5, places=5)

    def test_cli_pairs_frames_by_name_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('gpu', 'llvmpipe'):
                (root / name).mkdir()
            rgb = np.zeros((2, 2, 3), dtype=np.uint8)
            for name in ('gpu', 'llvmpipe'):
                Image.fromarray(rgb).save(root / name / 'scene_1_rgb.png')
                np.save(root / name / 'scene_1_depth.npy', np.zeros((2, 2, 1), dtype=np.float32))
            Image.fromarray(rgb).save(root / 'gpu' / 'scene_2_rgb.png')
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main([str(root / 'gpu'), str(root / 'llvmpipe'), '--side-by-side', str(root / 'pairs')])
            report = json.loads(output.getvalue().replace('Infinity', '1e999'))
            self.assertEqual(report['scene_1']['rgb_values_differing'], 0.0)
            self.assertIn('missing', report['scene_2_rgb'])
            self.assertTrue((root / 'pairs' / 'scene_1.png').is_file())


if __name__ == '__main__':
    unittest.main()
