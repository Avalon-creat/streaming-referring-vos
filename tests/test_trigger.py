import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mevis_trigger import Schedule


class TriggerTest(unittest.TestCase):
    def setUp(self):
        self.left = np.array([[True, False]])
        self.right = ~self.left

    def test_recovery_after_empty_selection(self):
        s = Schedule("visibility", 0.1)
        s.step(0, [1, 2], [self.left, self.right], [])
        self.assertEqual(s.step(1, [2], [self.right], [1]), {"disappeared": [1]})
        self.assertFalse(s.step(2, [2], [self.right], []))
        self.assertEqual(s.step(3, [2, 7], [self.right, self.left], []), {"recovery_candidates": [7]})
        self.assertFalse(s.step(4, [2, 7, 8], [self.right, self.left, self.right], [7]))

    def test_empty_scene_until_original_returns(self):
        s = Schedule("visibility", 0.1)
        s.step(0, [1], [self.left], [])
        self.assertFalse(s.step(1, [], [], [1]))
        self.assertEqual(s.step(2, [1], [self.left], [1]), {"recovery_candidates": [1]})

    def test_low_iou_edge_per_selected_object(self):
        s = Schedule("iou", 0.1)
        s.step(0, [1, 2], [self.left, self.right], [])
        def step(t, mask):
            return s.step(t, [1, 2], [mask, self.right], [1, 2])
        self.assertEqual(step(1, self.right), {"low_iou": {"1": 0.0}})
        self.assertFalse(step(2, self.left))
        self.assertFalse(step(3, self.left))
        self.assertEqual(step(4, self.right), {"low_iou": {"1": 0.0}})
        self.assertEqual(step(8, self.right), {"periodic": True})

    def test_fixed_ticks(self):
        s = Schedule("fixed", 0.1)
        self.assertEqual([t for t in range(18) if s.step(t, [], [], [])], [0, 8, 16])
