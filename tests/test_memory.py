import json
import unittest

import numpy as np

from rvos.memory import TrackMemory


class TrackMemoryTests(unittest.TestCase):
    def test_speed_uses_only_shared_contiguous_steps(self):
        memory = TrackMemory("the fastest person")
        for t in range(5):
            masks = np.zeros((2, 2, 12), dtype=bool)
            masks[0, 0, t] = True
            if t != 2:
                masks[1, 1, 2 * t] = True
            memory.observe(t, [0, 1], masks)
        self.assertNotIn(1, memory.positions[2])
        stats = memory.comparison([0, 1], 0, 4, (12, 2))
        self.assertEqual(stats["shared_steps"], 2)
        self.assertEqual(stats["shared_mean_px_per_frame"], {0: 1.0, 1: 2.0})
        self.assertEqual(stats["fastest_first_tie_groups"], [[1], [0]])

    def test_event_survives_later_windows_and_invalid_responses(self):
        memory = TrackMemory("person who stood up and then sat down")
        event = {"id": 2, "frames": [0, 4], "observation": "stood up"}
        visible = {0: [2], 4: [2]}
        answer = json.dumps({"selected_ids": [], "events": [event]})
        self.assertEqual(memory.accept(answer, visible), ([], [event]))
        self.assertEqual(memory.accept(answer, visible), ([], []))
        prompt = memory.prompt([24, 25], [1, 2], [2], {})
        self.assertIn("stood up", prompt)
        self.assertIn("Track IDs visible in the latest frame: [2]", prompt)
        self.assertIn("Candidate track IDs appearing in the supplied images: [1, 2]", prompt)
        self.assertIsNone(memory.accept("truncated", visible))
        event["frames"] = [8]
        self.assertEqual(memory.accept(json.dumps({"selected_ids": [2], "events": [event]}), visible), ([2], []))
        self.assertEqual(len(memory.events[2]), 1)
