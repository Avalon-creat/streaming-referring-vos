import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_qwen import read_selection, replay


class ReplayTests(unittest.TestCase):
    def test_invalid_answer_is_distinct_from_abstention(self):
        self.assertIsNone(read_selection("bad", [1], False))
        self.assertIsNone(read_selection("[2]", [1], False))
        self.assertEqual(read_selection("[]", [1], False), [])

    def test_fixed_history_matches_reference_without_future_events(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            images, cases = [], []
            for t in range(9):
                path = cache / f"{t}.png"
                Image.new("RGB", (2, 2)).save(path)
                images.append(hashlib.sha256(path.read_bytes()).hexdigest())
                if t in (0, 8):
                    shown = list(range(max(0, t - 7), t + 1))
                    cases.append(dict(frame=t, shown=shown, coords={}, comparison={}, ids=[1],
                                      visible={str(i): [1] for i in shown}, target_visible=True,
                                      best_ids=[1], best_iou=1.0))
            manifest = dict(images=images, cases=cases, sentence="target", spatial_query="left")
            model = Mock()
            def answer(images, question, max_new_tokens):
                if max_new_tokens == 32:
                    return "[1]"
                return json.dumps({"selected_ids": [1], "events": [
                    {"id": 1, "observation": "first event", "frames": [0]}]})
            model.ask.side_effect = answer
            reference = [r for r in replay(manifest, cache, model) if r["mode"] == "own"]
            fixed = {r["frame"]: r["history_before"] for r in reference}
            self.assertEqual(fixed[0], {})
            self.assertEqual(fixed[8][1][0]["frames"], [0])
            rows = replay(manifest, cache, model, fixed)
            matched = [r for r in rows if r["mode"] == "fixed"]
            self.assertEqual([r["prompt_sha256"] for r in matched],
                             [r["prompt_sha256"] for r in reference])
            self.assertEqual(matched[-1]["shown"], list(range(1, 9)))
