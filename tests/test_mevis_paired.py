import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mevis_paired import digest, evaluate, load_plan


class PairedTests(unittest.TestCase):
    def test_plan_distinct_and_balanced(self):
        plan = load_plan(Path(__file__).resolve().parents[1] / "experiments/mevis12.json")
        self.assertEqual([sum(s["group"] == g for s in plan) for g in ("action", "history", "spatial")], [4]*3)
        self.assertNotIn("ee6855dcefee", [s["video"] for s in plan])

    def test_frame_hold_history_isolation_and_clean_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            m = dict(cases=[], frame_scores=[], images=[])
            for t in range(18):
                path = cache / f"{t}.png"
                Image.new("RGB", (4, 4)).save(path)
                m["images"].append(digest(path.read_bytes()))
                m["frame_scores"].append({"empty": [0, 0], "tracks": {"1": [1, 1]}})
                if t % 8 == 0:
                    shown = list(range(max(0, t-7), t+1))
                    m["cases"].append(dict(frame=t, shown=shown, ids=[1],
                        visible={str(i): [1] for i in shown}, comparison={},
                        best_ids=[1], best_iou=1., target_visible=True))
            def answer(images, prompt, max_new_tokens):
                if "TASK 2" not in prompt:
                    return "bad"
                selected = [1] if "past observation" in prompt else []
                return json.dumps({"selected_ids":selected, "events":[
                    {"id":1, "observation":"past observation", "frames":[0]}]})
            model = Mock()
            model.ask.side_effect = answer
            s = dict(sentence="test", last_evidence_frame=5)
            result = evaluate(s, m, cache, model)
            self.assertIsNone(result["decisions"]["A"][0]["selected"])
            self.assertEqual(result["scores"]["B"]["all"]["JF"], 0.)
            self.assertAlmostEqual(result["scores"]["C"]["all"]["JF"], 10/18)
            self.assertEqual(result["scores"]["C"]["after"]["frames"], 12)
            self.assertEqual(result["scores"]["C"]["outside_window"]["frames"], 2)
            replay = evaluate(s, m, cache, model, result)
            self.assertEqual(replay["scores"]["fixed"], result["scores"]["C"])
