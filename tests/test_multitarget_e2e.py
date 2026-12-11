"""Exercise the selector and comparison scorer with two referred dogs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
from pycocotools.mask import encode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mevis_short_e2e import score, select_video, selected_mask, write_json


class MultiTargetTest(unittest.TestCase):
    def test_two_targets_and_false_positives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "saved"
            new = root / "new"
            dest = old / "short" / "v"
            dest.mkdir(parents=True)
            logs = new / "short" / "v"
            logs.mkdir(parents=True)
            sample = dict(video="v", expression="0", sentence="the two dogs", group="action")
            write_json(dest / "input.json", dict(sample=sample, frames=1))
            masks = np.zeros((3, 32, 32), dtype=bool)
            for i, x in enumerate((2, 12, 22)):
                masks[i, 5:9, x:x+4] = True
            ids = np.array([0, 3, 7])
            np.savez(dest / "0.npz", ids=ids, masks=np.packbits(masks, axis=-1), width=32)
            Image.new("RGB", (32, 32)).save(dest / "0.png")
            annotations = {}
            for i in (0, 1):
                rle = encode(np.asfortranarray(masks[i], dtype=np.uint8))
                rle["counts"] = rle["counts"].decode()
                annotations[str(i)] = [rle]
            write_json(root / "meta_expressions_v2.json", {"videos": {"v": {
                "frames": ["0"], "expressions": {"0": dict(exp=sample["sentence"],
                                                           obj_id=[20, 21], anno_id=[0, 1])}}}})
            write_json(root / "mask_dict.json", annotations)
            write_json(dest / "decisions.json", [dict(frame=0, selected=[0])])
            args = SimpleNamespace(split=root, baseline=old, output=new)
            for answer, expected, j in [([3, 0, 3], [0, 3], 100), ([0], [0], 50),
                                        ([], [], 0), ([0, 3, 7], [0, 3, 7], 200/3),
                                        ([0, 99], None, 0)]:
                with self.subTest(answer=answer):
                    model = Mock()
                    model.ask.return_value = json.dumps(dict(selected_ids=answer, events=[]))
                    decisions = select_video(dest, sample, "short", model)
                    self.assertEqual(decisions[0]["selected"], expected)
                    write_json(logs / "decisions.json", decisions)
                    score(args, [sample])
                    result = json.loads((new / "report.json").read_text())["summary"]
                    self.assertAlmostEqual(result["short"]["J"], j)
                    self.assertAlmostEqual(result["baseline"]["J"], 50)
                    if j == 100:
                        self.assertEqual(result["short"]["F"], 100)
                    self.assertEqual(result["short"]["invalid"], int(expected is None))
            # A selected ID can disappear between two decisions.
            np.testing.assert_array_equal(selected_mask(ids[1:], masks[1:], [0, 3], masks[0]), masks[1])
