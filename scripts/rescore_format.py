"""Offline replay of missing final JSON braces, with frozen decisions and history."""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from pycocotools import mask as coco

sys.path.insert(0, str(Path.cwd() / "scripts"))
from compare_qwen import read_selection
from mevis_short_e2e import candidates, selected_mask, write_json
from streamingrvos_metrics import db_eval_iou, db_eval_boundary


def load(path):
    return json.loads(path.read_text())


def recover(row):
    text = row["response"]["answer"].strip()
    if read_selection(text, row["visible_ids"], window=True) is not None:
        raise ValueError("Original parser differs from the saved run")
    if text.startswith("```") and text.endswith("```"):
        text = text[:-3].rstrip()
    return read_selection(text + "}", row["visible_ids"], window=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/rvos/mevis_table4_793_qwen35"))
    parser.add_argument("--split", type=Path, default=Path("data/mevis/table4_valid_u"))
    args = parser.parse_args()
    report = load(args.out / "report.json")
    meta = load(args.split / "meta_expressions.json")["videos"]
    gt = load(args.split / "mask_dict.json")
    rows = report["expressions"]
    changes = []
    invalid = 0
    for original in rows:
        video, eid = original["video"], original["expression"]
        if not original["invalid"]:
            continue
        folder = args.out / "expressions" / video / eid
        logs = folder / "iou" / video
        timeline = load(logs / "timeline.json")
        n = len(meta[video]["frames"])
        calls = timeline["calls"]
        if timeline["frames"] != n or len(calls) != original["calls"]:
            raise ValueError(f"Timeline mismatch: {logs}")
        for index, call in enumerate(calls):
            if call["selected"] is not None:
                continue
            invalid += 1
            start = call["frame"]
            end = calls[index+1]["frame"] if index+1 < len(calls) else n
            ids = recover(load(logs / f"{start}.json"))
            if ids is None:
                continue
            delta_j = delta_f = 0.0
            if ids:
                for t in range(start, end):
                    tracks, masks = candidates(folder / "short" / video, t)
                    target = np.zeros(masks.shape[1:], dtype=np.uint8)
                    for annotation in meta[video]["expressions"][eid]["anno_id"]:
                        rle = gt[str(annotation)][t]
                        if rle:
                            target += coco.decode(rle)
                    pred = selected_mask(tracks, masks, ids, target)
                    if not pred.any():
                        continue
                    # A rejected decision originally produced an empty mask.
                    old = float(not target.any())
                    delta_j += (float(db_eval_iou(target, pred)) - old) / n
                    delta_f += (float(db_eval_boundary(target, pred)) - old) / n
            original["J"] += delta_j
            original["F"] += delta_f
            original["JF"] = (original["J"] + original["F"]) / 2
            changes.append(dict(video=video, expression=eid, frame=start, end_exclusive=end,
                                selected=ids, delta_J=delta_j, delta_F=delta_f))
    if invalid != report["summary"]["invalid"]:
        raise ValueError("Invalid count mismatch")
    result = {k+"_percent":100*mean(row[k] for row in rows) for k in ("J","F","JF")}
    result.update(original_JF=report["summary"]["JF_percent"],
                  delta_points=result["JF_percent"]-report["summary"]["JF_percent"],
                  invalid_before=invalid, repaired=len(changes),
                  repaired_empty=sum(not c["selected"] for c in changes),
                  remaining_invalid=invalid-len(changes), expressions=len(rows))
    write_json(args.out / "format_replay.json", dict(summary=result, changes=changes))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
