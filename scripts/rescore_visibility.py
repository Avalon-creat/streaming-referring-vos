"""Run at the repository root with the rvos environment."""
import json
import sys
from pathlib import Path
import numpy as np
from pycocotools import mask as coco
sys.path.insert(0, str(Path.cwd() / "scripts"))
import argparse
from mevis_short_e2e import candidates, selected_mask, write_json
from streamingrvos_metrics import db_eval_iou, db_eval_boundary

def repair(text):
    text = text.strip()
    try:
        return json.loads(text + "}")
    except json.JSONDecodeError:
        # Preserve the complete selected_ids and only complete event records.
        prefix, events = text.split('"events":', 1)
        obj = json.loads(prefix + '"events":[]}')
        rest = events.strip()[1:].lstrip()
        while rest:
            try:
                item, end = json.JSONDecoder().raw_decode(rest)
            except json.JSONDecodeError:
                break
            obj["events"].append(item)
            rest = rest[end:].lstrip(", \n\t")
        return obj

def load(path):
    return json.loads(path.read_text())


def collect(root, replay, meta):
    done = {(r["video"], r["expression"], r["frame"]) for r in replay["changes"]}
    cases = []
    for row in load(root / "report.json")["expressions"]:
        if not row["invalid"]:
            continue
        v, e = row["video"], row["expression"]
        logs = root / "expressions" / v / e / "iou" / v
        calls = load(logs / "timeline.json")["calls"]
        for index, call in enumerate(calls):
            t = call["frame"]
            if call["selected"] is not None or (v, e, t) in done:
                continue
            raw = load(logs / f"{t}.json")
            text = raw["response"]["answer"]
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = repair(text)
            original = obj["selected_ids"]
            if not isinstance(original, list) or any(type(i) is not int for i in original):
                raise ValueError(f"Unexpected selection at {logs}/{t}")
            visible = raw["visible_ids"]
            kept = sorted(set(original).intersection(visible))
            removed = sorted(set(original).difference(visible))
            end = calls[index+1]["frame"] if index+1 < len(calls) else len(meta[v]["frames"])
            cases.append(dict(video=v, expression=e, frame=t, end_exclusive=end,
                              original=original, visible=visible, kept=kept, removed=removed))
    if len(done) != 451 or len(cases) != 63 or sum(bool(c["removed"]) for c in cases) != 62:
        raise ValueError("Expected the 793-expression run and its original 451-repair replay")
    return cases


def rescore(root, meta, gt, base, cases):
    scores = np.array([base["J_percent"], base["F_percent"]])
    syntax = scores.copy()
    for case in cases:
        v, e = case["video"], case["expression"]
        folder = root / "expressions" / v / e / "short" / v
        delta = np.zeros(2)
        if case["kept"]:
            for t in range(case["frame"], case["end_exclusive"]):
                tracks, masks = candidates(folder, t)
                target = np.zeros(masks.shape[1:], dtype=np.uint8)
                for anno in meta[v]["expressions"][e]["anno_id"]:
                    rle = gt[str(anno)][t]
                    if rle:
                        target += coco.decode(rle)
                pred = selected_mask(tracks, masks, case["kept"], target)
                if pred.any():
                    # A rejected original answer produced an empty prediction.
                    old = float(not target.any())
                    delta += np.array([db_eval_iou(target, pred), db_eval_boundary(target, pred)]) - old
        points = delta * 100 / (len(meta[v]["frames"]) * base["expressions"])
        case["delta_JF_points"] = float(points.mean())
        scores += points
        if not case["removed"]:
            syntax += points
    return dict(J_percent=float(scores[0]), F_percent=float(scores[1]),
                JF_percent=float(scores.mean()), syntax_only_JF=float(syntax.mean()),
                visibility_delta_points=float(scores.mean()-syntax.mean()),
                total_delta_from_raw=float(scores.mean()-base["original_JF"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/rvos/mevis_table4_793_qwen35"))
    parser.add_argument("--split", type=Path, default=Path("data/mevis/table4_valid_u"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    meta = load(args.split / "meta_expressions.json")["videos"]
    replay = load(args.out / "format_replay.json")
    base = replay["summary"]
    if base["expressions"] != 793 or sum(len(v["expressions"]) for v in meta.values()) != 793:
        raise ValueError("Wrong evaluation split")
    cases = collect(args.out, replay, meta)
    filtered = [c for c in cases if c["removed"]]
    summary = dict(expressions=793, filtered=len(filtered),
                   kept_nonempty=sum(bool(c["kept"]) for c in filtered),
                   filtered_to_empty=sum(not c["kept"] for c in filtered),
                   frames_to_rescore=sum(c["end_exclusive"]-c["frame"] for c in cases if c["kept"]))
    if not args.check_only:
        gt = load(args.split / "mask_dict.json")
        summary.update(rescore(args.out, meta, gt, base, cases))
        write_json(args.out / "visibility_replay.json", dict(summary=summary, cases=cases))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
