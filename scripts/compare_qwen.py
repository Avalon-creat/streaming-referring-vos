"""Prepare frozen SAM 3 evidence, then replay it separately in each Qwen environment."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import time

from PIL import Image

from rvos.memory import TrackMemory


def prepare(args):
    from rvos.mevis import MevisSplit
    from rvos.sam3_model import build_sam3_instance_model

    prepare_video(args, MevisSplit(args.split), build_sam3_instance_model(args.sam3))


def prepare_video(args, split, model, *, score_frames=False):
    import numpy as np
    from rvos.metrics import region_similarity, boundary_accuracy
    from rvos.referring import _marked_frame
    from rvos.streaming import InstanceTracker
    from rvos.video_io import iter_frames

    expression = next(e for e in split.expressions(args.video) if e.expression_id == args.expression)
    if len(expression.object_ids) != 1:
        raise ValueError("This diagnostic expects a single-target expression.")
    targets = split.target_masks(expression)
    tracker = InstanceTracker(model, args.phrase)
    memory = TrackMemory(expression.text)
    args.cache.mkdir(parents=True, exist_ok=False)
    scores = []
    cases = []
    images = []
    for t, frame in enumerate(iter_frames(split.frames_dir(args.video))):
        instances = tracker.step(frame)
        memory.observe(t, instances.track_ids, instances.masks)
        path = args.cache / f"{t}.png"
        _marked_frame(frame, instances, 640, "center").save(path)
        images.append(hashlib.sha256(path.read_bytes()).hexdigest())
        if score_frames:
            target = targets[t]
            scores.append({
                "empty": [float(not target.any()), boundary_accuracy(np.zeros_like(target), target)],
                "tracks": {
                    int(i): [region_similarity(mask, target), boundary_accuracy(mask, target)]
                    for i, mask in zip(instances.track_ids, instances.masks)
                    if int(i) in memory.positions[t]
                },
            })
        if t % 8:
            continue
        shown = list(range(max(0, t - 7), t + 1))
        visible = {j: sorted(memory.positions[j]) for j in shown}
        ids = sorted(set().union(*visible.values()))
        comparison = memory.comparison(ids, max(0, t - 8), t, frame.size)
        coords = {i: [round(x / frame.width, 3), round(y / frame.height, 3)]
                  for i, (x, y) in memory.positions[t].items()}
        # Offline evaluation only. These labels never enter either prompt.
        ious = {int(i): region_similarity(mask, targets[t])
                for i, mask in zip(instances.track_ids, instances.masks) if int(i) in coords}
        best = max(ious.values(), default=0)
        reference = [i for i, score in ious.items() if score == best and score > 0]
        cases.append(dict(frame=t, shown=shown, visible=visible, ids=ids, coords=coords,
                          comparison=comparison, target_visible=bool(targets[t].any()),
                          best_ids=reference, best_iou=best))
    manifest = dict(video=args.video, expression=args.expression, sentence=expression.text,
                    phrase=args.phrase, spatial_query=args.spatial_query, cases=cases, images=images)
    if len(images) != len(targets):
        raise ValueError("Frame and annotation counts differ")
    if score_frames:
        manifest["frame_scores"] = scores
    (args.cache / "manifest.json").write_text(json.dumps(manifest))
    print(f"Prepared {len(cases)} judgement frames in {args.cache}")


def read_selection(answer, visible, window):
    text = answer.strip()
    if text.startswith("```"):
        text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text, flags=re.I)
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if window:
        if not isinstance(obj, dict) or not isinstance(obj.get("events"), list):
            return None
        obj = obj.get("selected_ids")
    if not isinstance(obj, list) or any(type(i) is not int or i not in visible for i in obj):
        return None
    return sorted(set(obj))


def replay(manifest, cache, vlm, fixed=None):
    own = TrackMemory(manifest["sentence"])
    rows = []
    for case in manifest["cases"]:
        t = case["frame"]
        shown = case["shown"]
        visible = {int(k): v for k, v in case["visible"].items()}
        images = []
        for index in shown:
            path = cache / f"{index}.png"
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["images"][index]:
                raise ValueError(f"Changed cached image: {path}")
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        single = (f"Candidate IDs visible now: {visible[t]}. Centroids (x right, y down, "
                  f"normalized from top left): {json.dumps(case['coords'])}. "
                  "Return only a JSON list of matching IDs. Query: ")
        trials = [("spatial", single + manifest["spatial_query"], images[-1:]),
                  ("single_full", single + manifest["sentence"], images[-1:])]
        empty = TrackMemory(manifest["sentence"])
        def prompt(memory):
            return memory.prompt(shown, case["ids"], visible[t], case["comparison"])
        trials.append(("empty", prompt(empty), images))
        if fixed is not None:
            empty.events = {int(i): events for i, events in fixed[t].items()}
            trials.append(("fixed", prompt(empty), images))
        history_before = deepcopy(own.events)
        trials.append(("own", prompt(own), images))
        for mode, question, pictures in trials:
            window = mode not in ("spatial", "single_full")
            start = time.perf_counter()
            answer = vlm.ask(pictures, question, max_new_tokens=512 if window else 32)
            elapsed = time.perf_counter() - start
            selected = read_selection(answer, visible[t], window)
            updates = []
            if mode == "own" and selected is not None:
                _, updates = own.accept(answer, visible)
            if not case["target_visible"]:
                correct = selected == []
            elif case["best_ids"]:
                correct = selected is not None and len(selected) == 1 and selected[0] in case["best_ids"]
            else:
                correct = None
            row = dict(frame=t, mode=mode, shown=shown if window else [t], selected=selected,
                       correct=correct, best_ids=case["best_ids"], best_iou=case["best_iou"],
                       answer=answer, seconds=round(elapsed, 3),
                       prompt_sha256=hashlib.sha256(question.encode()).hexdigest())
            if mode == "own":
                row.update(history_before=history_before, updates=updates)
            rows.append(row)
    return rows


def run(args):
    import transformers
    from rvos.language import VisionLanguageModel

    if args.output.exists():
        raise FileExistsError(args.output)
    data = (args.cache / "manifest.json").read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    fixed = None
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if ref["manifest_sha256"] != fingerprint:
            raise ValueError("Reference and run must use the same evidence cache")
        fixed = {r["frame"]: r["history_before"] for r in ref["rows"] if r["mode"] == "own"}
    rows = replay(json.loads(data), args.cache, VisionLanguageModel(args.model), fixed)
    if fixed is not None:
        original = {r["frame"]: r["prompt_sha256"] for r in ref["rows"] if r["mode"] == "own"}
        for r in rows:
            if r["mode"] == "fixed" and r["prompt_sha256"] != original[r["frame"]]:
                raise ValueError("Fixed-history prompt differs from reference; use identical code")
    result = dict(model=str(args.model), transformers=transformers.__version__,
                  manifest_sha256=fingerprint, reference=str(args.reference) if args.reference else None,
                  rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        scored = [r for r in group if r["correct"] is not None]
        print(f"{mode}: target ID hits {sum(r['correct'] for r in scored)}/{len(scored)}, "
              f"invalid {sum(r['selected'] is None for r in group)}, "
              f"IDs {[r['selected'] for r in group]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--split", default="data/mevis/valid_u")
    prep.add_argument("--video", default="ee6855dcefee")
    prep.add_argument("--expression", default="12")
    prep.add_argument("--phrase", default="rabbit")
    prep.add_argument("--spatial-query", default="The rabbit in the lower right corner.")
    prep.add_argument("--sam3", default="checkpoints/sam3.pt")
    prep.add_argument("--cache", type=Path, required=True)
    play = sub.add_parser("run")
    play.add_argument("--cache", type=Path, required=True)
    play.add_argument("--model", type=Path, required=True)
    play.add_argument("--output", type=Path, required=True)
    play.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
