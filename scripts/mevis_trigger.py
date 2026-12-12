"""Compare fixed, visibility-triggered and low-IoU-triggered Qwen selection."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from mevis_backend_e2e import evidence, load, qwen_inference, run_video
from mevis_paired import load_plan, metrics
from mevis_short_e2e import candidates, selected_mask, write_json

ARMS = ("fixed", "visibility", "iou")


class Schedule:
    def __init__(self, arm, threshold, interval=8):
        self.interval = interval
        self.arm = arm
        self.threshold = threshold
        self.previous = {}
        self.missing = set()
        self.low = set()
        self.before_call = set()

    def step(self, frame, ids, masks, selected):
        reasons = {}
        if frame % self.interval == 0:
            reasons["periodic"] = True
        if self.arm == "fixed":
            return reasons

        active = set(selected or [])
        # A newly accepted replacement closes the search for a single lost
        # target. With several lost IDs their correspondence is unknown.
        if len(self.missing) == 1 and active - self.before_call:
            self.missing.clear()
        current = {int(i): mask for i, mask in zip(ids, masks) if mask.any()}
        gone = (active & self.previous.keys()) - current.keys()
        self.missing.update(gone)
        arrived = current.keys() - self.previous.keys()
        if gone and current:
            reasons["disappeared"] = sorted(gone)
        if self.missing and arrived:
            reasons["recovery_candidates"] = sorted(arrived)
        self.missing.difference_update(current)

        low = set()
        if self.arm == "iou":
            for i in sorted(active & current.keys() & self.previous.keys()):
                previous, now = self.previous[i], current[i]
                overlap = np.count_nonzero(previous & now) / np.count_nonzero(previous | now)
                if overlap <= self.threshold:
                    low.add(i)
                    if i not in self.low:
                        reasons.setdefault("low_iou", {})[str(i)] = overlap
        self.low = low
        self.previous = current
        self.before_call = active
        return reasons


def score(args, plan, arms=ARMS, interval=8):
    from rvos.mevis import MevisSplit
    from rvos.metrics import boundary_accuracy, region_similarity

    split = MevisSplit(args.split)
    videos = {}
    totals = {arm: Counter() for arm in arms}
    for sample in plan:
        video = sample["video"]
        src = args.images / "short" / video
        n, fingerprint = evidence(src, sample)
        expr = next(e for e in split.expressions(video) if e.expression_id == sample["expression"])
        targets = split.target_masks(expr)
        if len(targets) != n or expr.text != sample["sentence"]:
            raise ValueError(f"Annotation mismatch for {video}")
        calls = {}
        for arm in arms:
            index = load(args.output / arm / video / "timeline.json")
            if index["frames"] != n or index["evidence"] != fingerprint:
                raise ValueError(f"Evidence mismatch for {arm}/{video}")
            calls[arm] = {row["frame"]: row for row in index["calls"]}
            if not set(range(0, n, interval)).issubset(calls[arm]):
                raise ValueError(f"Incomplete decisions for {arm}/{video}")
        scores = {arm: [] for arm in arms}
        selected = {}
        effects = []
        for t, target in enumerate(targets):
            ids, masks = candidates(src, t)
            for arm in arms:
                row = calls[arm].get(t)
                if row:
                    previous = selected.get(arm)
                    selected[arm] = row["selected"]
                    totals[arm].update(calls=1, extra=int(t % interval != 0), seconds=row["seconds"],
                                       invalid=int(row["selected"] is None), empty=int(row["selected"] == []))
                mask = selected_mask(ids, masks, selected[arm], target)
                j = region_similarity(mask, target)
                scores[arm].append((j, boundary_accuracy(mask, target)))
                if row and t % interval:
                    held = selected_mask(ids, masks, previous, target)
                    effects.append(dict(arm=arm, frame=t, reasons=row["reasons"], before=previous,
                                        after=selected[arm], J_hold=region_similarity(held, target), J_after=j))
        videos[video] = dict(scores={arm: metrics(values, 0) for arm, values in scores.items()},
                             extra_calls=effects, frame_J={arm: [j for j, _ in values] for arm, values in scores.items()})
    summary = {arm: dict(totals[arm], mean_JF_percent=100 * mean(v["scores"][arm]["JF"] for v in videos.values()))
               for arm in arms}
    write_json(args.output / "report.json", dict(summary=summary, videos=videos))
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "score"))
    parser.add_argument("--experiment", choices=("trigger", "window16"), default="trigger")
    parser.add_argument("--iou", type=float, default=0.1)
    for name, default in dict(images="outputs/mevis12_short_e2e.74xkUHhR", output="outputs/mevis12_trigger",
                              plan="experiments/mevis12.json", split="data/mevis/valid_u",
                              model="/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B").items():
        parser.add_argument("--" + name, type=Path, default=Path(default))
    args = parser.parse_args()
    if not 0 <= args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    plan = load_plan(args.plan)
    config = dict(plan=plan, iou=args.iou, model=str(args.model.resolve()), images=str(args.images.resolve()))
    arms, interval = ARMS, 8
    if args.experiment == "window16":
        arms, interval = ("recent8", "uniform16"), 16
        config.update(experiment="window16", interval=interval, sampling=list(arms))
    manifest = args.output / "config.json"
    args.output.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if load(manifest) != config:
            parser.error("Configuration differs from saved experiment. Use a fresh output directory.")
    elif args.stage == "run":
        write_json(manifest, config)
    else:
        parser.error("Missing run configuration")
    if args.stage == "score":
        score(args, plan, arms, interval)
        return
    infer = qwen_inference(args.model)
    for arm in arms:
        args.stage = arm
        for sample in plan:
            window_test = args.experiment == "window16"
            schedule = Schedule("iou" if window_test else arm, args.iou, interval)
            timeline = run_video(args, sample, infer, schedule, arm if window_test else "recent8")
            write_json(args.output / arm / sample["video"] / "timeline.json", timeline)


if __name__ == "__main__":
    main()
