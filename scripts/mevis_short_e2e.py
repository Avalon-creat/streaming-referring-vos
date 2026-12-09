"""Independent SAM 3 and autonomous short-prompt runs on the paired MeViS plan."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from compare_qwen import read_selection
from mevis_paired import load_plan, metrics
from mevis_prompt_factorial import questions
from rvos.memory import TrackMemory

ARMS = ("short", "short_repeat")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    tmp.replace(path)


def generate(args, plan):
    from rvos.referring import _marked_frame
    from rvos.sam3_model import build_sam3_instance_model
    from rvos.streaming import InstanceTracker
    from rvos.video_io import iter_frames

    model = build_sam3_instance_model(args.sam3)
    for sample in plan:
        video = sample["video"]
        dest = args.output / args.arm / video
        dest.mkdir(parents=True, exist_ok=False)
        tracker = InstanceTracker(model, sample["phrase"])
        count = 0
        for t, frame in enumerate(iter_frames(args.split / "JPEGImages" / video)):
            instances = tracker.step(frame)
            _marked_frame(frame, instances, 640, "center").save(dest / f"{t}.png")
            np.savez_compressed(dest / f"{t}.npz", ids=instances.track_ids,
                                masks=np.packbits(instances.masks, axis=-1), width=frame.width)
            count += 1
        if not count:
            raise ValueError(f"No video frames for {video}")
        write_json(dest / "input.json", dict(sample=sample, frames=count))
        print(args.arm, video, count, "SAM frames", flush=True)


def candidates(dest, t):
    with np.load(dest / f"{t}.npz") as data:
        masks = np.unpackbits(data["masks"], axis=-1, count=int(data["width"])).astype(bool)
        return data["ids"], masks


def select_video(dest, sample, arm, model):
    info = json.loads((dest / "input.json").read_text())
    if info["sample"] != sample:
        raise ValueError(f"Unexpected candidate input at {dest}")
    memory = TrackMemory(sample["sentence"])
    decisions = []
    for t in range(info["frames"]):
        ids, masks = candidates(dest, t)
        memory.observe(t, ids, masks)
        if t % 8:
            continue
        shown = list(range(max(0, t - 7), t + 1))
        visible = {i: sorted(memory.positions[i]) for i in shown}
        pool = sorted(set().union(*visible.values()))
        comparison = memory.comparison(pool, max(0, t - 8), t, (masks.shape[2], masks.shape[1]))
        case = dict(frame=t, shown=shown, visible={str(i): v for i, v in visible.items()},
                    ids=pool, comparison=comparison)
        prompt = questions(memory, case)[arm]
        images = []
        for i in shown:
            with Image.open(dest / f"{i}.png") as image:
                images.append(image.convert("RGB"))
        answer = model.ask(images, prompt, max_new_tokens=512)
        selected = read_selection(answer, visible[t], window=True)
        if selected is not None and len(selected) > 1:
            selected = None
        updates = []
        if selected is not None:
            _, updates = memory.accept(answer, visible)
        decisions.append(dict(frame=t, shown=shown, visible_ids=visible[t], prompt=prompt,
                              answer=answer, selected=selected, updates=updates))
    return decisions


def select(args, plan):
    from rvos.language import VisionLanguageModel

    model = VisionLanguageModel(args.model)
    for sample in plan:
        dest = args.output / args.arm / sample["video"]
        decisions = select_video(dest, sample, args.arm, model)
        write_json(dest / "decisions.json", decisions)
        print(args.arm, sample["video"], len(decisions), "decisions", flush=True)


def score(args, plan):
    from rvos.mevis import MevisSplit
    from rvos.metrics import boundary_accuracy, region_similarity

    split = MevisSplit(args.split)
    rows = []
    for sample in plan:
        video = sample["video"]
        expression = next(e for e in split.expressions(video) if e.expression_id == sample["expression"])
        if expression.text != sample["sentence"] or len(expression.object_ids) != 1:
            raise ValueError(f"Unexpected expression for {video}")
        targets = split.target_masks(expression)
        row = dict(video=video, group=sample["group"])
        for arm in ARMS:
            dest = args.output / arm / video
            info = json.loads((dest / "input.json").read_text())
            decisions = json.loads((dest / "decisions.json").read_text())
            if (info != dict(sample=sample, frames=len(targets)) or
                    [d["frame"] for d in decisions] != list(range(0, len(targets), 8))):
                raise ValueError(f"Incomplete result at {dest}")
            values = []
            for t, target in enumerate(targets):
                ids, masks = candidates(dest, t)
                selected = decisions[t // 8]["selected"]
                pred = np.zeros_like(target)
                if selected and selected[0] in ids:
                    pred = masks[np.flatnonzero(ids == selected[0])[0]]
                values.append((region_similarity(pred, target), boundary_accuracy(pred, target)))
            scores = metrics(values, 0)
            row[arm] = dict(**{k: 100 * scores[k] for k in ("J", "F", "JF")},
                            windows=len(decisions), invalid=sum(d["selected"] is None for d in decisions),
                            empty=sum(d["selected"] == [] for d in decisions))
        row["repeat_gain"] = row["short_repeat"]["JF"] - row["short"]["JF"]
        rows.append(row)
        print(video, "repeat gain", round(row["repeat_gain"], 2), flush=True)
    summary = {arm: {k: mean(r[arm][k] for r in rows) for k in ("J", "F", "JF")} for arm in ARMS}
    for arm in ARMS:
        summary[arm].update({k: sum(r[arm][k] for r in rows) for k in ("windows", "invalid", "empty")})
    gains = [r["repeat_gain"] for r in rows]
    summary.update(repeat_gain=mean(gains), wins=sum(g > 1e-9 for g in gains),
                   ties=sum(abs(g) <= 1e-9 for g in gains), losses=sum(g < -1e-9 for g in gains))
    write_json(args.output / "report.json", dict(summary=summary, videos=rows))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "select", "score"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=Path("experiments/mevis12.json"))
    parser.add_argument("--split", type=Path, default=Path("data/mevis/valid_u"))
    parser.add_argument("--sam3", type=Path, default=Path("checkpoints/sam3.pt"))
    parser.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B"))
    args = parser.parse_args()
    if args.stage != "score" and not args.arm:
        parser.error("--arm is required for candidate generation and selection")
    {"generate": generate, "select": select, "score": score}[args.stage](args, load_plan(args.plan))


if __name__ == "__main__":
    main()
