"""Independent SAM 3 and autonomous short-prompt runs on the paired MeViS plan."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from compare_qwen import read_selection
from mevis_paired import load_plan, metrics
from rvos.memory import TrackMemory

ARMS = ("short", "short_repeat")


CONTEXT_RULE = ("Select a track only if the expression refers to that object. "
                "An object mentioned only to describe another target is context.")

TASK = f"""Use the numbered frames, trajectory measurements, and earlier observations
to identify the objects referred to by the expression. Track IDs persist
across frames. The last image is the current frame.

Selection:
Read the full expression to determine which objects it refers to. Select
all currently visible track IDs supported by the expression.
{CONTEXT_RULE}

Return each matching ID once. Return [] if no currently visible candidate
is sufficiently supported. Make a selection on every call, including when
the same targets continue to match and there is no new event.

Memory:
Record new observations that are visible in the supplied frames, relevant
to the expression, and useful for distinguishing candidates later. Describe
what happened and identify the participants when relevant. Cite only
supplied frames that support the observation and in which its track is
visible. An observation may concern any candidate, including one that is
not selected. Skip already recorded continuations. Return [] for events
when there is no new evidence. Record observations only; do not record other judgments."""

OUTPUT_FORMAT = """Return one JSON object with exactly two keys: "selected_ids" and "events".
This example shows the structure when both arrays are empty:

{"selected_ids": [], "events": []}

"selected_ids" contains the integer track IDs you selected in the current
frame. Include each selected ID once. The array may contain zero, one,
or multiple IDs.

"events" contains one object per new observation. Each object has exactly
three keys:
- "id": the integer track ID the observation concerns.
- "observation": a short string describing what was observed.
- "frames": a non-empty array of integer frame indices from the supplied
  images that support this observation.

Fill the two arrays independently. A selected track can have no new event.

Return exactly one valid JSON object. Do not include Markdown fences,
headings, explanations, or any text before or after the object."""


def selection_prompt(memory, case, arm):
    base = memory.prompt(case["shown"], case["ids"], case["visible"][str(case["frame"])], case["comparison"])
    header, separator, _ = base.partition("\nEach image shows numbered object tracks.")
    if not separator:
        raise ValueError("Unexpected input header")
    output = OUTPUT_FORMAT
    if arm == "short_repeat":
        output = f"Referring expression: {memory.sentence}\n" + output
    return header + "\n" + TASK + "\n\n" + output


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
        prompt = selection_prompt(memory, case, arm)
        images = []
        for i in shown:
            with Image.open(dest / f"{i}.png") as image:
                images.append(image.convert("RGB"))
        answer = model.ask(images, prompt, max_new_tokens=512)
        selected = read_selection(answer, visible[t], window=True)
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
        source = (args.baseline or args.output) / args.arm / sample["video"]
        decisions = select_video(source, sample, args.arm, model)
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "decisions.json", decisions)
        print(args.arm, sample["video"], len(decisions), "decisions", flush=True)


def selected_mask(ids, masks, selected, target):
    if not selected:
        return np.zeros_like(target)
    indices = np.flatnonzero(np.isin(ids, selected))
    return np.logical_or.reduce(masks[indices], axis=0) if indices.size else np.zeros_like(target)


def score(args, plan):
    from rvos.mevis import MevisSplit
    from rvos.metrics import boundary_accuracy, region_similarity

    split = MevisSplit(args.split)
    rows = []
    arms = ("baseline", "short") if args.baseline else ARMS
    gain_key = "new_minus_baseline" if args.baseline else "repeat_gain"
    for sample in plan:
        video = sample["video"]
        expression = next(e for e in split.expressions(video) if e.expression_id == sample["expression"])
        if expression.text != sample["sentence"]:
            raise ValueError(f"Unexpected expression for {video}")
        targets = split.target_masks(expression)
        row = dict(video=video, group=sample["group"])
        for arm in arms:
            dest = (args.baseline / "short" if args.baseline else args.output / arm) / video
            logs = args.output / arm / video if arm != "baseline" else dest
            info = json.loads((dest / "input.json").read_text())
            decisions = json.loads((logs / "decisions.json").read_text())
            if (info != dict(sample=sample, frames=len(targets)) or
                    [d["frame"] for d in decisions] != list(range(0, len(targets), 8))):
                raise ValueError(f"Incomplete result at {dest}")
            values = []
            for t, target in enumerate(targets):
                ids, masks = candidates(dest, t)
                selected = decisions[t // 8]["selected"]
                pred = selected_mask(ids, masks, selected, target)
                values.append((region_similarity(pred, target), boundary_accuracy(pred, target)))
            scores = metrics(values, 0)
            row[arm] = dict(**{k: 100 * scores[k] for k in ("J", "F", "JF")},
                            windows=len(decisions), invalid=sum(d["selected"] is None for d in decisions),
                            multi=sum(len(d["selected"] or []) > 1 for d in decisions),
                            empty=sum(d["selected"] == [] for d in decisions))
        row[gain_key] = row[arms[1]]["JF"] - row[arms[0]]["JF"]
        rows.append(row)
        print(video, gain_key, round(row[gain_key], 2), flush=True)
    summary = {arm: {k: mean(r[arm][k] for r in rows) for k in ("J", "F", "JF")} for arm in arms}
    for arm in arms:
        summary[arm].update({k: sum(r[arm][k] for r in rows) for k in ("windows", "invalid", "empty", "multi")})
    gains = [r[gain_key] for r in rows]
    summary[gain_key] = mean(gains)
    summary.update(wins=sum(g > 1e-9 for g in gains),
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
    parser.add_argument("--baseline", type=Path, help="reuse the saved short arm candidates and compare its decisions")
    args = parser.parse_args()
    if args.baseline and (args.baseline.resolve() == args.output.resolve() or
                          args.stage == "generate" or args.arm == "short_repeat"):
        parser.error("--baseline requires a separate output and applies only to non-repeat selection/scoring")
    if args.stage != "score" and not args.arm:
        parser.error("--arm is required for candidate generation and selection")
    {"generate": generate, "select": select, "score": score}[args.stage](args, load_plan(args.plan))


if __name__ == "__main__":
    main()
