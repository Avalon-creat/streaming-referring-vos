"""Replay three saved videos with only the final output contract replaced."""
import argparse
import json
from pathlib import Path

from PIL import Image

from compare_qwen import read_selection
from mevis_short_e2e import OUTPUT_FORMAT, write_json

VIDEOS = ("521a90b654ca", "3ab5432a1927", "6b9e77720852")
OLD_FORMAT = """Output JSON only, with exactly these fields:
- selected_ids: an array of integer track IDs visible in the current frame.
- events: an array of objects with integer id, factual observation string,
  and an array of supporting frame indices named frames."""


def replay(args, model):
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for video in VIDEOS:
        directory = args.images / "short" / video
        old = json.loads((args.logs / "short" / video / "decisions.json").read_text())
        info = json.loads((directory / "input.json").read_text())
        if info["sample"]["video"] != video or [r["frame"] for r in old] != list(range(0, info["frames"], 8)):
            raise ValueError(f"Unexpected source windows for {video}")
        rows = []
        for r in old:
            if not r["prompt"].endswith(OLD_FORMAT):
                raise ValueError("Source prompt has an unexpected output contract")
            question = r["prompt"][:-len(OLD_FORMAT)] + OUTPUT_FORMAT
            previous = read_selection(r["answer"], r["visible_ids"], window=True)
            if previous != r["selected"]:
                raise ValueError("Baseline parser disagrees with the recorded selection")
            images = []
            for i in r["shown"]:
                with Image.open(directory / f"{i}.png") as image:
                    images.append(image.convert("RGB"))
            answer = model.ask(images, question, max_new_tokens=512)
            selected = read_selection(answer, r["visible_ids"], window=True)
            rows.append(dict(frame=r["frame"], shown=r["shown"], prompt=question, answer=answer,
                             old_answer=r["answer"], old_selected=previous, selected=selected))
        write_json(args.output / f"{video}.json", rows)
        summaries[video] = counts(rows)
        print(video, summaries[video], flush=True)
    total = {k: sum(s[k] for s in summaries.values()) for k in next(iter(summaries.values()))}
    for summary in [*summaries.values(), total]:
        for arm in ("old", "new"):
            summary[arm + "_rate"] = summary[arm + "_valid"] / summary["windows"]
    write_json(args.output / "report.json", dict(model=str(args.model), videos=summaries, total=total))
    print(f"Parser success: {total['old_rate']:.1%} -> {total['new_rate']:.1%} ({total['windows']} windows)")


def counts(rows):
    result = dict(windows=len(rows))
    for arm, key in (("old", "old_selected"), ("new", "selected")):
        result[arm + "_valid"] = sum(r[key] is not None for r in rows)
        result[arm + "_empty"] = sum(r[key] == [] for r in rows)
        result[arm + "_multi"] = sum(len(r[key] or []) > 1 for r in rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("outputs/mevis12_multi_2ad1c33"))
    p.add_argument("--images", type=Path, default=Path("outputs/mevis12_short_e2e.74xkUHhR"))
    p.add_argument("--output", type=Path, default=Path("outputs/format_replay_3"))
    p.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new --output directory")
    from rvos.language import VisionLanguageModel
    replay(args, VisionLanguageModel(args.model))


if __name__ == "__main__":
    main()
