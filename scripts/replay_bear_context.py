"""Compare two bear expressions with and without the context-object instruction."""
import argparse
import json
from pathlib import Path

from PIL import Image

from compare_qwen import read_selection
from mevis_short_e2e import CONTEXT_RULE, OUTPUT_FORMAT, TASK, write_json

VIDEO = "3ab5432a1927"
SINGLE = "Bear chasing another bear around by walking in circle"
PAIR = "The two bears chasing each other around in a circle"


def replay(args, model):
    src = args.images / "short" / VIDEO
    sample = json.loads((src / "input.json").read_text())
    baseline = json.loads((args.reference / f"{VIDEO}.json").read_text())
    if (sample["sample"]["video"] != VIDEO or sample["sample"]["sentence"] != SINGLE
            or [r["frame"] for r in baseline] != list(range(0, sample["frames"], 8))):
        raise ValueError("Mismatched bear input or reference windows")
    old_task = TASK.replace("\n" + CONTEXT_RULE, "")
    suffix = old_task + "\n\n" + OUTPUT_FORMAT
    rows = []
    groups = {}
    pairs = {}
    for r in baseline:
        prompt = r["prompt"]
        expr_line = f"Referring expression: {SINGLE}\n"
        if not prompt.endswith(suffix) or prompt.count(expr_line) != 1:
            raise ValueError("Expected the previous output-format replay prompt")
        header = prompt[:-len(suffix)]
        prefix = "Track IDs visible in the latest frame: "
        visible, = [json.loads(line[len(prefix):]) for line in header.splitlines() if line.startswith(prefix)]
        if r["shown"] != list(range(max(0, r["frame"]-7), r["frame"]+1)):
            raise ValueError("Unexpected window")
        images = []
        for i in r["shown"]:
            with Image.open(src / f"{i}.png") as image:
                images.append(image.convert("RGB"))
        choices = {}
        for name, expression in (("chaser", SINGLE), ("mutual", PAIR)):
            for rule, task in (("before", old_task), ("after", TASK)):
                question = header.replace(expr_line, f"Referring expression: {expression}\n") + task + "\n\n" + OUTPUT_FORMAT
                reuse = name == "chaser" and rule == "before"
                answer = r["answer"] if reuse else model.ask(images, question, max_new_tokens=512)
                ids = read_selection(answer, visible, window=True)
                if reuse and (question != prompt or ids != r["selected"]):
                    raise ValueError("Baseline replay mismatch")
                key = name + "_" + rule
                counts = groups.setdefault(key, dict(invalid=0, empty=0, one=0, two=0, more_than_two=0))
                category = "invalid" if ids is None else ("empty", "one", "two", "more_than_two")[min(len(ids), 3)]
                counts[category] += 1
                choices[name, rule] = ids
                rows.append(dict(frame=r["frame"], shown=r["shown"], condition=key, prompt=question,
                                 answer=answer, selected=ids, visible_ids=visible, reused=reuse))
        for rule in ("before", "after"):
            one, two = choices["chaser", rule], choices["mutual", rule]
            paired = pairs.setdefault(rule, dict(both_valid=0, same_ids=0, one_to_two_including_chaser=0))
            if one is not None and two is not None:
                paired["both_valid"] += 1
                paired["same_ids"] += one == two
                paired["one_to_two_including_chaser"] += len(one) == 1 and len(two) == 2 and one[0] in two
        print(f"Frame {r['frame']}: {choices}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "decisions.json", rows)
    write_json(args.output / "report.json", dict(video=VIDEO, windows=len(baseline), model=str(args.model),
                                                conditions=groups, paired=pairs))
    print(json.dumps(pairs, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=Path("outputs/mevis12_short_e2e.74xkUHhR"))
    p.add_argument("--reference", type=Path, default=Path("outputs/format_replay_3"))
    p.add_argument("--output", type=Path, default=Path("outputs/bear_context_replay"))
    p.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory")
    report = json.loads((args.reference / "report.json").read_text())
    if Path(report["model"]).resolve() != args.model.resolve():
        p.error("Use the same checkpoint as the reference replay")
    from rvos.language import VisionLanguageModel
    replay(args, VisionLanguageModel(args.model))


if __name__ == "__main__":
    main()
