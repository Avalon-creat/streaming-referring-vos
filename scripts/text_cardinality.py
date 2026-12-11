"""Classify the target cardinality of isolated MeViS expressions and linguistic controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

LABELS = ("single", "multiple", "unclear")
PROMPT = """Does the expression refer to one target object or multiple target objects?
If the number of targets cannot be determined from the wording alone, answer unclear.
Return only one label: single, multiple, or unclear.

Expression: {sentence}"""
ROOT = Path(__file__).resolve().parents[1]


def cases():
    plan = json.loads((ROOT / "experiments/mevis12.json").read_text())
    controls = json.loads((ROOT / "experiments/cardinality_controls.json").read_text())
    # The paired plan was curated for one annotated target per expression.
    for sample in plan:
        yield dict(source="mevis12", id=sample["video"], sentence=sample["sentence"], expected="single")
    for pair in controls["pairs"]:
        for label in ("single", "multiple"):
            yield dict(source="paired", id=pair["name"] + "_" + label, pair=pair["name"],
                       sentence=pair[label], expected=label)
    for i, sentence in enumerate(controls["unclear"]):
        yield dict(source="ambiguous", id=f"ambiguous_{i+1}", sentence=sentence, expected="unclear")


def evaluate(model):
    rows = []
    for item in cases():
        question = PROMPT.format(sentence=item["sentence"])
        answer = model.ask([], question, max_new_tokens=32)
        label = answer.strip().lower()
        prediction = label if label in LABELS else "invalid"
        rows.append(dict(**item, answer=answer, prediction=prediction, correct=prediction == item["expected"]))
    summaries = {}
    for group in ("mevis12", "paired", "ambiguous"):
        subset = [r for r in rows if r["source"] == group]
        confusion = {label: dict(Counter(r["prediction"] for r in subset if r["expected"] == label))
                     for label in LABELS}
        hits = sum(r["correct"] for r in subset)
        summaries[group] = dict(correct=hits, total=len(subset), accuracy=hits/len(subset), confusion=confusion)
    pairs = {}
    for row in rows:
        if "pair" in row:
            pairs.setdefault(row["pair"], []).append(row["correct"])
    summaries["both_members_correct"] = {name: all(values) for name, values in pairs.items()}
    return rows, summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B"))
    p.add_argument("--output", type=Path, default=Path("outputs/text_cardinality_9b.json"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output filename")
    import transformers
    from rvos.language import VisionLanguageModel
    rows, summaries = evaluate(VisionLanguageModel(args.model))
    result = dict(model=str(args.model.resolve()), transformers=transformers.__version__, prompt_template=PROMPT,
                  do_sample=False, max_new_tokens=32, rows=rows, summary=summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
