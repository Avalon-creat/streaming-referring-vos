"""Run the repeated-expression C arm against saved, same-model MeViS results."""

import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from mevis_paired import MODES, digest, evaluate, load_plan, protocol_hash, validate


def repeat_query(prompt, sentence):
    ending = "Output JSON only."
    if not prompt.endswith("\n" + ending):
        raise ValueError("Unexpected final output instruction")
    return prompt[:-len(ending)] + f"Referring expression: {sentence}\n" + ending


class RepeatQueryReplay:
    """Reuse A/B answers in the original evaluator; only C invokes the model."""

    def __init__(self, model, baseline, sentence):
        self.model = model
        self.baseline = baseline
        self.sentence = sentence
        self.calls = 0
        self.hashes = []

    def ask(self, images, prompt, max_new_tokens):
        window, offset = divmod(self.calls, len(MODES))
        mode = MODES[offset]
        self.calls += 1
        saved = self.baseline["decisions"][mode][window]
        if mode != "C" or window == 0:
            if digest(prompt.encode()) != saved["prompt_hash"]:
                raise ValueError(f"Baseline prompt mismatch at frame {saved['frame']} in {mode}")
        if mode != "C":
            return saved["answer"]
        actual = repeat_query(prompt, self.sentence)
        self.hashes.append(digest(actual.encode()))
        return self.model.ask(images, actual, max_new_tokens=max_new_tokens)


def main():
    import transformers
    from rvos.language import VisionLanguageModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("experiments/mevis12.json"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/mevis12_cache"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/mevis12_9b"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mevis12_9b_repeat"))
    parser.add_argument("--model", type=Path, default=Path("checkpoints/Qwen3.5-9B"))
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Choose a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    model = None
    pairs = []
    for sample in load_plan(args.plan):
        video = sample["video"]
        cache = args.cache / video
        raw = (cache / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        validate(manifest, sample)
        baseline_bytes = (args.baseline / f"{video}.json").read_bytes()
        baseline = json.loads(baseline_bytes)
        expected = dict(input_hash=digest(raw), model=str(args.model.resolve()),
                        transformers=transformers.__version__, protocol=protocol_hash())
        if baseline["sample"] != sample or any(baseline["identity"].get(k) != v for k,v in expected.items()):
            raise ValueError(f"Incompatible baseline for {video}: check cache, checkpoint, environment and code")
        identity = dict(**expected, baseline_hash=digest(baseline_bytes), variant_hash=digest(Path(__file__).read_bytes()))
        path = args.output / f"{video}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["identity"] != identity or result["sample"] != sample:
                raise ValueError(f"Incompatible previous result: {path}")
        else:
            if model is None:
                model = VisionLanguageModel(args.model)
            replay = RepeatQueryReplay(model, baseline, sample["sentence"])
            full = evaluate(sample, manifest, cache, replay)
            rows = full["decisions"]["C"]
            for row, actual_hash in zip(rows, replay.hashes, strict=True):
                row["prompt_hash"] = actual_hash
            result = dict(sample=sample, identity=identity, decisions={"C": rows}, scores={"C": full["scores"]["C"]})
            with TemporaryDirectory(dir=args.output) as tmp:
                dest = Path(tmp) / "result.json"
                dest.write_text(json.dumps(result, ensure_ascii=False, indent=1))
                dest.replace(path)
        before, after = [r["scores"]["C"]["all"]["JF"] * 100 for r in (baseline, result)]
        pairs.append((before, after))
        print(f"{video} {sample['group']}  {before:.2f} -> {after:.2f}  delta={after-before:+.2f}", flush=True)
    old, new = zip(*pairs)
    wins = sum(b-a > 1e-7 for a,b in pairs)
    losses = sum(a-b > 1e-7 for a,b in pairs)
    print(f"Mean J&F: {mean(old):.2f} -> {mean(new):.2f}  delta={mean(new)-mean(old):+.2f}  "
          f"W/T/L={wins}/{len(pairs)-wins-losses}/{losses}")


if __name__ == "__main__":
    main()
