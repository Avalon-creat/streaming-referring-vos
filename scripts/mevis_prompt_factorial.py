"""Compare prompt length and final repetition under identical baseline-C histories."""
import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from PIL import Image

from compare_qwen import read_selection
from mevis_paired import digest, load_plan, metrics, protocol_hash, validate
from mevis_repeat_query import repeat_query
from rvos.memory import TrackMemory

ARMS = ("original", "original_repeat", "short", "short_repeat")
SHORT = """Select the single target for the latest frame using only the inputs above. IDs persist across frames. Distinguish the referred object from contextual objects. Use consecutive images for actions, ID-linked history for past events, and latest evidence for current conditions. Compare candidates over common frames; camera motion and perspective affect image speed.
Reconsider each window. Select at most one currently visible ID satisfying the full expression, including a continuing match. Revise when warranted. Return [] only if none is supported.
Record only new, relevant, distinguishing observations visible in this window, including partial evidence for unselected tracks. Cite the observed ID and supporting supplied frames where visible. Skip already recorded continuations; keep relevant changes and distinct recurrences. No new evidence means events=[], independently of selection.
Return exactly one JSON object: selected_ids (integer ID array), events (array of objects with integer id, short factual observation string, and integer frames array). Keep selection consistent with full matches; partial evidence alone is insufficient.
Output JSON only."""


def questions(memory, case):
    t = case["frame"]
    base = memory.prompt(case["shown"], case["ids"], case["visible"][str(t)], case["comparison"])
    first, marker, rest = base.partition("TASK 2 —")
    if not marker:
        raise ValueError("Unknown baseline prompt")
    original = first + "\nThis expression has one target. Choose at most one currently visible ID.\n" + marker + rest
    header, marker, _ = base.partition("\nEach image shows numbered object tracks.")
    if not marker:
        raise ValueError("Unknown baseline input block")
    short = header + "\n" + SHORT
    return dict(zip(ARMS, (original, repeat_query(original, memory.sentence),
                           short, repeat_query(short, memory.sentence))))


def evaluate(sample, manifest, cache, baseline, repeated, model):
    memory = TrackMemory(sample["sentence"])
    rows = {arm: [] for arm in ARMS}
    series = {arm: [] for arm in ARMS}
    for case, old, rep in zip(manifest["cases"], baseline["decisions"]["C"],
                              repeated["decisions"]["C"], strict=True):
        t = case["frame"]
        prompts = questions(memory, case)
        if old["frame"] != t or rep["frame"] != t or digest(prompts["original"].encode()) != old["prompt_hash"]:
            raise ValueError(f"Original prompt or frame mismatch: {t}")
        images = []
        for i in case["shown"]:
            path = cache / f"{i}.png"
            if digest(path.read_bytes()) != manifest["images"][i]:
                raise ValueError(f"Changed cached image: {path}")
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        for arm, prompt in prompts.items():
            fingerprint = digest(prompt.encode())
            source = old if arm == "original" else rep if arm == "original_repeat" else None
            reused = source is not None and source["prompt_hash"] == fingerprint
            answer = source["answer"] if reused else model.ask(images, prompt, max_new_tokens=512)
            selected = read_selection(answer, case["visible"][str(t)], window=True)
            if selected is not None and len(selected) > 1:
                selected = None
            track = str(selected[0]) if selected else None
            for frame in manifest["frame_scores"][t:t+8]:
                series[arm].append(frame["tracks"].get(track, frame["empty"]))
            rows[arm].append(dict(frame=t, prompt_hash=fingerprint, prompt_chars=len(prompt),
                                  reused=reused, selected=selected, answer=answer))
        # Advance all four arms with the same past evidence, only after scoring this window.
        for event in old["updates"]:
            memory.events.setdefault(event["id"], []).append(
                {"observation": event["observation"], "frames": event["frames"]})
    scores = {arm: metrics(values, 0) for arm, values in series.items()}
    if scores["original"] != baseline["scores"]["C"]["all"]:
        raise ValueError("Original baseline scores did not reproduce")
    return dict(sample=sample, decisions=rows, scores=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(plan="experiments/mevis12.json", cache="outputs/mevis12_cache",
                             baseline="outputs/mevis12_9b", repeated="outputs/mevis12_9b_repeat",
                             output="outputs/mevis12_9b_factorial", model="checkpoints/Qwen3.5-9B").items():
        p.add_argument("--" + key, type=Path, default=Path(default))
    args = p.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.repeated.resolve()):
        p.error("Use a separate output directory")
    import transformers
    from rvos.language import VisionLanguageModel
    import mevis_repeat_query

    args.output.mkdir(parents=True, exist_ok=True)
    model = None
    results = []
    for sample in load_plan(args.plan):
        video = sample["video"]
        name = video + ".json"
        cache = args.cache / video
        raw = (cache / "manifest.json").read_bytes()
        m = json.loads(raw)
        validate(m, sample)
        old_bytes, rep_bytes = [(folder / name).read_bytes() for folder in (args.baseline, args.repeated)]
        old, rep = map(json.loads, (old_bytes, rep_bytes))
        expected = dict(input_hash=digest(raw), model=str(args.model.resolve()),
                        transformers=transformers.__version__, protocol=protocol_hash())
        if any(r["sample"] != sample or any(r["identity"].get(k) != v for k,v in expected.items())
               for r in (old, rep)) or rep["identity"]["baseline_hash"] != digest(old_bytes):
            raise ValueError(f"Incompatible source runs: {video}")
        identity = dict(**expected, baseline_hash=digest(old_bytes), repeat_hash=digest(rep_bytes),
                        code=digest(Path(__file__).read_bytes() + Path(mevis_repeat_query.__file__).read_bytes()))
        path = args.output / name
        if path.exists():
            result = json.loads(path.read_text())
            if result["identity"] != identity or result["sample"] != sample:
                raise ValueError(f"Incompatible saved result: {path}")
        else:
            if model is None:
                model = VisionLanguageModel(args.model)
            result = evaluate(sample, m, cache, old, rep, model)
            result["identity"] = identity
            with TemporaryDirectory(dir=args.output) as tmp:
                dest = Path(tmp) / name
                dest.write_text(json.dumps(result, ensure_ascii=False, indent=1))
                dest.replace(path)
        results.append(result)
        print(video, {arm: round(result["scores"][arm]["JF"]*100, 2) for arm in ARMS}, flush=True)
    scores = {}
    for arm in ARMS:
        rows = [row for r in results for row in r["decisions"][arm]]
        scores[arm] = mean(r["scores"][arm]["JF"] for r in results)*100
        print(f"{arm}: J&F={scores[arm]:.2f}, invalid={sum(r['selected'] is None for r in rows)}/{len(rows)}, "
              f"reused={sum(r['reused'] for r in rows)}, mean prompt chars={mean(r['prompt_chars'] for r in rows):.0f}")
    long_gain = scores["original_repeat"] - scores["original"]
    short_gain = scores["short_repeat"] - scores["short"]
    print(f"Repeat effect (JF points): original={long_gain:+.2f}, short={short_gain:+.2f}, "
          f"interaction (short-original)={short_gain-long_gain:+.2f}")


if __name__ == "__main__":
    main()
