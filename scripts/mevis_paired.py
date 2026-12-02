"""Paired, single-target MeViS diagnostic. See experiments/mevis12.md."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from PIL import Image

from compare_qwen import prepare_video, read_selection
from rvos.memory import TrackMemory


MODES = ("A", "B", "C")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_plan(path):
    plan = json.loads(path.read_text())
    if not plan or len({s["video"] for s in plan}) != len(plan):
        raise ValueError("Expected one expression per distinct video")
    for s in plan:
        cutoff = s["last_evidence_frame"]
        if s["group"] not in ("history", "action", "spatial"):
            raise ValueError(f"Unknown group: {s}")
        if cutoff is not None and (type(cutoff) is not int or cutoff < 0 or s["group"] != "history"):
            raise ValueError(f"Invalid evidence frame: {s}")
    return plan


def prepare(args, plan):
    from rvos.mevis import MevisSplit
    from rvos.sam3_model import build_sam3_instance_model

    split = MevisSplit(args.split)
    args.cache.mkdir(parents=True, exist_ok=True)
    model = None
    for s in plan:
        video = s["video"]
        cache = args.cache / video
        if cache.exists():
            validate(json.loads((cache / "manifest.json").read_text()), s)
            continue
        expression = next(e for e in split.expressions(video) if e.expression_id == s["expression"])
        if expression.text != s["sentence"]:
            raise ValueError(f"Expression mismatch for {video}")
        if model is None:
            model = build_sam3_instance_model(args.sam3)
        with TemporaryDirectory(dir=args.cache) as tmp:
            dest = Path(tmp) / "video"
            options = SimpleNamespace(**s, cache=dest, spatial_query="")
            prepare_video(options, split, model, score_frames=True)
            validate(json.loads((dest / "manifest.json").read_text()), s)
            dest.rename(cache)


def validate(manifest, sample):
    for key in ("video", "expression", "phrase", "sentence"):
        if manifest[key] != sample[key]:
            raise ValueError(f"Cache mismatch: {key}")
    n = len(manifest["frame_scores"])
    if not n or n != len(manifest["images"]):
        raise ValueError("Missing per-frame evidence")
    cutoff = sample["last_evidence_frame"]
    if cutoff is not None and cutoff >= n - 1:
        raise ValueError("Evidence cutoff leaves no subsequent frames")


def metrics(frames, start):
    subset = frames[start:]
    if not subset:
        return None
    j, f = map(mean, zip(*subset))
    return {"frames": len(subset), "J": j, "F": f, "JF": (j + f) / 2}


def evaluate(s, m, cache, vlm, reference=None):
    own = TrackMemory(s["sentence"])
    empty = TrackMemory(s["sentence"])
    modes = (*MODES, "fixed") if reference is not None else MODES
    frozen = TrackMemory(s["sentence"])
    reference_rows = {r["frame"]: r for r in reference["decisions"]["C"]} if reference else {}
    logs = {mode: [] for mode in modes}
    values = {mode: [] for mode in modes}
    for case in m["cases"]:
        t, shown = case["frame"], case["shown"]
        visible = {int(k): v for k, v in case["visible"].items()}
        images = []
        for index in shown:
            path = cache / f"{index}.png"
            if digest(path.read_bytes()) != m["images"][index]:
                raise ValueError(f"Cached frame changed: {path}")
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        for mode in modes:
            memory = {"C": own, "fixed": frozen}.get(mode, empty)
            prompt = memory.prompt(shown, case["ids"], visible[t], case["comparison"])
            # Preserve the entire selection instruction and evidence in all arms.
            selection, separator, event_task = prompt.partition("TASK 2 —")
            if not separator:
                raise ValueError("Memory prompt changed: review the selection-only control")
            selection += "\nThis expression has one target. Choose at most one currently visible ID.\n"
            prompt = (selection + "Return only a JSON array of selected IDs." if mode == "A"
                      else selection + separator + event_task)
            if mode == "fixed" and digest(prompt.encode()) != reference_rows[t]["prompt_hash"]:
                raise ValueError(f"Fixed history does not reproduce reference prompt at {t}")
            start = perf_counter()
            answer = vlm.ask(images, prompt, max_new_tokens=512)
            seconds = perf_counter() - start
            selected = read_selection(answer, visible[t], mode != "A")
            if selected is not None and len(selected) > 1:
                selected = None
            updates = []
            if selected is not None and mode == "C":
                _, updates = own.accept(answer, visible)
            chosen = str(selected[0]) if selected else None
            # A decision at t first affects t, then is held until the next check.
            for frame in m["frame_scores"][t:t + 8]:
                values[mode].append(frame["tracks"].get(chosen, frame["empty"]))
            logs[mode].append(dict(frame=t, shown=shown, selected=selected, seconds=seconds,
                                   answer=answer, updates=updates, candidates=visible[t],
                                   best_ids=case["best_ids"], best_iou=case["best_iou"],
                                   target_visible=case["target_visible"],
                                   prompt_hash=digest(prompt.encode())))
        if reference is not None:
            for update in reference_rows[t]["updates"]:
                frozen.events.setdefault(update["id"], []).append(
                    {"observation": update["observation"], "frames": update["frames"]}
                )
    scores = {}
    cutoff = s["last_evidence_frame"]
    for mode in modes:
        series = values[mode]
        if len(series) != len(m["images"]):
            raise ValueError("Missing frame scores")
        scores[mode] = dict(all=metrics(series, 0),
                            after=metrics(series, cutoff + 1) if cutoff is not None else None)
        # Unlike the immediate post-event tail, this suffix excludes decisions
        # that could still see the key event in their eight input images.
        clean = next((r["frame"] for r in logs[mode] if cutoff is not None
                      and min(r["shown"]) > cutoff), len(series))
        scores[mode]["outside_window"] = metrics(series, clean)
    return {"sample": s, "scores": scores, "decisions": logs}


def run(args, plan):
    from rvos.language import VisionLanguageModel
    import transformers

    args.output.mkdir(parents=True, exist_ok=True)
    vlm = None
    for s in plan:
        cache = args.cache / s["video"]
        raw = (cache / "manifest.json").read_bytes()
        m = json.loads(raw)
        validate(m, s)
        identity = dict(input_hash=digest(raw), model=str(args.model.resolve()),
                        transformers=transformers.__version__, protocol=protocol_hash())
        reference = None
        if args.reference:
            ref_bytes = (args.reference / (s["video"] + ".json")).read_bytes()
            reference = json.loads(ref_bytes)
            if (reference["sample"] != s or reference["identity"]["input_hash"] != identity["input_hash"]
                    or reference["identity"]["protocol"] != identity["protocol"]):
                raise ValueError("Incompatible reference run")
            identity["reference_hash"] = digest(ref_bytes)
        path = args.output / (s["video"] + ".json")
        if path.exists():
            old = json.loads(path.read_text())
            if old["identity"] != identity or old["sample"] != s:
                raise ValueError(f"Settings changed; use a new output directory: {path}")
            continue
        if vlm is None:
            vlm = VisionLanguageModel(args.model)
        result = evaluate(s, m, cache, vlm, reference)
        result["identity"] = identity
        with TemporaryDirectory(dir=args.output) as tmp:
            dest = Path(tmp) / "result"
            dest.write_text(json.dumps(result, ensure_ascii=False, indent=1))
            dest.replace(path)
        print(s["video"], {k: round(v["all"]["JF"], 4) for k,v in result["scores"].items()}, flush=True)


def protocol_hash():
    import compare_qwen
    from rvos import language, memory
    return digest(b"".join(Path(p).read_bytes() for p in
                          (__file__, compare_qwen.__file__, memory.__file__, language.__file__)))


def report(args, plan):
    pairs = []
    for s in plan:
        name = s["video"] + ".json"
        left, right = [json.loads((p / name).read_text()) for p in (args.left, args.right)]
        if any(r["sample"] != s for r in (left, right)) or any(
            left["identity"][k] != right["identity"][k] for k in ("input_hash", "protocol")
        ):
            raise ValueError(f"Unpaired results: {name}")
        for mode in ("A", "B"):
            if [d["prompt_hash"] for d in left["decisions"][mode]] != [
                d["prompt_hash"] for d in right["decisions"][mode]
            ]:
                raise ValueError(f"Prompt mismatch: {name} {mode}")
        pairs.append((left, right))
        print(name, s["group"], "JF delta (right-left)",
              {k: round(right["scores"][k]["all"]["JF"] - left["scores"][k]["all"]["JF"], 4) for k in MODES})
    for group in ("all", "spatial", "action", "history"):
        group_pairs = [p for p in pairs if group == "all" or p[0]["sample"]["group"] == group]
        for period in (("all", "after", "outside_window") if group == "history" else ("all",)):
            for mode in MODES:
                subset = [p for p in group_pairs if p[0]["scores"][mode][period]]
                if not subset:
                    continue
                a,b = [[p[i]["scores"][mode][period]["JF"] for p in subset] for i in (0,1)]
                wins = sum(y > x + 1e-9 for x,y in zip(a,b))
                losses = sum(x > y + 1e-9 for x,y in zip(a,b))
                print(group, period, mode, f"n={len(a)} left={mean(a):.4f} right={mean(b):.4f}",
                      f"delta={mean(b)-mean(a):+.4f} W/T/L={wins}/{len(a)-wins-losses}/{losses}")
    for side in (0, 1):
        for mode in MODES:
            rows = [r for pair in pairs for r in pair[side]["decisions"][mode]]
            print(("left","right")[side], mode, "calls", len(rows), "sec/call", round(mean(r["seconds"] for r in rows),3),
                  "invalid", sum(r["selected"] is None for r in rows),
                  "target visible but zero mask overlap", sum(r["target_visible"] and not r["best_ids"] for r in rows),
                  "multiple visible candidates", sum(len(r["candidates"]) > 1 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, default=Path("experiments/mevis12.json"))
        if name != "report":
            p.add_argument("--cache", type=Path, default=Path("outputs/mevis12_cache"))
        if name == "prepare":
            p.add_argument("--split", default="data/mevis/valid_u")
            p.add_argument("--sam3", default="checkpoints/sam3.pt")
        elif name == "run":
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--reference", type=Path, help="also replay the reference run’s C history")
        else:
            p.add_argument("--left", type=Path, required=True)
            p.add_argument("--right", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "report": report}[args.cmd](args, load_plan(args.plan))


if __name__ == "__main__":
    main()
