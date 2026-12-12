"""Paired backend experiment: shared SAM tracks, independent causal event histories."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image

from compare_qwen import read_selection
from mevis_paired import digest, load_plan, metrics
from mevis_short_e2e import candidates, selected_mask, selection_prompt, write_json
from replay_deepseek import SETTINGS, SIDES, ask
from rvos.memory import TrackMemory


def load(path):
    return json.loads(path.read_text())


def evidence(src, sample):
    info = load(src / "input.json")
    if info["sample"] != sample or info["frames"] <= 0:
        raise ValueError(f"Unexpected candidate manifest: {src}")
    hashes = [(digest((src / f"{i}.npz").read_bytes()), digest((src / f"{i}.png").read_bytes()))
              for i in range(info["frames"])]
    return info["frames"], digest(json.dumps([info, hashes]).encode())


def visual_frames(t, sampling):
    if sampling == "recent8":
        return list(range(max(0, t - 7), t + 1))
    if sampling != "uniform16":
        raise ValueError(f"Unknown visual sampling: {sampling}")
    # Last frame of each equal-duration bin; include the current frame.
    start = max(0, t - 15)
    length = t - start + 1
    count = min(8, length)
    return [start + k * length // count - 1 for k in range(1, count + 1)]


def run_video(args, sample, infer, schedule=None, sampling="recent8"):
    src = args.images / "short" / sample["video"]
    n, shared = evidence(src, sample)
    dest = args.output / args.stage / sample["video"]
    dest.mkdir(parents=True, exist_ok=True)
    memory = TrackMemory(sample["sentence"])
    backend = SETTINGS if args.stage == "deepseek" else dict(model=str(args.model.resolve()), max_new_tokens=512,
                                                             do_sample=False)
    calls = []
    selected = None
    for t in range(n):
        ids, masks = candidates(src, t)
        memory.observe(t, ids, masks)
        if schedule is None:
            if t % 8:
                continue
        else:
            reasons = schedule.step(t, ids, masks, selected)
            if not reasons:
                continue
        shown = visual_frames(t, sampling)
        visible = {i: sorted(memory.positions[i]) for i in shown}
        pool = sorted(set().union(*visible.values()))
        comparison = memory.comparison(pool, max(0, t-8), t, (masks.shape[2], masks.shape[1]))
        case = dict(frame=t, shown=shown, visible={str(i): v for i,v in visible.items()}, ids=pool, comparison=comparison)
        prompt = selection_prompt(memory, case, "short")
        key = dict(evidence=shared, backend=backend, prompt_hash=digest(prompt.encode()), frame=t)
        path = dest / f"{t}.json"
        cached = path.exists()
        if cached:
            row = load(path)
            if row["identity"] != key:
                raise ValueError(f"Input or configuration changed: {path}; use a fresh output")
        else:
            images = [(src / f"{i}.png").read_bytes() for i in shown]
            start = perf_counter()
            response = infer(prompt, images)
            row = dict(identity=key, prompt=prompt, shown=shown, visible_ids=visible[t],
                       seconds=perf_counter()-start, response=response)
        answer = row["response"]["answer"]
        selected = read_selection(answer, visible[t], window=True)
        updates = memory.accept(answer, visible)[1] if selected is not None else []
        if cached:
            if (row["selected"], row["updates"]) != (selected, updates):
                raise ValueError(f"Decision protocol changed: {path}")
        else:
            row.update(selected=selected, updates=updates)
            write_json(path, row)
        if schedule is not None:
            calls.append(dict(frame=t, reasons=reasons, selected=selected, seconds=row["seconds"]))
        print(args.stage, sample["video"], t, selected, "cached" if cached else "saved", flush=True)

    return dict(evidence=shared, frames=n, calls=calls)


def score_video(args, sample, split):
    from rvos.metrics import boundary_accuracy, region_similarity
    video = sample["video"]
    src = args.images / "short" / video
    n, shared = evidence(src, sample)
    expr = next(e for e in split.expressions(video) if e.expression_id == sample["expression"])
    targets = split.target_masks(expr)
    if expr.text != sample["sentence"] or len(targets) != n:
        raise ValueError(f"Annotation mismatch: {video}")
    scores = {s: {"all": [], "both_valid": []} for s in SIDES}
    counts = {s: Counter() for s in SIDES}
    first = dict(selection=None, updates=None)
    common = 0
    for t in range(0,n,8):
        rows = {s: load(args.output / s / video / f"{t}.json") for s in SIDES}
        for s,r in rows.items():
            if r["identity"]["evidence"] != shared or r["identity"]["frame"] != t:
                raise ValueError(f"Unpaired input: {video}/{t}")
            ids = r["selected"]
            counts[s].update(windows=1, invalid=int(ids is None), empty=int(ids == []),
                             multi=int(len(ids or []) > 1), events=len(r["updates"]), seconds=r["seconds"])
            usage = r["response"].get("usage") or {}
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if k in usage:
                    counts[s][k] += usage[k]
        a,b = (rows[s] for s in SIDES)
        if t == 0 and a["prompt"] != b["prompt"]:
            raise ValueError(f"First-frame prompts differ: {video}")
        for label, field in (("selection","selected"), ("updates","updates")):
            if first[label] is None and a[field] != b[field]:
                first[label] = t
        both = all(r["selected"] is not None for r in rows.values())
        common += both
        for i in range(t,min(t+8,n)):
            ids, masks = candidates(src,i)
            for s,r in rows.items():
                pred = selected_mask(ids, masks, r["selected"], targets[i])
                value = region_similarity(pred,targets[i]), boundary_accuracy(pred,targets[i])
                scores[s]["all"].append(value)
                if both:
                    scores[s]["both_valid"].append(value)
    return dict(scores={s:{k:metrics(v,0) for k,v in scores[s].items()} for s in SIDES},
                counts=counts, first_difference=first, both_valid_windows=common)


def qwen_inference(path):
    from rvos.language import VisionLanguageModel
    model = VisionLanguageModel(path)

    def infer(prompt, images):
        frames = []
        for data in images:
            with Image.open(io.BytesIO(data)) as im:
                frames.append(im.convert("RGB"))
        return dict(answer=model.ask(frames, prompt, max_new_tokens=512))
    return infer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*SIDES, "score"))
    for k,v in dict(images="outputs/mevis12_short_e2e.74xkUHhR", output="outputs/mevis12_backend_e2e",
                    split="data/mevis/valid_u", plan="experiments/mevis12.json",
                    model="/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B").items():
        p.add_argument("--"+k, type=Path, default=Path(v))
    args = p.parse_args()
    plan = load_plan(args.plan)
    if args.stage == "score":
        from rvos.mevis import MevisSplit
        split = MevisSplit(args.split)
        videos = {s["video"]:score_video(args,s,split) for s in plan}
        summary = {}
        for side in SIDES:
            totals = Counter()
            for v in videos.values():
                totals.update(v["counts"][side])
            summary[side] = dict(counts=totals)
            for scope in ("all","both_valid"):
                values = [v["scores"][side][scope] for v in videos.values() if v["scores"][side][scope]]
                summary[side][scope] = dict(videos=len(values), mean_JF_percent=(
                    100*mean(v["JF"] for v in values) if values else None))
        delta = {video:100*(v["scores"]["deepseek"]["all"]["JF"]-v["scores"]["qwen"]["all"]["JF"])
                 for video,v in videos.items()}
        wins = sum(d>1e-7 for d in delta.values())
        losses = sum(d< -1e-7 for d in delta.values())
        summary.update(deepseek_delta_points=mean(delta.values()), wins=wins, losses=losses, ties=len(delta)-wins-losses)
        write_json(args.output / "report.json", dict(summary=summary, videos=videos, delta_points=delta))
        print(json.dumps(summary, indent=2))
        return
    infer = ask
    if args.stage == "qwen":
        infer = qwen_inference(args.model)
    for sample in plan:
        run_video(args, sample, infer)


if __name__ == "__main__":
    main()
