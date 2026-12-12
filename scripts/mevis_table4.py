"""Run from the repository root with PYTHONPATH=$PWD/src."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from mevis_backend_e2e import load, qwen_inference, run_video
from mevis_trigger import Schedule
from mevis_short_e2e import candidates, selected_mask, write_json


def entries(split):
    videos = load(split / "meta_expressions.json")["videos"]
    for video, meta in sorted(videos.items()):
        for eid, expr in sorted(meta["expressions"].items()):
            yield dict(video=video, expression=eid, sentence=expr["exp"]), len(meta["frames"])


def prepare(args):
    from PIL import Image
    from rvos.language import FALLBACK_PHRASE, VisionLanguageModel, propose_phrase, shrink_frame

    model = VisionLanguageModel(args.model)
    videos = load(args.split / "meta_expressions.json")["videos"]
    for sample, _ in entries(args.split):
        dest = case_dir(args, sample)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "sample.json"
        if path.exists():
            saved = load(path)
            if any(saved[k] != val for k, val in sample.items()):
                raise ValueError(f"Changed expression: {path}")
            continue
        video = sample["video"]
        first = videos[video]["frames"][0]
        with Image.open(args.split / "JPEGImages" / video / f"{first}.jpg") as image:
            phrase = propose_phrase(model, shrink_frame(image.convert("RGB"), 640), sample["sentence"])
        phrase = phrase or FALLBACK_PHRASE
        write_json(path, dict(sample, phrase=phrase))
        print("phrase", sample["video"], sample["expression"], phrase, flush=True)


def generate(args):
    import numpy as np
    from rvos.referring import _marked_frame
    from rvos.sam3_model import build_sam3_instance_model
    from rvos.streaming import InstanceTracker
    from rvos.video_io import iter_frames
    model = build_sam3_instance_model(args.sam3)
    for entry, n in entries(args.split):
        dest = case_dir(args, entry)
        sample = load(dest / "sample.json")
        video, phrase = sample["video"], sample["phrase"]
        cache = args.output / "tracks" / video / hashlib.sha256(phrase.encode()).hexdigest()
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
                path = Path(tmp) / "frames"
                path.mkdir()
                tracker = InstanceTracker(model, phrase)
                count = 0
                for t, frame in enumerate(iter_frames(args.split / "JPEGImages" / video)):
                    obs = tracker.step(frame)
                    _marked_frame(frame, obs, 640, "center").save(path / f"{t}.png")
                    np.savez_compressed(path / f"{t}.npz", ids=obs.track_ids,
                                        masks=np.packbits(obs.masks, axis=-1), width=frame.width)
                    count += 1
                del tracker
                if count != n or not n:
                    raise ValueError(f"Frame count mismatch for {video}")
                path.rename(cache)
                print("tracks", video, phrase, count, flush=True)
        view = dest / "short" / video
        view.mkdir(parents=True, exist_ok=True)
        if not (view / "input.json").exists():
            for item in cache.iterdir():
                link = view / item.name
                if not link.exists():
                    os.link(item, link)
            write_json(view / "input.json", dict(sample=sample, frames=n))


def case_dir(args, sample):
    return args.output / "expressions" / sample["video"] / sample["expression"]


def select(args):
    infer = qwen_inference(args.model)
    for entry, _ in entries(args.split):
        dest = case_dir(args, entry)
        path = dest / "iou" / entry["video"] / "timeline.json"
        if path.exists():
            continue
        sample = load(dest / "sample.json")
        opts = SimpleNamespace(stage="iou", images=dest, output=dest, model=args.model)
        timeline = run_video(opts, sample, infer, Schedule("iou", 0.1))
        write_json(path, timeline)


def score(args):
    import numpy as np
    from pycocotools import mask as coco
    from streamingrvos_metrics import db_eval_iou, db_eval_boundary

    videos = load(args.split / "meta_expressions.json")["videos"]
    masks_by_annotation = load(args.split / "mask_dict.json")
    rows = []
    for video, metadata in videos.items():
        n = len(metadata["frames"])
        for eid, expr in metadata["expressions"].items():
            dest = case_dir(args, dict(video=video, expression=eid))
            timeline = load(dest / "iou" / video / "timeline.json")
            calls = {r["frame"]: r for r in timeline["calls"]}
            if timeline["frames"] != n or not set(range(0, n, 8)) <= calls.keys():
                raise ValueError(f"Incomplete: {dest}")
            js, fs = [], []
            for t in range(n):
                if t in calls:
                    ids = calls[t]["selected"]
                tracks, masks = candidates(dest / "short" / video, t)
                target = np.zeros(masks.shape[1:], dtype=np.uint8)
                for anno_id in expr["anno_id"]:
                    rle = masks_by_annotation[str(anno_id)][t]
                    if rle:
                        target += coco.decode(rle)
                prediction = selected_mask(tracks, masks, ids, target)
                js.append(float(db_eval_iou(target, prediction)))
                fs.append(float(db_eval_boundary(target, prediction)))
            j, f = mean(js), mean(fs)
            rows.append(dict(video=video, expression=eid, J=j, F=f, JF=(j + f) / 2,
                             calls=len(calls), extra=sum(t % 8 != 0 for t in calls),
                             invalid=sum(r["selected"] is None for r in calls.values()),
                             empty=sum(r["selected"] == [] for r in calls.values())))
    summary = {k+"_percent":100*mean(r[k] for r in rows) for k in ("J","F","JF")}
    summary.update({k:sum(r[k] for r in rows) for k in ("calls","extra","invalid","empty")})
    summary.update(videos=len(videos), expressions=len(rows))
    write_json(args.output / "report.json", dict(
        benchmark="MeViS original valid_u (StreamingRVOS Table 4)",
        metadata_sha256=hashlib.sha256((args.split / "meta_expressions.json").read_bytes()).hexdigest(),
        metrics_revision="295825bd417d30af3da5d24bf3455ccd06038371",
        language_model=str(args.model.resolve()), summary=summary, expressions=rows,
    ))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inventory","prepare","generate","select","score"))
    for key, default in dict(split="data/mevis/table4_valid_u", output="/root/autodl-tmp/rvos/mevis_table4_793_qwen35",
                             sam3="checkpoints/sam3.pt",
                             model="/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B").items():
        p.add_argument("--"+key.replace("_","-"), type=Path, default=Path(default))
    args = p.parse_args()
    if args.stage == "inventory":
        items = list(entries(args.split))
        print("videos",len({e["video"] for e,n in items}), "expressions",len(items),
              "periodic calls",sum((n+7)//8 for e,n in items))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = args.output / "config.json"
        config = {k:str(v.resolve()) for k,v in vars(args).items() if k != "stage"}
        if manifest.exists() and load(manifest) != config:
            raise ValueError("Configuration changed. Choose a fresh output directory.")
        write_json(manifest, config)
        dict(prepare=prepare, generate=generate, select=select, score=score)[args.stage](args)
