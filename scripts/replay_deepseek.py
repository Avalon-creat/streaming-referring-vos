"""Replay saved Qwen windows through DeepSeek, checkpointing each response before scoring."""
import argparse
import base64
import json
import os
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

from compare_qwen import read_selection
from mevis_paired import digest, metrics
from mevis_short_e2e import candidates, selected_mask, write_json
from replay_output_format import VIDEOS

MODEL = "deepseek-flash"
SETTINGS = dict(model=MODEL, temperature=0, max_tokens=512, thinking={"type": "disabled"})
SIDES = ("qwen", "deepseek")


def ask(prompt, images):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY in the environment")
    content = []
    for image in images:
        uri = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=uri, detail="original")))
    content.append(dict(type="text", text=prompt))
    payload = dict(**SETTINGS, messages=[dict(role="user", content=content)])
    request = Request("https://api.deepseek.com/chat/completions", json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urlopen(request, timeout=180) as response:
        data = json.load(response)
    choice = data["choices"][0]
    return dict(answer=choice["message"].get("content") or "", response_id=data["id"],
                model=data["model"], finish_reason=choice["finish_reason"], usage=data.get("usage"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=Path("outputs/format_replay_3"))
    p.add_argument("--images", type=Path, default=Path("outputs/mevis12_short_e2e.74xkUHhR"))
    p.add_argument("--split", type=Path, default=Path("data/mevis/valid_u"))
    p.add_argument("--output", type=Path, default=Path("outputs/deepseek_flash_replay_3"))
    args = p.parse_args()
    from rvos.mevis import MevisSplit
    from rvos.metrics import region_similarity, boundary_accuracy

    split = MevisSplit(args.split)
    ref_report = json.loads((args.reference / "report.json").read_text())
    videos = {}
    bear8 = {}
    for video in VIDEOS:
        src = args.images / "short" / video
        info = json.loads((src / "input.json").read_text())
        sample = info["sample"]
        reference = json.loads((args.reference / f"{video}.json").read_text())
        expr = next(e for e in split.expressions(video) if e.expression_id == sample["expression"])
        targets = split.target_masks(expr)
        if (sample["video"] != video or expr.text != sample["sentence"] or info["frames"] != len(targets)
                or [r["frame"] for r in reference] != list(range(0, len(targets), 8))):
            raise ValueError(f"Source windows or annotations mismatch for {video}")
        dest = args.output / video
        dest.mkdir(parents=True, exist_ok=True)
        counts = {s: dict(valid=0, empty=0, multi=0) for s in SIDES}
        scores = {s: {"all": [], "both_valid": []} for s in SIDES}
        common = 0
        for r in reference:
            t, prompt = r["frame"], r["prompt"]
            if r["shown"] != list(range(max(0, t-7), t+1)):
                raise ValueError(f"Unexpected image order at {video}/{t}")
            prefix = "Track IDs visible in the latest frame: "
            visible, = [json.loads(line[len(prefix):]) for line in prompt.splitlines() if line.startswith(prefix)]
            images = [(src / f"{i}.png").read_bytes() for i in r["shown"]]
            identity = dict(settings=SETTINGS, detail="original", prompt_hash=digest(prompt.encode()),
                            image_hashes=[digest(im) for im in images], shown=r["shown"])
            qwen = read_selection(r["answer"], visible, window=True)
            if qwen != r["selected"]:
                raise ValueError(f"Qwen parser mismatch at {video}/{t}")
            path = dest / f"{t}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if row["identity"] != identity or row["qwen_answer"] != r["answer"]:
                    raise ValueError(f"Changed input: {path}")
            else:
                api = ask(prompt, images)
                row = dict(frame=t, identity=identity, prompt=prompt, qwen_answer=r["answer"], api=api,
                           qwen_selected=qwen, deepseek_selected=read_selection(api["answer"], visible, window=True))
                write_json(path, row)
            selections = dict(qwen=qwen, deepseek=read_selection(row["api"]["answer"], visible, window=True))
            if video == "3ab5432a1927" and t == 8:
                bear8 = selections
            both = all(ids is not None for ids in selections.values())
            common += both
            for side, ids in selections.items():
                counts[side]["valid"] += ids is not None
                counts[side]["empty"] += ids == []
                counts[side]["multi"] += len(ids or []) > 1
            for f in range(t, min(t+8, len(targets))):
                ids, masks = candidates(src, f)
                for side, chosen in selections.items():
                    pred = selected_mask(ids, masks, chosen, targets[f])
                    value = region_similarity(pred, targets[f]), boundary_accuracy(pred, targets[f])
                    scores[side]["all"].append(value)
                    if both:
                        scores[side]["both_valid"].append(value)
            print(video, t, selections, flush=True)
        videos[video] = dict(windows=len(reference), both_valid_windows=common, counts=counts,
                             scores={s: {k: metrics(v, 0) for k,v in scores[s].items()} for s in SIDES})
    summary = {}
    for side in SIDES:
        summary[side] = {}
        for scope in ("all", "both_valid"):
            values = [v["scores"][side][scope] for v in videos.values() if v["scores"][side][scope]]
            summary[side][scope] = dict(videos=len(values), mean_JF_percent=(
                100*mean(m["JF"] for m in values) if values else None))
        summary[side]["valid_windows"] = sum(v["counts"][side]["valid"] for v in videos.values())
    report = dict(qwen_model=ref_report["model"], settings=SETTINGS, windows=sum(v["windows"] for v in videos.values()),
                  bear_frame_8=bear8, videos=videos, summary=summary)
    write_json(args.output / "report.json", report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
