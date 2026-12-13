"""Eight-frame Qwen selection with per-track memory and early review."""
import hashlib
import io
import json
import re
from time import perf_counter

import numpy as np
from PIL import Image

from rvos.memory import TrackMemory


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_selection(answer, visible, window):
    text = answer.strip()
    if text.startswith("```"):
        text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text, flags=re.I)
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if window:
        if not isinstance(obj, dict) or not isinstance(obj.get("events"), list):
            return None
        obj = obj.get("selected_ids")
    if not isinstance(obj, list) or any(type(i) is not int or i not in visible for i in obj):
        return None
    return sorted(set(obj))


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


def selection_prompt(memory, case):
    base = memory.prompt(case["shown"], case["ids"], case["visible"][str(case["frame"])], case["comparison"])
    header, separator, _ = base.partition("\nEach image shows numbered object tracks.")
    if not separator:
        raise ValueError("Unexpected input header")
    return header + "\n" + TASK + "\n\n" + OUTPUT_FORMAT


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    tmp.replace(path)


def candidates(dest, t):
    with np.load(dest / f"{t}.npz") as data:
        masks = np.unpackbits(data["masks"], axis=-1, count=int(data["width"])).astype(bool)
        return data["ids"], masks


def selected_mask(ids, masks, selected, target):
    if not selected:
        return np.zeros_like(target)
    indices = np.flatnonzero(np.isin(ids, selected))
    return np.logical_or.reduce(masks[indices], axis=0) if indices.size else np.zeros_like(target)


class Schedule:
    def __init__(self, threshold):
        self.interval = 8
        self.threshold = threshold
        self.previous = {}
        self.missing = set()
        self.low = set()
        self.before_call = set()

    def step(self, frame, ids, masks, selected):
        reasons = {}
        if frame % self.interval == 0:
            reasons["periodic"] = True

        active = set(selected or [])
        # A newly accepted replacement closes the search for a single lost
        # target. With several lost IDs their correspondence is unknown.
        if len(self.missing) == 1 and active - self.before_call:
            self.missing.clear()
        current = {int(i): mask for i, mask in zip(ids, masks) if mask.any()}
        gone = (active & self.previous.keys()) - current.keys()
        self.missing.update(gone)
        arrived = current.keys() - self.previous.keys()
        if gone and current:
            reasons["disappeared"] = sorted(gone)
        if self.missing and arrived:
            reasons["recovery_candidates"] = sorted(arrived)
        self.missing.difference_update(current)

        low = set()
        for i in sorted(active & current.keys() & self.previous.keys()):
            previous, now = self.previous[i], current[i]
            overlap = np.count_nonzero(previous & now) / np.count_nonzero(previous | now)
            if overlap <= self.threshold:
                low.add(i)
                if i not in self.low:
                    reasons.setdefault("low_iou", {})[str(i)] = overlap
        self.low = low
        self.previous = current
        self.before_call = active
        return reasons


def load(path):
    return json.loads(path.read_text())


def evidence(src, sample):
    info = load(src / "input.json")
    if info["sample"] != sample or info["frames"] <= 0:
        raise ValueError(f"Unexpected candidate manifest: {src}")
    hashes = [(digest((src / f"{i}.npz").read_bytes()), digest((src / f"{i}.png").read_bytes()))
              for i in range(info["frames"])]
    return info["frames"], digest(json.dumps([info, hashes]).encode())


def run_video(args, sample, infer, schedule):
    src = args.images / "short" / sample["video"]
    n, shared = evidence(src, sample)
    dest = args.output / args.stage / sample["video"]
    dest.mkdir(parents=True, exist_ok=True)
    memory = TrackMemory(sample["sentence"])
    backend = dict(model=str(args.model.resolve()), max_new_tokens=512,
                                                             do_sample=False)
    calls = []
    selected = None
    for t in range(n):
        ids, masks = candidates(src, t)
        memory.observe(t, ids, masks)
        reasons = schedule.step(t, ids, masks, selected)
        if not reasons:
            continue
        shown = list(range(max(0, t - 7), t + 1))
        visible = {i: sorted(memory.positions[i]) for i in shown}
        pool = sorted(set().union(*visible.values()))
        comparison = memory.comparison(pool, max(0, t-8), t, (masks.shape[2], masks.shape[1]))
        case = dict(frame=t, shown=shown, visible={str(i): v for i,v in visible.items()}, ids=pool, comparison=comparison)
        prompt = selection_prompt(memory, case)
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
        calls.append(dict(frame=t, reasons=reasons, selected=selected, seconds=row["seconds"]))
        print(args.stage, sample["video"], t, selected, "cached" if cached else "saved", flush=True)

    return dict(evidence=shared, frames=n, calls=calls)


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
