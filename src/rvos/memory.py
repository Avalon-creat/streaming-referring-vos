"""Causal, per-expression evidence for a frozen referring model."""

import json
import math
import re

import numpy as np


MOTION = re.compile(r"fast|slow|speed|quick|run|ran\b|rac(e|ing)|overtak|chase|最快|最慢|速度|追赶|跑", re.I)
POSITION = re.compile(r"left|right|upper|lower|top|bottom|corner|middle|center|左|右|上方|下方|中间", re.I)


class TrackMemory:
    def __init__(self, sentence):
        self.sentence = sentence
        # Each frame maps visible IDs to pixel centroids. Missing means invisible.
        self.positions = []
        self.events = {}
        self.decisions = []

    def observe(self, index, ids, masks):
        if index != len(self.positions):
            raise ValueError("Expected consecutive video frames starting at zero")
        positions = {}
        for track, mask in zip(ids, masks):
            y, x = np.nonzero(mask)
            if x.size:
                positions[int(track)] = [round(float(x.mean()), 2), round(float(y.mean()), 2)]
        self.positions.append(positions)

    def comparison(self, ids, start, end, size):
        window = self.positions[start:end + 1]
        result = {"window": [start, end], "tracks": {}}
        steps = {}
        for track in ids:
            row = {"visible_frames": sum(track in frame for frame in window)}
            if POSITION.search(self.sentence) and track in window[-1]:
                x, y = window[-1][track]
                row["current_xy_fraction_from_top_left"] = [round(x / size[0], 3), round(y / size[1], 3)]
            if MOTION.search(self.sentence):
                steps[track] = {
                    t: math.dist(before[track], after[track])
                    for t, (before, after) in enumerate(zip(window, window[1:]))
                    if track in before and track in after
                }
                distances = steps[track].values()
                row["visible_steps"] = len(distances)
                if distances:
                    row["mean_px_per_frame"] = round(sum(distances) / len(distances), 2)
            result["tracks"][track] = row

        # Compare everyone on identical transitions; never bridge an occlusion.
        if len(steps) >= 2:
            common = set.intersection(*(set(d) for d in steps.values()))
            result["shared_steps"] = len(common)
            if common:
                means = {i: round(sum(d[t] for t in common) / len(common), 2) for i, d in steps.items()}
                result["shared_mean_px_per_frame"] = means
                result["fastest_first_tie_groups"] = [
                    sorted(i for i, v in means.items() if v == speed)
                    for speed in sorted(set(means.values()), reverse=True)
                ]
        return result

    def prompt(self, shown, ids, current_visible_ids, comparison):
        history = {i: self.events[i] for i in ids if i in self.events}
        return f"""You are selecting the targets for streaming referring video object segmentation.
Your selection determines which object masks will be output for the latest frame.

INPUT
Referring expression: {self.sentence}
Frame indices of the supplied images, in chronological order: {shown}
Candidate track IDs appearing in the supplied images: {ids}
Track IDs visible in the latest frame: {current_visible_ids}
Earlier observations, grouped by track ID: {json.dumps(history, ensure_ascii=False)}
Trajectory measurements for this window: {json.dumps(comparison)}

Each image shows numbered object tracks. A number identifies a track across
frames. The last image is the latest frame. Use only the supplied images,
earlier observations and measurements.

TASK 1 — Select the targets for the latest frame.

Read the full expression. Identify the object being referred to and the
conditions that distinguish it from the other candidates. Other objects
mentioned in the expression may provide context for identifying the target.

Use the sequence of images to judge actions. An ongoing action can be supported
by several consecutive frames even when the latest still image alone is
ambiguous. For a condition about an earlier event, use observations linked to
that track ID. For a condition about the current state or location, use the
latest available visual evidence. For a comparison, compare the relevant
candidates over comparable frames. Image-plane speed can be affected by camera
motion and perspective.

Return the complete set of currently visible IDs supported by the expression.
Make this decision on every call. A target can continue to match even when
nothing new has happened. If the recent images still support the same target,
include it again. Revise an earlier interpretation when the evidence supports a
different target. An earlier observation can establish a past event without
establishing that a current condition still holds.

Use an empty selected_ids array when no currently visible candidate is
sufficiently supported. Do not use it to mean "the target has not changed"
or "there is no new event."

TASK 2 — Update the evidence memory.

Record a new observation only when it is visible in the supplied images,
relevant to the expression, and adds information that could help distinguish
candidates later. This may include partial evidence about a candidate that is
not selected yet. Attribute each observation to the correct track ID and cite
only supplied frame indices in which that ID is visible and the observation
is supported.

Compare each proposed observation with the earlier observations. If the same
state or action simply continues and is already recorded, leave it out.
Record a change of state, a distinct recurrence, or new distinguishing
evidence when it matters to the expression. If nothing qualifies, return an
empty events array. This does not change the selection made in Task 1.

OUTPUT

Return exactly one JSON object with these two keys:
- selected_ids: an array of integer track IDs visible in the latest frame.
- events: an array of objects. Each object has an integer id, a short factual
  observation string, and a frames array of supporting integer frame indices.

Before returning, check that the two fields are consistent. If your own
observation says that a currently visible candidate satisfies the full
expression at the latest frame, include that ID in selected_ids. Evidence
that satisfies only part of the expression does not by itself require selection.

Output JSON only."""

    def accept(self, answer, visible):
        """Validate selection atomically; discard individually unsupported event records."""
        raw = answer.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw, flags=re.I)
        try:
            obj = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        ids = set().union(*visible.values())
        selected = obj.get("selected_ids")
        if not isinstance(selected, list) or any(type(i) is not int or i not in ids for i in selected):
            return None
        updates = []
        events = obj.get("events", [])
        for event in events if isinstance(events, list) else []:
            if not isinstance(event, dict):
                continue
            track, note, frames = (event.get(k) for k in ("id", "observation", "frames"))
            if type(track) is not int or not isinstance(note, str) or not note.strip():
                continue
            if not isinstance(frames, list) or not frames or any(
                type(t) is not int or track not in visible.get(t, ()) for t in frames
            ):
                continue
            record = {"observation": note.strip(), "frames": sorted(set(frames))}
            history = self.events.setdefault(track, [])
            if record not in history:
                history.append(record)
                updates.append({"id": track, **record})
        return list(dict.fromkeys(selected)), updates
