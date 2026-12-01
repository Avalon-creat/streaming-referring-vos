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

    def prompt(self, shown, ids, comparison):
        history = {i: self.events[i] for i in ids if i in self.events}
        return (
            f"Referring sentence: {self.sentence}\n"
            f"Marked images in time order, frame indices: {shown}. Candidate IDs: {ids}.\n"
            f"Previous observations by ID: {json.dumps(history, ensure_ascii=False)}\n"
            f"Current trajectory measurements: {json.dumps(comparison)}\n"
            "Speeds are image-plane motion, subject to camera motion and perspective. "
            "Use prior events and the current images to select zero, one or several IDs. "
            "Record only NEW visually supported query-relevant actions or relations, including "
            "partial evidence for currently unselected IDs. Cite only supplied frame indices "
            "where the ID is visible. Do not record guesses or selections as evidence. "
            'Return only JSON: {"selected_ids":[1],"events":[{"id":1,"observation":"stood up",'
            '"frames":[4,8]}]}. Use empty lists when appropriate.'
        )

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
