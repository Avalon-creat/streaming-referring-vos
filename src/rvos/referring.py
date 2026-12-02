"""A baseline for streaming referring video object segmentation.

The baseline keeps every instance of the referred kind of object as a track,
and asks a vision-language model which tracks the sentence refers to:

1. On the first frame the language model turns the sentence into a noun phrase.
2. SAM 3 detects and tracks every instance of that phrase, frame by frame.
3. Every few frames the language model is shown recent frames with the tracks
   marked on them, and names the tracks the sentence refers to.
4. The output of a frame is the union of the masks of the tracks named last.
   Until a question shown more than one frame has been answered, an empty
   answer is not trusted, and every candidate is output.

Optional track memory adds past visual observations and measured motion to each judgement.
"""

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image

from rvos.language import VisionLanguageModel, propose_phrase, select_tracks
from rvos.memory import TrackMemory
from rvos.sam3_model import Sam3InstanceModel
from rvos.streaming import FrameInstances, InstanceTracker
from rvos.visualization import draw_marks

# Phrase given to the detector if the language model returns nothing usable.
FALLBACK_PHRASE = "object"


@dataclass(frozen=True)
class ReferringConfig:
    # Number of frames between two questions to the language model.
    judge_interval: int = 8
    # Number of frames shown to the language model per question.
    context_frames: int | None = None
    # Spacing, in video frames, between the frames shown.
    context_stride: int | None = None
    # Longer side, in pixels, of the frames shown to the language model.
    context_max_side: int = 640
    # Where each track's number is drawn on those frames: "center" or "beside".
    label_placement: str = "center"
    # The first question shows a single frame, which is often too little to tell
    # which object a sentence about motion refers to. If the language model names
    # no track then, output every candidate until the next question, not nothing.
    all_candidates_if_first_answer_empty: bool = True
    memory: bool = False

    def __post_init__(self):
        # Explicit values from saved evaluations reproduce their original sampling.
        if self.context_frames is None:
            object.__setattr__(self, "context_frames", 8 if self.memory else 4)
        if self.context_stride is None:
            object.__setattr__(self, "context_stride", 1 if self.memory else 4)


@dataclass(frozen=True)
class Judgement:
    """One question to the language model, and its answer."""

    # The marked frames the model was shown, in time order, and their indices.
    frames: list[Image.Image]
    frame_indices: list[int]
    # The track ids it could choose from.
    candidate_ids: list[int]
    # Its answer as text, and the track ids read from it.
    answer: str
    selected_ids: tuple[int, ...]


@dataclass(frozen=True)
class ReferringResult:
    """The output for one frame."""

    frame_index: int
    # (H, W) boolean mask of the referred objects.
    mask: np.ndarray
    # Ids of the tracks whose masks make up the output of this frame.
    selected_ids: tuple[int, ...]
    # Every tracked instance on this frame.
    instances: FrameInstances
    # The question put to the language model on this frame, if there was one.
    judgement: Judgement | None

    @property
    def judged(self) -> bool:
        """Whether the language model was asked on this frame."""
        return self.judgement is not None


class ReferringSegmenter:
    """Segments the objects a sentence refers to, one frame at a time."""

    def __init__(
        self,
        model: Sam3InstanceModel,
        vlm: VisionLanguageModel,
        sentence: str,
        config: ReferringConfig | None = None,
    ):
        self.model = model
        self.vlm = vlm
        self.sentence = sentence
        self.config = config or ReferringConfig()
        # The noun phrase given to the detector, known after the first frame.
        self.phrase: str | None = None

        self.memory = TrackMemory(sentence) if self.config.memory else None
        self._tracker: InstanceTracker | None = None
        # The tracks named last; None while every candidate is to be output.
        self._selected: tuple[int, ...] | None = ()
        span = self.config.context_stride * (self.config.context_frames - 1) + 1
        # (frame index, marked frame, track ids on it) for the most recent frames.
        self._recent: deque[tuple[int, Image.Image, list[int]]] = deque(maxlen=span)

    def step(self, frame: Image.Image) -> ReferringResult:
        """Process the next frame of the stream."""
        if self._tracker is None:
            small = _shrink(frame, self.config.context_max_side)
            self.phrase = propose_phrase(self.vlm, small, self.sentence) or FALLBACK_PHRASE
            self._tracker = InstanceTracker(self.model, self.phrase)

        instances = self._tracker.step(frame)
        if self.memory is not None:
            self.memory.observe(instances.frame_index, instances.track_ids, instances.masks)
        marked = _marked_frame(
            frame, instances, self.config.context_max_side, self.config.label_placement
        )
        self._recent.append((instances.frame_index, marked, instances.track_ids.tolist()))

        judgement = None
        if instances.frame_index % self.config.judge_interval == 0:
            judgement = self._ask_language_model(frame.size)
            undecided = (
                self.config.all_candidates_if_first_answer_empty
                and len(judgement.frames) == 1
                and not judgement.selected_ids
            )
            self._selected = None if undecided else judgement.selected_ids

        if self._selected is None:
            selected = tuple(instances.track_ids.tolist())
        else:
            selected = self._selected
        return ReferringResult(
            frame_index=instances.frame_index,
            mask=_union_mask(frame, instances, selected),
            selected_ids=selected,
            instances=instances,
            judgement=judgement,
        )

    def _ask_language_model(self, size) -> Judgement:
        """Ask which of the recently seen tracks the sentence refers to."""
        # Walk back from the newest frame in steps of the stride, then restore time order.
        shown = list(self._recent)[::-1][:: self.config.context_stride][::-1]
        frames = [frame for _, frame, _ in shown]
        candidate_ids = sorted({i for _, _, ids in shown for i in ids})
        if candidate_ids and self.memory is not None:
            end = shown[-1][0]
            indices = [index for index, _, _ in shown]
            visible = {t: self.memory.positions[t].keys() for t in indices}
            comparison = self.memory.comparison(
                candidate_ids, max(0, end - self.config.judge_interval), end, size
            )
            prompt = self.memory.prompt(indices, candidate_ids, sorted(visible[end]), comparison)
            answer = self.vlm.ask(frames, prompt, max_new_tokens=512)
            parsed = self.memory.accept(answer, visible)
            raw_answer = answer
            if parsed is None:
                selected, fallback = select_tracks(self.vlm, frames, self.sentence, candidate_ids)
                answer += "\nFallback: " + fallback
                updates = []
            else:
                selected, updates = parsed
            self.memory.decisions.append({
                "frame": end, "shown": indices, "comparison": comparison,
                "answer": raw_answer, "fallback": parsed is None,
                "updates": updates, "selected_ids": selected,
            })
        elif candidate_ids:
            selected, answer = select_tracks(self.vlm, frames, self.sentence, candidate_ids)
        else:
            # Nothing is being tracked, so there is nothing to ask about.
            selected, answer = [], ""
        return Judgement(
            frames=frames,
            frame_indices=[index for index, _, _ in shown],
            candidate_ids=candidate_ids,
            answer=answer,
            selected_ids=tuple(selected),
        )


def _union_mask(
    frame: Image.Image, instances: FrameInstances, selected_ids: tuple[int, ...]
) -> np.ndarray:
    """Union of the masks of the selected tracks that are visible on this frame."""
    mask = np.zeros((frame.height, frame.width), dtype=bool)
    for track_id, track_mask in zip(instances.track_ids, instances.masks):
        if int(track_id) in selected_ids:
            mask |= track_mask
    return mask


def _shrink(frame: Image.Image, max_side: int) -> Image.Image:
    """Scale a frame down so that its longer side is at most `max_side`."""
    scale = max_side / max(frame.size)
    if scale >= 1:
        return frame
    return frame.resize((round(frame.width * scale), round(frame.height * scale)))


def _marked_frame(
    frame: Image.Image, instances: FrameInstances, max_side: int, label_placement: str
) -> Image.Image:
    """A small copy of the frame with every track outlined and numbered.

    The marks are drawn after shrinking, so that the numbers stay readable.
    """
    small = _shrink(frame, max_side)
    small_masks = np.zeros((len(instances.masks), small.height, small.width), dtype=bool)
    for k, mask in enumerate(instances.masks):
        small_masks[k] = cv2.resize(
            mask.astype(np.uint8), small.size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    marked = draw_marks(np.asarray(small), replace(instances, masks=small_masks), label_placement)
    return Image.fromarray(marked)
