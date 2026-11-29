# Streaming Referring Video Object Segmentation

[中文](README.md) | English

Given a natural-language sentence and a video that arrives frame by frame,
segment the objects the sentence refers to on every frame, without access to
future frames.

**Status:** work in progress. The repository holds a training-free baseline and
the tools to evaluate and inspect it. Accumulating evidence over time, filtering
what the tracker remembers and correcting mistakes are not implemented yet.

## How the baseline works

Every instance of the referred kind of object is kept as an explicit, numbered
track, and a vision-language model is asked which tracks the sentence means.
Both models are used frozen; nothing is trained.

1. **First frame.** Qwen2.5-VL reads the sentence and the frame, and gives a
   short noun phrase naming the kind of object ("elephant", "red car").
2. **Every frame.** SAM 3 detects every instance of the phrase and tracks the
   instances it already knows. Detections and tracks are matched by
   `rvos.association`, which replaces SAM 3's own matching step, so that an
   instance keeps one track id.
3. **Every 8 frames.** Qwen2.5-VL is shown the current frame and three earlier
   ones, 4 frames apart, with each track outlined and numbered, and names the
   tracks the sentence refers to.
4. **Output.** The mask of a frame is the union of the masks of the tracks named
   last. Each answer replaces the one before it.

The pipeline is strictly causal: `rvos.streaming` drives SAM 3 one frame at a
time and exposes only the newest frame to it.

## Results

MeViS `valid_u`, a random sample of 150 of its 907 expressions (seed 0):

| Expressions | Count | J | F | J&F | Upper bound J&F |
|---|---|---|---|---|---|
| All | 150 | 0.544 | 0.603 | 0.573 | 0.833 |
| One referred object | 111 | 0.531 | 0.594 | 0.562 | 0.838 |
| Several referred objects | 31 | 0.597 | 0.655 | 0.626 | 0.773 |
| No referred object | 8 | 0.525 | 0.525 | 0.525 | 1.000 |

The upper bound is the score the baseline would have got had it chosen, among
the tracks it followed, the ones that best match the annotation. The gap to it
is lost in choosing tracks, not in segmenting or tracking them.

Things to keep in mind when reading these numbers:

- They follow the MeViS protocol: every frame counts from the first one, against
  annotations written by someone who had watched the whole video. A streaming
  method cannot know on early frames what only later frames show.
- The language model's answers are sensitive to how the tracks are drawn.
  Changing the outline width by one pixel changed its answers on most of a
  24-expression subset and moved J&F by about 0.03.
- Speed is about 0.3 s per frame on one NVIDIA L40, with both models on the same
  card (about 24 GB).

To reproduce:

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u \
    --output outputs/valid_u_sample150/baseline \
    --sample 150
```

## Setup

See [docs/setup_en.md](docs/setup_en.md).

## Usage

Segment what a sentence refers to in a video (a video file or a directory of
frames):

```bash
python scripts/segment_referring.py \
    --video data/mevis/valid_u/JPEGImages/d56a6ec78cfa \
    --sentence "The elephant facing us and then turning around to walk away." \
    --output outputs/elephant_turning
```

Evaluate on MeViS and write `scores.json`, with the scores, the upper bound and
the language model's answers for every expression:

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u --output outputs/valid_u_sample150/baseline --sample 150
```

Render an evaluation run as annotated videos and a web page that shows, for each
expression, what the language model was shown at each question and what it
answered:

```bash
python scripts/render_gallery.py \
    --split data/mevis/valid_u \
    --scores outputs/valid_u_sample150/baseline/scores.json \
    --output outputs/valid_u_sample150/baseline/gallery
```

Track every instance of a noun phrase, without a sentence:

```bash
python scripts/track_instances.py \
    --video third_party/sam3/assets/videos/bedroom.mp4 \
    --phrase "child" \
    --output outputs/bedroom_child
```

## Repository layout

```
scripts/       command-line entry points and setup scripts
src/rvos/
    association.py    matching detections to tracks
    sam3_model.py     SAM 3 with that matching step swapped in
    streaming.py      frame-by-frame driver for SAM 3
    language.py       prompts for the vision-language model, and reading its answers
    referring.py      the baseline pipeline
    metrics.py        J and F
    mevis.py          reading a MeViS split
    evaluation.py     scores and upper bound of an expression, and summaries
    rendering.py      annotated videos
    video_io.py       reading and writing video
    visualization.py  drawing tracks on frames
tests/         unit tests
docs/          documentation
```

## Tests

```bash
pytest
```

## Acknowledgements

This work builds on [SAM 3](https://github.com/facebookresearch/sam3) (SAM
License) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and is evaluated
on [MeViS](https://github.com/henghuiding/MeViS) (CC BY-NC-SA 4.0). None of their
code, weights or data is included in this repository.
