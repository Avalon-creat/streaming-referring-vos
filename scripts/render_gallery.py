"""Render every expression of an evaluation run and build a web page to browse them.

The page shows, for each expression, the annotated video, the scores from the
evaluation, the tracks that match the ground truth, and every question put to
the language model with the frames it was shown and its answer. Expressions
are sorted so that those furthest below their upper bound come first.

With --page-only the videos are left as they are and only the page is rebuilt.

Example:
    python scripts/render_gallery.py \
        --split data/mevis/valid_u \
        --scores outputs/mevis_valid_u_baseline_subset/scores.json \
        --output outputs/mevis_valid_u_baseline_subset/gallery
"""

import argparse
import html
import json
from pathlib import Path

from rvos.language import VisionLanguageModel
from rvos.mevis import MevisSplit
from rvos.referring import ReferringConfig, ReferringSegmenter
from rvos.rendering import render_expression
from rvos.sam3_model import build_sam3_instance_model

# An expression whose upper bound is below this was not tracked well enough:
# no choice of tracks would have scored well.
LOW_UPPER_BOUND = 0.5
# An expression this far below its upper bound was tracked, but chosen wrongly.
LARGE_GAP = 0.2

PAGE_STYLE = """
:root { color-scheme: light dark; --bg: #f6f6f4; --card: #ffffff; --text: #1c1c1c;
        --muted: #666; --line: #ddd; --bad: #c0392b; --warn: #b9770e; --good: #1e8449; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161616; --card: #202020; --text: #eaeaea; --muted: #9a9a9a; --line: #383838;
          --bad: #ec7063; --warn: #f0b27a; --good: #58d68d; } }
body { margin: 0; padding: 24px 16px 64px; background: var(--bg); color: var(--text);
       font: 15px/1.5 -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1000px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 6px; }
.note { color: var(--muted); margin: 0 0 20px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
        padding: 16px; margin: 0 0 20px; }
.sentence { font-size: 17px; font-weight: 600; margin: 0 0 6px; }
.number { display: inline-block; min-width: 34px; font-size: 20px; color: var(--muted); }
.meta { color: var(--muted); margin: 0 0 10px; font-size: 14px; }
.tag { display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 12px;
       font-weight: 600; color: #fff; margin-right: 8px; vertical-align: 2px; }
.tag.candidates { background: var(--bad); } .tag.selection { background: var(--warn); }
.tag.ok { background: var(--good); }
video, img { width: 100%; border-radius: 4px; display: block; }
table { border-collapse: collapse; font-size: 14px; margin: 10px 0 0; }
td, th { padding: 2px 12px 2px 0; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
.right { color: var(--good); font-weight: 600; } .wrong { color: var(--bad); font-weight: 600; }
details { margin-top: 10px; } summary { cursor: pointer; color: var(--muted); }
.question { margin: 12px 0; } .question p { margin: 0 0 4px; font-size: 14px; }
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, help="directory of the MeViS split")
    parser.add_argument("--scores", required=True, help="scores.json of an evaluation run")
    parser.add_argument("--output", required=True, help="directory for the page and its files")
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    parser.add_argument(
        "--page-only",
        action="store_true",
        help="rebuild the page from the videos and runs.json already in the output directory",
    )
    return parser.parse_args()


def category(score: float, upper_bound: float) -> tuple[str, str]:
    """A short label and its explanation for how an expression went."""
    if upper_bound < LOW_UPPER_BOUND:
        return "candidates", "the referred objects were not found or not tracked well"
    if upper_bound - score > LARGE_GAP:
        return "selection", "the referred objects were tracked, but not the ones chosen"
    return "ok", "close to the best possible choice of tracks"


def card(number: int, entry: dict, run: dict, name: str) -> str:
    """The HTML for one expression, numbered by its position on the page."""
    score = (entry["j"] + entry["f"]) / 2
    upper_bound = (entry["upper_bound_j"] + entry["upper_bound_f"]) / 2
    label, explanation = category(score, upper_bound)

    # The tracks that best overlap the annotated objects: the right answer to every question.
    truth = sorted(entry["upper_bound_track_ids"])
    if entry["num_targets"] == 0:
        truth_text = "none: the sentence refers to nothing in this video"
    elif label == "candidates":
        truth_text = f"{truth} are the closest, but they match it poorly"
    else:
        truth_text = str(truth)

    rows, questions = [], []
    for question in run["questions"]:
        css = "right" if sorted(question["selected_ids"]) == truth else "wrong"
        css = f' class="{css}"'
        rows.append(
            f"<tr><td>{question['frame_index']}</td>"
            f"<td>{question['frames_shown']}</td>"
            f"<td{css}>{html.escape(question['answer']) or '(nothing to ask about)'}</td></tr>"
        )
        if "image" in question:
            questions.append(
                f'<div class="question"><p>Question at frame {question["frame_index"]}: '
                f"candidates {question['candidate_ids']}, "
                f"answer {html.escape(question['answer'])}</p>"
                f'<img loading="lazy" src="questions/{name}/{question["image"]}"></div>'
            )

    return f"""
<section class="card" id="n{number}">
  <p class="sentence"><span class="number">#{number}</span>
    <span class="tag {label}" title="{explanation}">{label}</span>
    {html.escape(entry["text"])}</p>
  <p class="meta">video {entry["video_id"]}, expression {entry["expression_id"]} ·
    {entry["num_targets"]} referred object(s) · phrase given to the detector:
    <b>{html.escape(run["phrase"] or "")}</b> ·
    J&amp;F <b>{score:.2f}</b> (upper bound {upper_bound:.2f})<br>
    tracks that match the ground truth: <b>{truth_text}</b></p>
  <video controls loop muted preload="metadata" src="videos/{name}.mp4"></video>
  <table>
    <tr><th>asked at frame</th><th>frames shown</th><th>answer</th></tr>
    {"".join(rows)}
  </table>
  <details><summary>What the language model was shown at each question</summary>
    {"".join(questions)}
  </details>
</section>"""


def page(cards: list[str], title: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{PAGE_STYLE}</style></head>
<body><main>
<h1>{html.escape(title)}</h1>
<p class="note">In each video the chosen tracks are filled with colour, every track is
outlined and numbered, and the ground truth is outlined in white. Expressions furthest
below their upper bound come first. An answer is green if it names exactly the tracks
that match the ground truth, and red otherwise.
<br><span class="tag candidates">candidates</span> upper bound below {LOW_UPPER_BOUND}
<span class="tag selection">selection</span> more than {LARGE_GAP} below the upper bound
<span class="tag ok">ok</span> close to the upper bound</p>
{"".join(cards)}
</main></body></html>"""


def render_all(entries: list[dict], args: argparse.Namespace, output_dir: Path, config: ReferringConfig) -> list[tuple]:
    """Render the video and the question images of every expression."""
    split = MevisSplit(args.split)
    model = build_sam3_instance_model(args.sam3)
    vlm = VisionLanguageModel(args.vlm)
    expressions = {
        (e.video_id, e.expression_id): e
        for video_id in {entry["video_id"] for entry in entries}
        for e in split.expressions(video_id)
    }

    rendered = []
    for entry in entries:
        name = f"{entry['video_id']}_{entry['expression_id']}"
        questions_dir = output_dir / "questions" / name
        questions_dir.mkdir(parents=True, exist_ok=True)
        expression = expressions[entry["video_id"], entry["expression_id"]]
        run = render_expression(
            ReferringSegmenter(model, vlm, expression.text, config),
            split,
            expression,
            output_dir / "videos" / f"{name}.mp4",
            questions_dir=questions_dir,
        )
        rendered.append((entry, {"name": name, **run}, name))
        print(f"rendered {name}", flush=True)
    return rendered


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    (output_dir / "videos").mkdir(parents=True, exist_ok=True)

    scores = json.loads(Path(args.scores).read_text())
    entries = scores["expressions"]
    if args.page_only:
        runs = {run["name"]: run for run in json.loads((output_dir / "runs.json").read_text())}
        rendered = [
            (entry, runs[name], name)
            for entry in entries
            for name in [f"{entry['video_id']}_{entry['expression_id']}"]
        ]
    else:
        rendered = render_all(entries, args, output_dir, ReferringConfig(**scores.get("config", {})))

    def gap(item) -> float:
        entry = item[0]
        return (entry["upper_bound_j"] + entry["upper_bound_f"] - entry["j"] - entry["f"]) / 2

    rendered.sort(key=gap, reverse=True)
    title = f"Referring baseline on MeViS: {len(rendered)} expressions"
    cards = [
        card(number, entry, run, name)
        for number, (entry, run, name) in enumerate(rendered, start=1)
    ]
    (output_dir / "index.html").write_text(page(cards, title))
    (output_dir / "runs.json").write_text(json.dumps([run for _, run, _ in rendered]))
    print(f"wrote {output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
