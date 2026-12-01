"""Evaluate the referring baseline on a MeViS split.

Example:
    python scripts/evaluate_mevis.py \
        --split data/mevis/valid_u \
        --output outputs/mevis_valid_u_baseline \
        --sample 100
"""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rvos.evaluation import score_expression, summarise
from rvos.language import VisionLanguageModel
from rvos.mevis import Expression, MevisSplit
from rvos.referring import ReferringConfig, ReferringSegmenter
from rvos.sam3_model import build_sam3_instance_model
from rvos.visualization import LABEL_PLACEMENTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, help="directory of the MeViS split")
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max-videos", type=int, default=None, help="use only the first N videos")
    parser.add_argument(
        "--expressions-per-video",
        type=int,
        default=None,
        help="use only N expressions of each video, spread evenly over its list",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="use only N of the expressions left by the options above, drawn at random; "
        "unlike --expressions-per-video this keeps the split's mix of kinds of sentence",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the random draw")
    defaults = ReferringConfig()
    parser.add_argument(
        "--label-placement",
        choices=LABEL_PLACEMENTS,
        default=defaults.label_placement,
        help="where track numbers are drawn on the frames shown to the language model",
    )
    parser.add_argument(
        "--trust-first-answer",
        action="store_true",
        help="output nothing, rather than every candidate, if the first answer names no track",
    )
    parser.add_argument("--memory", action="store_true", help="use causal trajectory and event memory")
    parser.add_argument("--all-window-frames", action="store_true",
                        help="show all 8 recent frames in either mode (default: baseline sampling)")
    return parser.parse_args()


def choose_expressions(expressions: list[Expression], count: int | None) -> list[Expression]:
    if count is None or count >= len(expressions):
        return expressions
    indices = np.linspace(0, len(expressions) - 1, count).round().astype(int)
    return [expressions[i] for i in indices]


def expressions_to_run(split: MevisSplit, args: argparse.Namespace) -> list[Expression]:
    chosen = [
        expression
        for video_id in split.video_ids()[: args.max_videos]
        for expression in choose_expressions(
            split.expressions(video_id), args.expressions_per_video
        )
    ]
    if args.sample is not None and args.sample < len(chosen):
        # Sample positions, not expressions, so that the run keeps the split's order.
        positions = sorted(random.Random(args.seed).sample(range(len(chosen)), args.sample))
        chosen = [chosen[i] for i in positions]
    return chosen


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    split = MevisSplit(args.split)
    model = build_sam3_instance_model(args.sam3)
    vlm = VisionLanguageModel(args.vlm)
    config = ReferringConfig(
        memory=args.memory, context_frames=8 if args.all_window_frames else 4,
        context_stride=1 if args.all_window_frames else 4,
        label_placement=args.label_placement,
        all_candidates_if_first_answer_empty=not args.trust_first_answer,
    )

    scores = []
    for expression in expressions_to_run(split, args):
        score = score_expression(
            ReferringSegmenter(model, vlm, expression.text, config), split, expression
        )
        scores.append(score)
        torch.cuda.empty_cache()
        print(
            f"{expression.video_id}/{expression.expression_id:>3} "
            f"J&F {score.j_and_f:.3f} (upper bound {score.upper_bound_j_and_f:.3f}) "
            f"phrase={score.phrase!r} targets={score.num_targets} | {expression.text}",
            flush=True,
        )
        # Written after every expression, so a long run can be inspected or resumed by hand.
        (output_dir / "scores.json").write_text(
            json.dumps(
                {
                    "config": asdict(config),
                    "summary": summarise(scores),
                    "expressions": [s.to_dict() for s in scores],
                },
                indent=1,
            )
        )

    print(json.dumps(summarise(scores), indent=2))


if __name__ == "__main__":
    main()
