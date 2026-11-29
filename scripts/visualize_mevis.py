"""Render the referring baseline on MeViS expressions as annotated videos.

Example:
    python scripts/visualize_mevis.py \
        --split data/mevis/valid_u --video d56a6ec78cfa --expression 6 2 \
        --output outputs/visualizations
"""

import argparse
from pathlib import Path

import numpy as np

from rvos.language import VisionLanguageModel
from rvos.mevis import MevisSplit
from rvos.referring import ReferringSegmenter
from rvos.rendering import render_expression
from rvos.sam3_model import build_sam3_instance_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, help="directory of the MeViS split")
    parser.add_argument("--video", required=True, help="video id")
    parser.add_argument(
        "--expression", required=True, nargs="+", help="one or more expression ids of the video"
    )
    parser.add_argument("--output", required=True, help="directory for the videos")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = MevisSplit(args.split)
    model = build_sam3_instance_model(args.sam3)
    vlm = VisionLanguageModel(args.vlm)
    expressions = {e.expression_id: e for e in split.expressions(args.video)}

    for expression_id in args.expression:
        expression = expressions[expression_id]
        path = Path(args.output) / f"{args.video}_{expression_id}.mp4"
        run = render_expression(
            ReferringSegmenter(model, vlm, expression.text), split, expression, path, fps=args.fps
        )
        print(f"{path}: mean J {np.mean(run['frame_j']):.3f} | {expression.text}")


if __name__ == "__main__":
    main()
