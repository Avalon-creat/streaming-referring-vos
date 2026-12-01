"""Segment the objects a sentence refers to in a video, frame by frame.

Example:
    python scripts/segment_referring.py \
        --video data/mevis/valid_u/JPEGImages/d56a6ec78cfa \
        --sentence "The elephant facing us and then turning around to walk away." \
        --output outputs/elephant_turning
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rvos.language import VisionLanguageModel
from rvos.referring import ReferringConfig, ReferringSegmenter
from rvos.sam3_model import build_sam3_instance_model
from rvos.video_io import VideoWriter, frame_rate, iter_frames
from rvos.visualization import draw_selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="video file or directory of frames")
    parser.add_argument("--sentence", required=True, help="referring sentence")
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--memory", action="store_true", help="use causal trajectory and event memory")
    parser.add_argument("--all-window-frames", action="store_true",
                        help="show all 8 recent frames in either mode (default: baseline sampling)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ReferringConfig(
        memory=args.memory, context_frames=8 if args.all_window_frames else 4,
        context_stride=1 if args.all_window_frames else 4,
    )
    segmenter = ReferringSegmenter(
        build_sam3_instance_model(args.sam3), VisionLanguageModel(args.vlm), args.sentence, config
    )

    frames = []
    with VideoWriter(output_dir / "overlay.mp4", fps=frame_rate(args.video)) as writer:
        for frame in iter_frames(args.video, args.max_frames):
            result = segmenter.step(frame)
            writer.write(
                draw_selection(np.asarray(frame), result.instances, list(result.selected_ids))
            )
            frames.append(
                {
                    "frame_index": result.frame_index,
                    "track_ids": result.instances.track_ids.tolist(),
                    "selected_ids": list(result.selected_ids),
                    "judged": result.judged,
                }
            )

    summary = {"video": str(args.video), "sentence": args.sentence, "phrase": segmenter.phrase}
    (output_dir / "result.json").write_text(json.dumps({"summary": summary, "frames": frames}))
    if segmenter.memory is not None:
        memory = segmenter.memory
        (output_dir / "memory.json").write_text(json.dumps({
            "positions_by_frame": memory.positions, "events": memory.events,
            "decisions": memory.decisions,
        }, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print("selection after each question:")
    for record in frames:
        if record["judged"]:
            print(f"  frame {record['frame_index']:4d}: {record['selected_ids']}")


if __name__ == "__main__":
    main()
