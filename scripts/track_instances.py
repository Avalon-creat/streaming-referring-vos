"""Track every instance of a noun phrase through a video, frame by frame.

Example:
    python scripts/track_instances.py \
        --video third_party/sam3/assets/videos/bedroom.mp4 \
        --phrase "child" \
        --output outputs/bedroom_child
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rvos.sam3_model import build_sam3_instance_model
from rvos.streaming import InstanceTracker
from rvos.video_io import VideoWriter, frame_rate, iter_frames
from rvos.visualization import draw_instances


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="video file or directory of frames")
    parser.add_argument("--phrase", required=True, help="short noun phrase, e.g. 'dog'")
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument("--checkpoint", default="checkpoints/sam3.pt")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_sam3_instance_model(args.checkpoint)
    tracker = InstanceTracker(model, args.phrase)

    records = []
    seconds = []
    with VideoWriter(output_dir / "overlay.mp4", fps=frame_rate(args.video)) as writer:
        for frame in iter_frames(args.video, args.max_frames):
            torch.cuda.synchronize()
            start = time.perf_counter()
            instances = tracker.step(frame)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)

            writer.write(draw_instances(np.asarray(frame), instances))
            records.append(
                {
                    "frame_index": instances.frame_index,
                    "track_ids": instances.track_ids.tolist(),
                    "birth_scores": [round(float(s), 4) for s in instances.birth_scores],
                    "presence_scores": [round(float(s), 4) for s in instances.presence_scores],
                    "mask_areas": instances.masks.reshape(len(instances.masks), -1)
                    .sum(axis=1)
                    .tolist(),
                }
            )

    summary = {
        "video": str(args.video),
        "phrase": args.phrase,
        "num_frames": len(records),
        "track_ids_seen": sorted({i for r in records for i in r["track_ids"]}),
        # The first frame includes one-off setup, so it is reported separately.
        "first_frame_seconds": round(seconds[0], 3),
        "mean_seconds_per_frame": round(float(np.mean(seconds[1:])), 4)
        if len(seconds) > 1
        else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (output_dir / "tracks.json").write_text(json.dumps({"summary": summary, "frames": records}))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
