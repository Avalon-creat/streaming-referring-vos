"""Replay the puppy decision at frame 16 with four independent histories."""

import argparse
import json
from pathlib import Path

from PIL import Image

from compare_qwen import read_selection
from mevis_paired import digest
from rvos.memory import TrackMemory


VIDEO = "521a90b654ca"
QUERY = "puppy that overwhelms another puppy"
FACT = "Puppy 0 is pinning down puppy 1."
CONDITIONS = (
    ("empty", None, ""),
    ("fact_under_0", 0, FACT),
    ("fact_under_1", 1, FACT),
    ("wrong_conclusion_under_1", 1, FACT + " Therefore, puppy 1 matches the referring expression."),
)


def prompts(manifest, case):
    for name, owner, observation in CONDITIONS:
        memory = TrackMemory(manifest["sentence"])
        if owner is not None:
            memory.events[owner] = [{"observation": observation, "frames": [0]}]
        original = memory.prompt(case["shown"], case["ids"], case["visible"]["16"], case["comparison"])
        # Use exactly the B/C joint-output instruction from mevis_paired.evaluate.
        selection, marker, event_task = original.partition("TASK 2 —")
        if not marker:
            raise ValueError("Unexpected paired prompt format")
        question = (selection + "\nThis expression has one target. Choose at most one currently visible ID.\n"
                    + marker + event_task)
        yield name, memory.events, question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/mevis12_cache") / VIDEO)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/Qwen3.5-9B"))
    parser.add_argument("--output", type=Path, default=Path("outputs/puppy_counterfactual_9b.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    data = (args.cache / "manifest.json").read_bytes()
    manifest = json.loads(data)
    if (manifest["video"], manifest["expression"], manifest["sentence"]) != (VIDEO, "2", QUERY):
        raise ValueError("Expected the paired puppy cache, expression 2")
    cases = {c["frame"]: c for c in manifest["cases"]}
    case = cases[16]
    if (case["shown"] != list(range(9, 17)) or case["best_ids"] != [0]
            or not all({0, 1} <= set(v) for v in (cases[0]["visible"]["0"], case["visible"]["16"]))):
        raise ValueError("Frame window, historical visibility, or target IDs differ from the puppy experiment")
    images = []
    hashes = {}
    for index in case["shown"]:
        path = args.cache / f"{index}.png"
        hashes[index] = digest(path.read_bytes())
        if hashes[index] != manifest["images"][index]:
            raise ValueError(f"Changed cached image: {path}")
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    import transformers
    from rvos.language import VisionLanguageModel

    vlm = VisionLanguageModel(args.model)
    rows = []
    for name, history, question in prompts(manifest, case):
        answer = vlm.ask(images, question, max_new_tokens=512)
        selected = read_selection(answer, case["visible"]["16"], window=True)
        if selected is not None and len(selected) > 1:
            selected = None
        rows.append(dict(condition=name, history=history, prompt=question, prompt_hash=digest(question.encode()),
                         answer=answer, selected=selected, correct=selected == case["best_ids"]))
        print(f"{name}: {selected if selected is not None else 'invalid response'}", flush=True)
    result = dict(video=VIDEO, expression=QUERY, frame=16, shown=case["shown"], best_ids=case["best_ids"],
                  candidates=case["visible"]["16"], manifest_hash=digest(data), image_hashes=hashes,
                  model=str(args.model.resolve()), transformers=transformers.__version__,
                  max_new_tokens=512, do_sample=False, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(args.output)


if __name__ == "__main__":
    main()
