"""Verify installed frames and masks against the public original MeViS release."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/mevis/valid_u"))
    p.add_argument("--dest", type=Path, default=Path("data/mevis/table4_valid_u"))
    args = p.parse_args()
    source, dest = args.source.resolve(), args.dest.resolve()
    if source == dest:
        p.error("Choose a separate destination for the original split.")
    ref = Path(__file__).resolve().parents[1] / "experiments/table4"
    meta = ref / "meta_expressions.json"
    if digest(meta) != "f8049fd16ba107132a026667be183d90b080f804d26b2934ee83eccdd655ec68":
        raise ValueError("Reference metadata mismatch")
    mask = source / "mask_dict.json"
    if digest(mask) != "6e711a3f713cd95a825f536323e434b4d80f85a8e4e66d0cd662408e8779db50":
        raise ValueError("mask_dict.json differs from the original release")
    reference = json.loads(meta.read_text())["videos"]
    v2 = json.loads((source / "meta_expressions_v2.json").read_text())["videos"]
    if reference.keys() != v2.keys():
        raise ValueError("Unexpected video list")
    frames = source / "JPEGImages"
    hashes = json.loads((ref / "frames_sha256.json").read_text())
    for vid, video in reference.items():
        expected = [name + ".jpg" for name in video["frames"]]
        actual = sorted(p.name for p in (frames / vid).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp"))
        if expected != actual or video["frames"] != v2[vid]["frames"]:
            raise ValueError(f"Frame list differs for {vid}")
        for name in expected:
            key = vid + "/" + name
            if digest(frames / key) != hashes[key]:
                raise ValueError(f"Frame content differs for {key}")
    dest.mkdir(parents=True, exist_ok=True)
    for name, target in (("JPEGImages", frames), ("mask_dict.json", mask), ("meta_expressions.json", meta)):
        link = dest / name
        if link.exists() and link.resolve() == target:
            continue
        link.symlink_to(target)
    print("Verified original inputs:",len(reference),"videos,",
          sum(len(v["expressions"]) for v in reference.values()),"expressions,",len(hashes),"frame hashes")
    common = [(expr, v2[vid]["expressions"].get(eid)) for vid, video in reference.items()
              for eid, expr in video["expressions"].items()]
    print("Local v2 expressions:", sum(len(v["expressions"]) for v in v2.values()),
          "| matching complete records among original IDs:", sum(a == b for a, b in common))
    print("Evaluation view:", dest)


if __name__ == "__main__":
    main()
