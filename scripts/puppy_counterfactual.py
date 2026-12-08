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


ROLE_KEYS = ["action_initiator", "action_recipient", "events", "selected_ids"]


def role_prompt(question):
    before, marker, output = question.partition("\nOUTPUT\n")
    start = output.find("Before returning,")
    if not marker or start < 0:
        raise ValueError("Unexpected baseline output instructions")
    return before + marker + """
Return exactly one JSON object. Write these keys in this exact order:
- action_initiator: the integer ID performing the action, or null if unclear.
- action_recipient: the integer ID receiving the action, or null if unclear.
- events: an array of objects with id, observation, and frames as instructed above.
- selected_ids: as the final field, the array of currently visible IDs matching the expression.

""" + output[start:].replace("the two fields", "events and selected_ids")


def role_diagnostics(answer, candidates, expected_role=None):
    text = answer.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip().removeprefix("json").strip()
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        obj = {}
    roles = [obj.get(k) for k in ROLE_KEYS[:2]]
    valid = all(k in obj for k in ROLE_KEYS[:2]) and all(
        v is None or (type(v) is int and v in candidates) for v in roles
    )
    keys = ROLE_KEYS.copy()
    extra = {}
    if expected_role is not None:
        keys.insert(2, "referred_role")
        role = obj.get("referred_role")
        mapped = {"initiator": roles[0], "recipient": roles[1]}.get(role) if isinstance(role, str) else None
        extra = dict(referred_role=role, expected_role=expected_role, referred_role_correct=role == expected_role,
                     id_from_reported_role=mapped if valid else None)
    return dict(action_initiator=roles[0], action_recipient=roles[1],
                roles_valid=valid, roles_correct=valid and roles == [0, 1],
                order_correct=list(obj) == keys, **extra)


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


PASSIVE_QUERY = "puppy that is overwhelmed by another puppy"


def voice_trials(manifest, case):
    # Reuse the neutral history from the earlier fact_under_0 condition.
    _, history, baseline = next(row for row in prompts(manifest, case) if row[0] == "fact_under_0")
    question = role_prompt(baseline).replace(
        "- events: an array", "- referred_role: initiator, recipient, or unclear, according to the expression.\n"
        "- events: an array", 1)
    field = "Referring expression: " + QUERY + "\n"
    if question.count(field) != 1:
        raise ValueError("Cannot isolate the expression in the paired prompt")
    for name, expression in (("active", QUERY), ("passive", PASSIVE_QUERY)):
        yield name, history, question.replace(field, "Referring expression: " + expression + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/mevis12_cache") / VIDEO)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/Qwen3.5-9B"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--voice-pair", action="store_true", help="Compare active and passive expressions")
    modes.add_argument("--roles-first", action="store_true", help="Elicit action roles before final selection")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        suffix = "_roles_first" if args.roles_first else ""
        if args.voice_pair:
            suffix = "_voice_pair"
        args.output = Path(f"outputs/puppy_counterfactual_9b{suffix}.json")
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
    trials = voice_trials(manifest, case) if args.voice_pair else prompts(manifest, case)
    for name, history, question in trials:
        if args.roles_first:
            question = role_prompt(question)
        answer = vlm.ask(images, question, max_new_tokens=512)
        selected = read_selection(answer, case["visible"]["16"], window=True)
        if selected is not None and len(selected) > 1:
            selected = None
        rows.append(dict(condition=name, history=history, prompt=question, prompt_hash=digest(question.encode()),
                         answer=answer, selected=selected, correct=selected == case["best_ids"]))
        if args.voice_pair:
            passive = name == "passive"
            expected = [1] if passive else [0]
            row = rows[-1]
            row.update(role_diagnostics(answer, case["ids"], "recipient" if passive else "initiator"))
            mapped = row["id_from_reported_role"]
            row.update(expression=PASSIVE_QUERY if passive else QUERY, expected_ids=expected,
                       correct=selected == expected, selection_matches_reported_role=(
                           selected == [mapped] if selected is not None and mapped is not None else None))
        elif args.roles_first:
            rows[-1].update(role_diagnostics(answer, case["ids"]))
        print(f"{name}: {selected if selected is not None else 'invalid response'}", flush=True)
    result = dict(video=VIDEO, expression=QUERY, frame=16, shown=case["shown"], best_ids=case["best_ids"],
                  candidates=case["visible"]["16"], manifest_hash=digest(data), image_hashes=hashes,
                  model=str(args.model.resolve()), transformers=transformers.__version__,
                  max_new_tokens=512, do_sample=False, roles_first=args.roles_first, rows=rows)
    if args.voice_pair:
        result["mode"] = "voice_pair"
        result["source_expression"] = result.pop("expression")
        result["source_best_ids"] = result.pop("best_ids")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(args.output)


if __name__ == "__main__":
    main()
