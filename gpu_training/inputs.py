"""Public prompt format and validation of caller-supplied experiment inputs."""

from collections import Counter
from hashlib import sha256
import json

from recovery.environment import Event
from recovery.protocol import ACTIONS, COMMON, issue, parse
from recovery.records import compact, digest, restore

FIELDS = {"contract", "task", "remaining_budget", "remaining_ticks", "history",
          "original_history", "retry_history"}
CONTRACT_FIELDS = {"deadline", "idempotent", "retry_ticks", "strong_cost", "strong_ticks"}
EVENT_FIELDS = {"at", "action", "observation"}
HEADER = COMMON.replace(
    'Use exactly one lowercase value from weak, strong, wait, retry, confirm, unresolved for the JSON key "action". No other text.',
    "Action names are weak, strong, wait, retry, confirm and unresolved.",
).replace('Output only a JSON object with key "action" and one action name.', "Use the output format below.")
END = "<|im_end|>"
INITIAL_EVENT = Event(0, "create_job", "TIMEOUT")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def file_sha256(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def prompt(public):
    return (
        "<|im_start|>system\n" + HEADER + '\nReturn exactly {"action":"<name>"} on one line.'
        + END + "\n<|im_start|>user\n" + compact(public) + END + "\n<|im_start|>assistant\n"
    )


def answer(action):
    require(action in ACTIONS, "Unknown supervision action")
    return compact({"action": action}) + END + "\n"


def decode(text):
    lines = text.strip().splitlines()
    require(len(lines) == 1, "Expected a one-line action")
    action, error = parse(lines[0])
    require(not error, "Malformed action")
    return action


def token_ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def aligned_tokens(tokenizer, row, context):
    prefix, suffix = prompt(row["x"]), answer(row["y"])
    head, target = token_ids(tokenizer, prefix), token_ids(tokenizer, suffix)
    require(bool(head and target) and head + target == token_ids(tokenizer, prefix + suffix),
            "Supervision token boundary differs")
    require((len(head), len(target)) == (row["prompt"], row["answer"]),
            "Supervision token counts differ from the input")
    require(len(head) + len(target) - 1 <= context, "Supervision exceeds the context")
    return head, target


def validate_dataset(data, tokenizer, context=1024, cap=96):
    """Validate the archived E56 layout without loading a model or a GPU."""
    from .experiment import full_choice

    require(isinstance(data, dict) and set(data) == {"inputs", "train", "probe", "evaluation"},
            "Expected an E56 dataset object")
    rows = data["inputs"]
    require(isinstance(rows, dict) and len(rows) == 928 and
            len(data["train"]) == 32 and len(data["probe"]) == 8 and len(data["evaluation"]) == 32,
            "Unexpected E56 panel or input counts")
    views = {}
    for key, row in rows.items():
        require(set(row) == {"answer", "fid", "key", "near", "prompt", "x", "y"} and
                isinstance(row["fid"], str) and bool(row["fid"]), f"Input {key} has an invalid record")
        public = row["x"]
        require(set(public) == FIELDS and set(public["contract"]) == CONTRACT_FIELDS and
                isinstance(public["task"], str) and public["history"] and
                all(set(e) == EVENT_FIELDS for e in public["history"]),
                f"Input {key} is outside the public prompt schema")
        require(digest(public) == row["key"], f"Input {key} differs from its hash")
        teacher, view = restore(public)
        require(view.history[0] == INITIAL_EVENT and not view.contract.idempotent and
                view.remaining >= 0 and len(teacher.prior) == 24 and
                row["y"] in view.actions() and not issue(view, row["y"]),
                f"Input {key} has an unexpected contract, prior or target")
        choice = full_choice(public, 0.05)
        require(row["y"] == choice["action"] and set(row["near"]) == set(choice["safe_near"]),
                f"Input {key} label differs from the public teacher")
        head, _ = aligned_tokens(tokenizer, row, context)
        require(len(head) + cap <= context, f"Input {key} leaves too little generation context")
        views[key] = view

    used = set()
    families = {}
    for split in ("train", "probe"):
        split_families = set()
        for batch in data[split]:
            roots, anchors = batch["roots"], batch["anchors"]
            require(set(batch) == {"roots", "anchors"} and len(roots) == len(set(roots)) == 8 and
                    len(anchors) == len(set(anchors)) == 12 and anchors[:8] == roots and
                    set(anchors) <= rows.keys() and not (set(anchors) & used),
                    f"{split} has missing or repeated batch inputs")
            counts = Counter(rows[key]["fid"] for key in roots)
            require(sorted(counts.values()) == [2] * 4 and not (counts.keys() & split_families) and
                    all(views[key].history == (INITIAL_EVENT,) for key in roots) and
                    all(rows[key]["fid"] == rows[roots[0]]["fid"] for key in anchors[8:]),
                    f"{split} has an unexpected family or root assignment")
            split_families.update(counts)
            used.update(anchors)
        families[split] = split_families

    families["evaluation"] = set()
    for group in data["evaluation"]:
        keys = group["budget"] + group["evidence"]
        family = group["fid"]
        require(set(group) == {"fid", "budget", "evidence", "pairs"} and
                family not in families["evaluation"] and len(set(keys)) == 14 and
                len(group["budget"]) == 6 and len(group["evidence"]) == 8 and
                len(group["pairs"]) == 6 and set(keys) <= rows.keys() and not (set(keys) & used),
                "Evaluation has missing or repeated inputs")
        require(all(rows[key]["fid"] == family for key in keys) and
                all(views[key].history == (INITIAL_EVENT,) for key in group["budget"][:3]) and
                all(left != right and left in group["budget"] and right in group["budget"] and
                    kind in {"switch", "stable", "overlap", "disjoint_multi"} and
                    stage in {"initial", "waited"} for left, right, kind, stage in group["pairs"]),
                "Evaluation contains inconsistent family, pair or history assignments")
        families["evaluation"].add(family)
        used.update(keys)

    require(used == rows.keys() and len(set.union(*families.values())) == 192,
            "Inputs or family splits overlap or are incomplete")
    return {split: len(keys) for split, keys in families.items()}
