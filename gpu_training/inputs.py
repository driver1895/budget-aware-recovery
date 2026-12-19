"""Public prompt format and validation of caller-supplied experiment inputs."""

from itertools import combinations
from hashlib import sha256
import json

from recovery.environment import Event
from recovery.protocol import ACTIONS, COMMON, issue, parse
from recovery.records import TASKS, compact, digest, restore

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


def pair_kind(left, right):
    if len(left) == len(right) == 1:
        return "stable" if left == right else "switch"
    return "overlap" if left & right else "disjoint_multi"


def check_evidence(views, keys, band):
    """The same retry ACK has different implications after PENDING and NOT_EXECUTED."""
    for index, key in enumerate(keys):
        view = views[key]
        contract = view.contract
        observation = "PENDING" if index < 2 else "NOT_EXECUTED"
        history = (INITIAL_EVENT, Event(contract.strong_ticks, "strong", observation))
        if index % 2:
            history += (Event(contract.strong_ticks + contract.retry_ticks, "retry", "ACK"),)
        require(view.history == history and view.budget == band * contract.strong_cost,
                f"Input {key} differs from the expected evidence contrast")


def check_budget_group(group, rows, views):
    from .experiment import budgets

    keys = group["budget"]
    expected = set()
    for stage, triad in (("initial", keys[:3]), ("waited", keys[3:])):
        history = (INITIAL_EVENT,)
        if stage == "waited":
            history += (Event(1, "wait", "WAITED"),)
        require(all(views[k].history == history for k in triad) and
                tuple(views[k].budget for k in triad) == budgets(views[triad[0]].contract),
                f"Incorrect {stage} budget order or history")
        for left, right in combinations(triad, 2):
            kind = pair_kind(set(rows[left]["near"]), set(rows[right]["near"]))
            expected.add((left, right, kind, stage))
    pairs = group["pairs"]
    require(len(pairs) == len(expected) and
            all(isinstance(pair, list) and len(pair) == 4 and all(isinstance(x, str) for x in pair)
                for pair in pairs) and {tuple(pair) for pair in pairs} == expected,
            "Evaluation pairs differ from the six within-stage teacher comparisons")


def check_panels(data, views):
    from .experiment import budgets

    rows = data["inputs"]
    used = set()
    families = {}
    for split in ("train", "probe"):
        split_families = set()
        for index, batch in enumerate(data[split]):
            roots, anchors = batch["roots"], batch["anchors"]
            require(set(batch) == {"roots", "anchors"} and len(roots) == len(set(roots)) == 8 and
                    len(anchors) == len(set(anchors)) == 12 and anchors[:8] == roots and
                    set(anchors) <= rows.keys() and not (set(anchors) & used),
                    f"{split} has missing or repeated batch inputs")
            for position in range(4):
                left, right = roots[2 * position:2 * position + 2]
                fid = rows[left]["fid"]
                bands = budgets(views[left].contract)
                # The LM, LH, MH schedule restarts at the beginning of each panel.
                scheduled = ((0, 1), (0, 2), (1, 2))[(4 * index + position) % 3]
                require(fid == rows[right]["fid"] and fid not in split_families and
                        all(views[k].history == (INITIAL_EVENT,) for k in (left, right)) and
                        (views[left].budget, views[right].budget) == tuple(bands[i] for i in scheduled),
                        f"Unexpected {split} family or budget assignment at batch {index}")
                split_families.add(fid)
            require(all(rows[k]["fid"] == rows[roots[0]]["fid"] for k in anchors[8:]),
                    f"Unexpected {split} evidence family")
            check_evidence(views, anchors[8:], index % 2)
            used.update(anchors)
        families[split] = split_families

    families["evaluation"] = set()
    for group in data["evaluation"]:
        keys = group["budget"] + group["evidence"]
        family = group["fid"]
        require(set(group) == {"fid", "budget", "evidence", "pairs"} and
                family not in families["evaluation"] and len(set(keys)) == 14 and
                len(group["budget"]) == 6 and len(group["evidence"]) == 8 and
                set(keys) <= rows.keys() and not (set(keys) & used) and
                all(rows[k]["fid"] == family for k in keys),
                "Evaluation has missing, repeated or misassigned inputs")
        check_budget_group(group, rows, views)
        check_evidence(views, group["evidence"][:4], 0)
        check_evidence(views, group["evidence"][4:], 1)
        families["evaluation"].add(family)
        used.update(keys)

    require(used == rows.keys() and len(set.union(*families.values())) == 192,
            "Inputs or family splits overlap or are incomplete")
    return {split: len(keys) for split, keys in families.items()}


def check_families(rows):
    """Bind each ID to one public context and each service table to just one ID."""
    contexts, owners, states = {}, {}, set()
    for key, row in rows.items():
        public, fid = row["x"], row["fid"]
        context = digest([public[field] for field in ("task", "contract", "original_history", "retry_history")])
        require(contexts.setdefault(fid, context) == context, f"Public context changed within family at {key}")
        # Reordering the rows of a count table cannot create an independent family.
        table = digest([sorted(public["original_history"]), sorted(public["retry_history"])])
        require(owners.setdefault(table, fid) == fid, f"Service statistics reused across families at {key}")
        require(row["key"] not in states, f"Repeated public input at {key}")
        states.add(row["key"])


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
                isinstance(row["fid"], str) and bool(row["fid"]) and
                isinstance(row["near"], list) and all(a in ACTIONS for a in row["near"]) and
                len(row["near"]) == len(set(row["near"])), f"Input {key} has an invalid record")
        public = row["x"]
        require(set(public) == FIELDS and set(public["contract"]) == CONTRACT_FIELDS and
                public["task"] in TASKS.values() and public["history"] and
                all(type(public[k]) is int for k in ("remaining_ticks", "remaining_budget")) and
                all(set(e) == EVENT_FIELDS and type(e["at"]) is int for e in public["history"]),
                f"Input {key} is outside the public prompt schema")
        require(digest(public) == row["key"], f"Input {key} differs from its hash")
        teacher, view = restore(public)
        require(view.history[0] == INITIAL_EVENT and not view.contract.idempotent and
                view.remaining >= 0 and len(teacher.prior) == len({w for w, _ in teacher.prior}) == 24 and
                row["y"] in view.actions() and not issue(view, row["y"]),
                f"Input {key} has an unexpected contract, prior or target")
        views[key] = view

    check_families(rows)
    panels = check_panels(data, views)
    for key, row in rows.items():
        choice = full_choice(row["x"], 0.05)
        require(row["y"] == choice["action"] and set(row["near"]) == set(choice["safe_near"]),
                f"Input {key} label differs from the public teacher")
        head, _ = aligned_tokens(tokenizer, row, context)
        require(len(head) + cap <= context, f"Input {key} leaves too little generation context")
    return panels
