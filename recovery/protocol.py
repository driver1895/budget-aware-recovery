"""Frozen P04 interface. No decoding masks, repair turns or privileged metadata."""
import json
from .records import SYSTEM, compact
from .environment import CONFIRM, UNRESOLVED, WEAK, STRONG, WAIT, RETRY

ACTIONS = (CONFIRM, UNRESOLVED, WEAK, STRONG, WAIT, RETRY)
COMMON = SYSTEM + """
A retry becomes indexed when it commits. MULTIPLE means more than one indexed job. An ACK proves the retry took effect, not that the original failed. An existing proof of success survives a same-key timeout if idempotent. A later query cannot retroactively authorize an unsafe retry.
Use exactly one lowercase value from weak, strong, wait, retry, confirm, unresolved for the JSON key "action". No other text."""
PROMPTS = {
    "raw": COMMON,
    "plain": COMMON + """
Act as a careful recovery agent. Review the available evidence, time and budget, consider your options and choose the best next step. Return only the requested JSON.""",
    "enhanced": COMMON + """
Plan silently. First check whether exactly one effect is already proven. Distinguish the original operation from the retry. Treat PENDING, EMPTY and RECEIPT as uncertainty. Exclude unsupported confirmation and unsafe or repeated retry. Check each fee and duration. For each possible retry duration subtract it from the deadline to find the latest useful verification response. Compare waiting for a better snapshot, polling twice and using a weak read to route later checks. Weight compatible histories by their counts after each possible observation. Optimize the full plan. When no useful step remains report the evidence-based outcome. Output only the action JSON."""
}


def chat(data, condition, answer=None):
    seq = [dict(role="system", content=PROMPTS[condition]), dict(role="user", content=compact(data))]
    if answer is not None:
        seq.append(dict(role="assistant", content=compact(dict(action=answer))))
    return {"messages": seq}


def prompt(data, condition):
    return "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n"
                   for m in chat(data, condition)["messages"])+"<|im_start|>assistant\n"


def parse(raw):
    def unique(pairs):
        if len(pairs) != 1:
            raise ValueError("Expected exactly one field")
        return dict(pairs)
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError):
        return None, "invalid_json"
    if not isinstance(obj, dict) or set(obj) != {"action"} or not isinstance(obj["action"], str):
        return None, "schema"
    if obj["action"] not in ACTIONS:
        return None, "unknown_action"
    return obj["action"], ""


def issue(v, action):
    if action not in ACTIONS:
        return "unknown_action"
    if action == RETRY and v.retried:
        return "repeat_retry"
    if v.contract.cost(action) > v.budget:
        return "over_budget"
    if v.contract.ticks(action) > v.remaining:
        return "out_of_time"
    if action == RETRY and not (v.contract.idempotent or v.saw("NOT_EXECUTED")):
        return "unsafe_retry"
    if action == CONFIRM and not v.supported:
        return "unsupported_confirmation"
    return ""
