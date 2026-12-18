"""A synthetic, offline run through the actual training and evaluation entry points."""

import time

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from recovery.environment import Contract, View
from recovery.records import digest, public_input
from recovery.teacher import Statistics

from .experiment import full_choice
from .inputs import END, aligned_tokens, answer, prompt, require, token_ids, write_json
from .training import run_arm, run_comparison


def synthetic_inputs():
    contract = Contract(deadline=3)
    stats = Statistics(
        (("applied", 0, 1, 3, 2), ("applied", 3, 1, 2, 1), ("no_effect", 1, 0, 4, 1)),
        ((1, 2), (2, 1)),
    )
    rows = {}
    for band, budget in zip("LMH", (2, 3, 4)):
        public = public_input("export", stats, View(contract, budget))
        choice = full_choice(public, 0.05)
        rows[band] = dict(x=public, y=choice["action"], near=choice["safe_near"],
                          fid="synthetic-demo", key=digest(public))
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        [prompt(row["x"]) + answer(row["y"]) for row in rows.values()],
        trainers.BpeTrainer(vocab_size=768, show_progress=False, special_tokens=["<unk>", "<|im_start|>", END],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    for row in rows.values():
        row.update(prompt=len(token_ids(tokenizer, prompt(row["x"]))),
                   answer=len(token_ids(tokenizer, answer(row["y"]))))
        aligned_tokens(tokenizer, row, context=1024)
    batch = {"roots": ["L", "H"], "anchors": ["L", "H", "M"]}
    data = dict(inputs=rows, train=[batch], probe=[batch],
                evaluation=[dict(fid="synthetic-demo", budget=list("LMH"), evidence=[], pairs=[])])
    return data, tokenizer


def smoke(output, device):
    output.mkdir(parents=True, exist_ok=False)
    data, tokenizer = synthetic_inputs()
    deadline = time.monotonic() + 300
    cap = 8
    probe = run_arm(data, "probe", output / "probe", tokenizer, device, deadline, cap=cap)
    result = run_comparison(data, output, tokenizer, device, deadline, cap=cap, initial=probe["start"])
    roots = len(data["train"][0]["roots"])
    require(result["B"]["steps"] == 0 and result["S"]["steps"] == result["R"]["steps"] == 1,
            "Synthetic run did not execute the expected arms")
    write_json(output / "smoke.json", {"arms": result, "probe": probe, "roots_per_update": roots,
                                      "notice": "Synthetic pipeline exercise, without a performance claim."})
    print("Synthetic smoke passed. See smoke.json and the per-arm output files.")
