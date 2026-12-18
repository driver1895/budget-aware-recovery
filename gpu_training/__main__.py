"""Command line entry for the portable training package."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from .inputs import file_sha256, read_json, require, validate_dataset, write_json


def settings():
    parser = argparse.ArgumentParser(description="Offline E56 GPU training and evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check the E56 dataset and tokenizer on CPU")
    validate.add_argument("--data", type=Path, required=True)
    validate.add_argument("--tokenizer", type=Path, required=True)
    smoke = commands.add_parser("smoke", help="Run all arms on synthetic inputs with a random tiny model")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for name, limit in (("probe", 3600), ("compare", 21600)):
        run = commands.add_parser(name, help=f"Run the archived {name} protocol")
        for option in ("base", "adapter", "data", "tokenizer", "out"):
            run.add_argument("--" + option, type=Path, required=True)
        run.add_argument("--seconds", type=int, default=limit, help="Elapsed time limit for model calls")
        run.add_argument("--save-traces", action="store_true", help="Write detailed rollouts to the local output")
        if name == "compare":
            run.add_argument("--probe", type=Path, required=True, help="Successful probe output directory")
    return parser.parse_args()


def fingerprints(args, device, dataset_hash, tokenizer_hash):
    from .policy import base_files
    import torch

    root = Path(__file__).resolve().parents[1]
    sources = {file.relative_to(root).as_posix(): file_sha256(file)
               for package in ("gpu_training", "recovery") for file in sorted((root / package).glob("*.py"))}
    return dict(dataset=dataset_hash, tokenizer=tokenizer_hash,
                adapter=file_sha256(args.adapter), base=base_files(args.base), sources=sources,
                versions={name: version(name) for name in
                          ("torch", "transformers", "peft", "tokenizers", "safetensors", "accelerate")},
                device=torch.cuda.get_device_name(device))


def main():
    args = settings()
    os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", TOKENIZERS_PARALLELISM="false",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")

    if args.command != "smoke":
        from tokenizers import Tokenizer

        data_bytes, tokenizer_bytes = args.data.read_bytes(), args.tokenizer.read_bytes()
        dataset_hash, tokenizer_hash = sha256(data_bytes).hexdigest(), sha256(tokenizer_bytes).hexdigest()
        data = json.loads(data_bytes)
        tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
        panels = validate_dataset(data, tokenizer)
        print(f"Validated {len(data['inputs'])} E56 inputs and these family panels: {panels}", flush=True)
        if args.command == "validate":
            return

    import torch

    torch.set_num_threads(2)
    if args.command == "smoke":
        from .smoke import smoke

        require(args.device != "cuda" or torch.cuda.is_available(), "CUDA is unavailable")
        smoke(args.out, torch.device("cuda:0" if args.device == "cuda" else "cpu"))
        return

    from .training import run_arm, run_comparison

    require(args.seconds > 0, "The elapsed time limit must be positive")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "The 4B probe and comparison need a BF16-capable CUDA device")
    require(not args.out.exists(), "Use a new output directory")
    device = torch.device("cuda:0")
    identity = fingerprints(args, device, dataset_hash, tokenizer_hash)
    deadline = time.monotonic() + args.seconds
    common = dict(base=args.base, adapter=args.adapter, save_traces=args.save_traces)
    if args.command == "probe":
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "inputs.json", identity)
        result = run_arm(data, "probe", args.out / "probe", tokenizer, device, deadline, **common)
        write_json(args.out / "probe_receipt.json", result)
        print(result["gate"])
        if not result["gate"]["passed"]:
            raise SystemExit("Probe gate did not pass. The comparison requires a passing probe.")
    else:
        receipt = read_json(args.probe / "probe_receipt.json")
        require(receipt["arm"] == "probe" and receipt["steps"] == 8 and
                receipt["gate"]["passed"] and receipt["end"] == receipt["start"],
                "No passing probe on the starting adapter")
        require(identity == read_json(args.probe / "inputs.json"),
                "Probe and comparison differ in inputs, runtime, device or source files")
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "inputs.json", identity)
        run_comparison(data, args.out, tokenizer, device, deadline, initial=receipt["start"], **common)
        print("Finished B, S and R. See comparison.json and each arm's eval.json.")


if __name__ == "__main__":
    main()
