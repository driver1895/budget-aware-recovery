"""Offline Qwen3 loading, LoRA checkpoints, sampling and prefix replay."""

from hashlib import sha256
import math
import time

import peft
from safetensors.torch import load_file, save_file
import torch
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM

from recovery.records import digest

from .inputs import END, aligned_tokens, decode, file_sha256, prompt, read_json, require, token_ids

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 505056
CONTEXT = 1024
CAP = 96


def base_files(path):
    """Identify the local safetensors files without scanning neighboring folders."""
    require(path.is_dir(), "Expected a local Qwen3 model directory")
    names = {"config.json"}
    if (path / "generation_config.json").is_file():
        names.add("generation_config.json")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        require(not (path / "model.safetensors").exists(),
                "Both single-file and sharded weights exist. Use a directory with one checkpoint layout.")
        shards = set(read_json(index)["weight_map"].values())
        require(bool(shards) and all(name.endswith(".safetensors") and
                "/" not in name and "\\" not in name and ":" not in name for name in shards),
                "Unexpected shard path in the weight index")
        names.update(shards)
        names.add(index.name)
    else:
        names.add("model.safetensors")
    require(all((path / name).is_file() for name in names), "Missing local model config or safetensors shard")
    return {name: file_sha256(path / name) for name in sorted(names)}


def adapter_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def get_adapter(model):
    return peft.get_peft_model_state_dict(model, save_embedding_layers=False)


def adapter_digest(model):
    return digest({key: sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                   for key, value in get_adapter(model).items()})


def load_adapter(model, path):
    saved = load_file(str(path))
    expected = get_adapter(model)
    require(saved.keys() == expected.keys() and all(
        value.shape == expected[key].shape and value.dtype == torch.float32 and
        bool(torch.isfinite(value).all()) for key, value in saved.items()
    ), "Adapter keys, shapes or FP32 tensors are incompatible with the D30 LoRA configuration")
    peft.set_peft_model_state_dict(model, saved)
    require(all(torch.equal(value.detach().cpu(), saved[key]) for key, value in get_adapter(model).items()),
            "Adapter reload differs from the supplied weights")


def build_model(base, adapter, tokenizer, device):
    # Reset seeds independently for each arm. S and R start with fresh optimizers.
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    real = base is not None
    if real:
        require(device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                "The 4B run requires a BF16-capable CUDA device")
        require(torch.cuda.mem_get_info(device)[0] >= 21 * 2**30,
                "The archived 4B run requires 21 GiB of free GPU memory at startup")
        model = Qwen3ForCausalLM.from_pretrained(
            str(base), local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
            device_map={"": str(device)}, attn_implementation="sdpa",
        )
        require((model.config.hidden_size, model.config.num_hidden_layers, model.config.vocab_size)
                == (2560, 36, 151936), "Expected the Qwen3 4B architecture")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        config = Qwen3Config(
            vocab_size=tokenizer.get_vocab_size(), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            tie_word_embeddings=True, max_position_embeddings=CONTEXT, sliding_window=None,
        )
        config._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(config).to(device)
    model.config.use_cache = False
    encoder_size = tokenizer.get_vocab_size()
    require(encoder_size <= model.config.vocab_size and tokenizer.token_to_id(END) is not None,
            "Tokenizer vocabulary or end marker is incompatible")
    torch.manual_seed(SEED + 1)
    model = peft.get_peft_model(model, peft.LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, bias="none",
    ))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    require(bool(params) and all("lora_" in name and p.dtype == torch.float32 for name, p in params.items()),
            "Expected to train only FP32 LoRA parameters")
    if real:
        require(len(params) == 504 and sum(p.numel() for p in params.values()) == 33030144,
                "Unexpected 4B adapter size")
        load_adapter(model, adapter)
    require(all(module.p == 0 for module in model.modules() if isinstance(module, torch.nn.Dropout)),
            "Dropout must be disabled for log-probability replay")
    return model.train()


class Policy:
    def __init__(self, model, tokenizer, deadline, cap=CAP):
        self.model = model
        self.tokenizer = tokenizer
        self.deadline = deadline
        self.device = next(model.parameters()).device
        self.eos = tokenizer.token_to_id(END)
        self.cap = cap
        self.cache = {}

    def logits(self, prefix, keep):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Elapsed time limit reached")
        require(len(prefix) <= CONTEXT, "Context overflow")
        ids = torch.tensor([prefix], device=self.device)
        return self.model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[0].float()

    def next_log_probs(self, prefix):
        return self.logits(prefix, 1)[0].log_softmax(dim=-1)

    @torch.no_grad()
    def generate(self, public, seed=None):
        head = token_ids(self.tokenizer, prompt(public))
        require(len(head) + self.cap <= CONTEXT, "Generation context overflow")
        generator = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
        tokens, observed = [], []
        for _ in range(self.cap):
            logp = self.next_log_probs(head + tokens)
            require(len(logp) == self.model.config.vocab_size and bool(torch.isfinite(logp).all()),
                    "Non-finite or misaligned output distribution")
            token = int(logp.argmax() if generator is None else
                        torch.multinomial(logp.exp(), 1, generator=generator).item())
            tokens.append(token)
            observed.append(float(logp[token]))
            if token == self.eos:
                break
        ended = tokens[-1] == self.eos
        text = self.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
        action, error = None, "truncated"
        if ended:
            try:
                action, error = decode(text), ""
            except (ValueError, TypeError, RecursionError):
                error = "malformed"
        return dict(key=digest(public), head=head, seed=seed, tokens=tokens, logp=observed,
                    action=action, text=text, error=error, eos=ended)

    def greedy(self, public):
        key = digest(public)
        if key not in self.cache:
            result = self.generate(public)
            self.cache[key] = (result["action"], result["error"])
        return self.cache[key]

    def token_log_prob(self, prefix, token):
        return self.next_log_probs(prefix)[token]

    def replay(self, turn):
        # The gradient uses the same token prefixes as generation.
        tokens, head = turn["tokens"], turn["head"]
        logp = torch.stack([
            checkpoint(self.token_log_prob, head + tokens[:i], token, use_reentrant=False)
            for i, token in enumerate(tokens)
        ])
        delta = logp.detach() - torch.tensor(turn["logp"], device=self.device, dtype=torch.float32)
        peak, net = float(delta.abs().max()), abs(float(delta.sum()))
        require(math.isfinite(peak) and math.isfinite(net) and
                peak <= (0.0001 if self.device.type == "cpu" else 0.02) and net <= 0.05,
                "Sampled and recomputed log probabilities differ beyond the archived tolerance")
        return logp.sum(), peak, net

    def supervised_loss(self, row):
        head, target = aligned_tokens(self.tokenizer, row, CONTEXT)
        logits = self.logits(head + target[:-1], len(target))
        labels = torch.tensor(target, device=self.device)
        return torch.nn.functional.cross_entropy(logits, labels)


def save_adapter(policy, output, public):
    model = policy.model
    target = output / "adapter_model.safetensors"
    before = adapter_digest(model)
    save_file({key: value.detach().contiguous().cpu() for key, value in get_adapter(model).items()},
              str(target))
    model.peft_config["default"].save_pretrained(str(output))
    model.eval()
    first = policy.generate(public)["tokens"]
    with torch.no_grad():
        for param in adapter_params(model):
            param.zero_()
    load_adapter(model, target)
    require(adapter_digest(model) == before and policy.generate(public)["tokens"] == first,
            "Saved adapter did not round-trip")
    return {"sha256": file_sha256(target), "state": before}
