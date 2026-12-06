"""Model I/O, adapter lifecycle, and the common train/inference token boundary."""

from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from . import BASE, REVISION
from .data import prompt_text


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def load(source, device, tuning=None, alignment=False, rank=16):
    """LoRA alignment shares one backbone between policy and frozen SFT reference."""
    local = Path(source)
    source = str(local.resolve()) if local.is_dir() else source
    adapter = (local / "adapter_config.json").is_file()
    base, revision = source, REVISION if source == BASE else None
    if adapter:
        cfg = PeftConfig.from_pretrained(source)
        base, revision = cfg.base_model_name_or_path, cfg.revision
    tok = AutoTokenizer.from_pretrained(source, revision=None if adapter else revision)
    tok.pad_token = tok.eos_token

    dtype = torch.float32
    if device != "cpu" and tuning != "full":
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    policy = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=dtype).to(device)
    if adapter:
        if tuning == "full":
            raise ValueError("Full SFT needs a base or full-model checkpoint.")
        policy = PeftModel.from_pretrained(policy, source, is_trainable=tuning is not None)
        if alignment:
            policy.load_adapter(source, adapter_name="reference", is_trainable=False)
            policy.set_adapter("default")
    elif tuning == "lora":
        # PEFT freezes W and learns B @ A with rank r. B starts at zero, so the
        # first forward matches the starting model. Alpha/r scales the update.
        config = LoraConfig(
            task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], revision=revision,
        )
        policy = get_peft_model(policy, config)
    if tuning is not None:
        # Non-reentrant checkpointing also works with frozen input embeddings.
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.eval()
    return policy, tok


@contextmanager
def reference(policy):
    """At an adapter warm start, disabling LoRA would wrongly reference the raw base."""
    with torch.no_grad():
        if "reference" in policy.peft_config:
            policy.set_adapter("reference")
            try:
                yield
            finally:
                policy.set_adapter("default")
        else:
            with policy.disable_adapter():
                yield


def prompt_ids(tok, question, numeric=True):
    ids = tok.encode(prompt_text(question, numeric), add_special_tokens=False)
    return ([tok.bos_token_id] if tok.bos_token_id is not None else []) + ids


def response_ids(tok, answer):
    return tok.encode(answer.strip(), add_special_tokens=False) + [tok.eos_token_id]


def score(policy, prompt, response, critic=None):
    """log p(action_t | prompt, earlier actions), optionally V(state_t), one sequence."""
    tokens = torch.tensor([prompt + response], device=policy.device)
    # The last prompt token predicts the first response token. The final hidden
    # state has no next target. Both policy and critic use this same shift.
    out = policy(input_ids=tokens, use_cache=False, output_hidden_states=critic is not None,
                 logits_to_keep=len(response) + 1)
    logits = out.logits[0, :-1].float()
    targets = tokens[0, -len(response):]
    logps = -F.cross_entropy(logits, targets, reduction="none")
    values = None
    if critic is not None:
        states = out.hidden_states[-1][0, -len(response)-1:-1]
        values = critic(states.float()).squeeze(-1)
    return logps, values


@torch.no_grad()
def generate(policy, tok, prompt, budget, count=1, sample=False):
    """Return response IDs including the first EOS and excluding all subsequent padding."""
    if len(prompt) + budget > policy.config.max_position_embeddings:
        raise ValueError("Prompt plus generation budget exceeds the model context.")
    tokens = torch.tensor([prompt], device=policy.device)
    # PPO/GRPO score the raw policy distribution, so rollouts sample at T=1
    # with no top-k/top-p filtering or repetition penalties.
    config = GenerationConfig(
        max_new_tokens=budget, do_sample=sample, num_return_sequences=count,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id, use_cache=True, **({"top_k": 0} if sample else {}),
    )
    was_training = policy.training
    policy.eval()
    try:
        result = policy.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                 generation_config=config)
    finally:
        policy.train(was_training)
    responses = []
    for row in result[:, len(prompt):].tolist():
        if tok.eos_token_id in row:
            row = row[:row.index(tok.eos_token_id) + 1]
        responses.append(row)
    return responses


def save_policy(policy, tok, path):
    if isinstance(policy, PeftModel):
        policy.save_pretrained(path, selected_adapters=["default"])
    else:
        policy.save_pretrained(path)
    tok.save_pretrained(path)
