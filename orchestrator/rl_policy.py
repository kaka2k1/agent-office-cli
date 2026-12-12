"""Policy model for the RL loop: Qwen3-4B (chat, HF weights; same family as the served `qwen3:4b`) in 4-bit NF4
with a LoRA adapter (peft). Also a tiny random Qwen3 for CPU smoke tests. Heavy imports are lazy.
"""
from __future__ import annotations

import os

BASE_MODEL = os.environ.get("AO_RL_BASE", "Qwen/Qwen3-4B")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_tokenizer(base: str = BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_policy(base: str = BASE_MODEL, adapter: str | None = None, *, four_bit: bool = True,
                trainable: bool = True, lora_r: int = 16, lora_alpha: int = 32, smoke: bool = False):
    """Returns (model, tokenizer). smoke=True -> tiny random Qwen3 on CPU (only the tokenizer is downloaded)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = load_tokenizer(base)
    if smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
                          tie_word_embeddings=True)
        model = Qwen3ForCausalLM(cfg)
    else:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        kw = {"dtype": torch.bfloat16, "device_map": {"": 0}, "low_cpu_mem_usage": True,
              "attn_implementation": "sdpa"}
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(base, **kw)
        if trainable and four_bit:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                    gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    else:
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    return model, tok


def generate(model, tok, conversations: list[list[dict]], *, n: int = 1, temperature: float = 0.0,
             top_p: float = 0.95, max_new_tokens: int = 512, batch_size: int = 8, seed: int = 0,
             prefix: str = "", stop_strings: list[str] | None = None) -> list[list[str]]:
    """For each conversation, n completions (greedy if temperature == 0). Thinking disabled (enable_thinking=False).
    prefix: prefilled start of the assistant turn; returned texts include it."""
    import torch
    model.eval()
    use_cache_prev = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix
               for c in conversations]
    flat = [(i, p) for i, p in enumerate(prompts) for _ in range(n)]
    out: list[list[str]] = [[] for _ in prompts]
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    for s in range(0, len(flat), batch_size):
        chunk = flat[s:s + batch_size]
        enc = tok([p for _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id}
        if stop_strings:
            kw.update(stop_strings=stop_strings, tokenizer=tok)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            gen = model.generate(**enc, **kw)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (i, _), t in zip(chunk, texts):
            out[i].append(prefix + t.strip() if prefix else t.strip())
    model.config.use_cache = use_cache_prev
    tok.padding_side = "right"
    return out


def skeleton_narrative(model, tok, messages: list[dict], action_ids: list[str], temperature: float = 0.0) -> str:
    """Hybrid narrative with the JSON skeleton fixed by code (iotp_senior_llm.fill_narrative_skeleton): the model
    fills one string at a time and each fill stops at the closing quote."""
    from .iotp_senior_llm import fill_narrative_skeleton

    def complete(prefix: str, max_tokens: int) -> str:
        text = generate(model, tok, [messages], n=1, temperature=temperature, max_new_tokens=max_tokens,
                        batch_size=1, prefix=prefix, stop_strings=['"'])[0][0]
        return text[len(prefix):]
    return fill_narrative_skeleton(action_ids, complete)
