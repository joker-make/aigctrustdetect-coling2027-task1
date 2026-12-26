"""Unified multi-family frozen-embedding high-layer LoRA models and deterministic multi-window scoring."""
import gc
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

BACKBONE_SPECS = {
    "xlmr-large": {
        "hf_id": "FacebookAI/xlm-roberta-large",
        "arch": "xlmr",
        "num_layers": 24,
        "lora_start": 16,
        "pool_layers": (21, 22, 23, 24),
        "targets": ("query", "key", "value", "dense"),
        "max_tokens": 384,
        "group_batch": 4,
        "accum": 2,
        "lr": 2e-4,
        "head_lr": 1e-3,
        "eval_batch": 48,
        "v3_recipe": False,
    },
    "eurollm-1.7b": {
        "hf_id": "utter-project/EuroLLM-1.7B",
        "arch": "decoder",
        "num_layers": 24,
        "lora_start": 14,
        "pool_layers": (21, 22, 23, 24),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 384,
        "group_batch": 4,
        "accum": 2,
        "lr": 2e-4,
        "head_lr": 1e-3,
        "eval_batch": 32,
        "v3_recipe": False,
    },
    "eurollm-1.7b-v2": {
        "hf_id": "utter-project/EuroLLM-1.7B",
        "arch": "decoder",
        "num_layers": 24,
        "lora_start": 12,
        "pool_layers": (19, 21, 23, 24),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 448,
        "group_batch": 3,
        "accum": 3,
        "lr": 1.8e-4,
        "head_lr": 8e-4,
        "eval_batch": 24,
        "v3_recipe": False,
    },
    "qwen25-1.5b": {
        "hf_id": "Qwen/Qwen2.5-1.5B",
        "arch": "decoder",
        "num_layers": 28,
        "lora_start": 18,
        "pool_layers": (25, 26, 27, 28),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 384,
        "group_batch": 4,
        "accum": 2,
        "lr": 2e-4,
        "head_lr": 1e-3,
        "eval_batch": 32,
        "v3_recipe": False,
    },
    "qwen25-7b": {
        "hf_id": "Qwen/Qwen2.5-7B",
        "arch": "decoder",
        "num_layers": 28,
        "lora_start": 18,
        "pool_layers": (25, 26, 27, 28),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 320,
        "group_batch": 1,
        "accum": 8,
        "lr": 1.2e-4,
        "head_lr": 6e-4,
        "eval_batch": 8,
        "int8_frozen": True,
        "grad_ckpt": True,
        "v3_recipe": False,
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-4B",
        "arch": "decoder",
        "num_layers": 36,
        "lora_start": 24,
        "pool_layers": (33, 34, 35, 36),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 320,
        "group_batch": 2,
        "accum": 4,
        "lr": 1.5e-4,
        "head_lr": 8e-4,
        "eval_batch": 24,
        "grad_ckpt": True,
        "v3_recipe": False,
    },
    "qwen3-4b-long": {
        "hf_id": "Qwen/Qwen3-4B",
        "arch": "decoder",
        "num_layers": 36,
        "lora_start": 22,
        "pool_layers": (31, 33, 35, 36),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "max_tokens": 384,
        "group_batch": 2,
        "accum": 4,
        "lr": 1.2e-4,
        "head_lr": 6e-4,
        "eval_batch": 24,
        "grad_ckpt": True,
        "v3_recipe": False,
    },
    "qwen3-4b-v3": {
        "hf_id": "Qwen/Qwen3-4B",
        "arch": "decoder",
        "num_layers": 36,
        "lora_start": 22,
        "pool_layers": (31, 33, 35, 36),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "max_tokens": 640,
        "group_batch": 2,
        "accum": 4,
        "lr": 1.0e-4,
        "head_lr": 6e-4,
        "eval_batch": 12,
        "grad_ckpt": True,
        "v3_recipe": True,
    },
    "eurobert-2.1b": {
        "hf_id": "EuroBERT/EuroBERT-2.1B",
        "arch": "eurobert",
        "num_layers": 32,
        "lora_start": 14,
        "pool_layers": (27, 29, 31, 32),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "max_tokens": 512,
        "group_batch": 4,
        "accum": 2,
        "lr": 1.5e-4,
        "head_lr": 8e-4,
        "eval_batch": 32,
        "trust_remote_code": False,
        "grad_ckpt": True,
        "v3_recipe": True,
    },
    "eurollm-1.7b-v3": {
        "hf_id": "utter-project/EuroLLM-1.7B",
        "arch": "decoder",
        "num_layers": 24,
        "lora_start": 12,
        "pool_layers": (19, 21, 23, 24),
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "max_tokens": 640,
        "group_batch": 4,
        "accum": 2,
        "lr": 1.2e-4,
        "head_lr": 7e-4,
        "eval_batch": 24,
        "grad_ckpt": True,
        "v3_recipe": True,
    },
    "xlmr-large-v3": {
        "hf_id": "FacebookAI/xlm-roberta-large",
        "arch": "xlmr",
        "num_layers": 24,
        "lora_start": 8,
        "pool_layers": (21, 22, 23, 24),
        "targets": (),
        "full_top_ft": True,
        "max_tokens": 512,
        "group_batch": 8,
        "accum": 1,
        "lr": 2.0e-5,
        "head_lr": 3e-4,
        "eval_batch": 48,
        "grad_ckpt": True,
        "v3_recipe": True,
    },
}


class _Int8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_q, scale, bias):
        ctx.save_for_backward(weight_q, scale)
        w = weight_q.to(x.dtype) * scale.to(x.dtype)
        return F.linear(x, w, bias.to(x.dtype) if bias is not None else None)

    @staticmethod
    def backward(ctx, grad_output):
        weight_q, scale = ctx.saved_tensors
        w = weight_q.to(grad_output.dtype) * scale.to(grad_output.dtype)
        return grad_output @ w, None, None, None


class Int8Linear(nn.Module):
    """Pure-PyTorch per-channel INT8 weight-only frozen Linear (zero BF16 weight saved in autograd)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
        q = (w / scale).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight_q", q)
        self.register_buffer("scale", scale.to(torch.bfloat16))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x):
        return _Int8LinearFn.apply(x, self.weight_q, self.scale, self.bias)


def quantize_layers_int8(backbone: nn.Module) -> int:
    count = 0
    for layer in backbone.layers:
        for mod_name, mod in list(layer.named_modules()):
            if not mod_name or not isinstance(mod, nn.Linear):
                continue
            parts = mod_name.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], Int8Linear(mod))
            count += 1
    return count


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 12, alpha: float = 24.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def inject_lora(backbone: nn.Module, spec: dict, r: int, alpha: float, dropout: float = 0.1) -> int:
    layers = backbone.encoder.layer if spec["arch"] == "xlmr" else backbone.layers
    targets = set(spec["targets"])
    injected = 0
    for idx in range(spec["lora_start"], len(layers)):
        layer = layers[idx]
        for mod_name, mod in list(layer.named_modules()):
            if not mod_name:
                continue
            if spec["arch"] == "xlmr" and "attention" not in mod_name:
                continue
            leaf = mod_name.split(".")[-1]
            if leaf in targets and isinstance(mod, (nn.Linear, Int8Linear)):
                parts = mod_name.split(".")[:-1]
                parent = layer
                for p in parts:
                    parent = getattr(parent, p)
                setattr(parent, leaf, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
                injected += 1
    return injected


class CrossLingualLoRAModel(nn.Module):
    def __init__(self, backbone_name: str, model_path: str | Path | None = None, r: int = 12, pool_mode: str = "mean"):
        super().__init__()
        self.backbone_name = backbone_name
        self.pool_mode = pool_mode
        self.spec = BACKBONE_SPECS[backbone_name]
        src = str(model_path) if model_path is not None else self.spec["hf_id"]

        kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
        if self.spec["arch"] == "xlmr":
            kwargs["add_pooling_layer"] = False
        if self.spec.get("trust_remote_code", False):
            kwargs["trust_remote_code"] = True
            from transformers import modeling_rope_utils
            if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
                def _default_rope(config, device=None, seq_len=None, **kw):
                    base = getattr(config, "rope_theta", 10000.0)
                    dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
                    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim))
                    return inv_freq, 1.0
                modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = _default_rope

        self.backbone = AutoModel.from_pretrained(src, **kwargs)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.spec.get("int8_frozen", False):
            quantize_layers_int8(self.backbone)
            gc.collect()
        if self.spec.get("grad_ckpt", False) and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if self.spec.get("full_top_ft", False):
            layers = self.backbone.encoder.layer if self.spec["arch"] == "xlmr" else self.backbone.layers
            for idx in range(self.spec["lora_start"], len(layers)):
                layers[idx].float()
                for p in layers[idx].parameters():
                    p.requires_grad = True
            self.injected = len(layers) - self.spec["lora_start"]
        else:
            self.injected = inject_lora(self.backbone, self.spec, r=r, alpha=2.0 * r, dropout=0.1)
        self.pool_layers = self.spec["pool_layers"]
        hidden = self.backbone.config.hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(len(self.pool_layers), dtype=torch.float32))
        self.dropout = nn.Dropout(0.15)
        head_in = hidden * 2 if pool_mode == "mean_std" else hidden
        self.head = nn.Linear(head_in, 3, dtype=torch.float32)
        self.edit_head = nn.Linear(head_in, 1, dtype=torch.float32) if self.spec.get("v3_recipe", False) else None

    def forward(self, input_ids, attention_mask, return_edit: bool = False):
        fwd = {"input_ids": input_ids, "attention_mask": attention_mask, "output_hidden_states": True}
        if self.spec["arch"] == "decoder":
            fwd["use_cache"] = False
        states = self.backbone(**fwd).hidden_states
        mask = attention_mask.unsqueeze(-1).float()
        if self.spec["arch"] in ("xlmr", "eurobert") and mask.size(1) > 2:
            pos_mask = mask.clone()
            pos_mask[:, 0, :] = 0.0
        else:
            pos_mask = mask
        valid = pos_mask.sum(1).clamp_min(1.0)

        w = torch.softmax(self.layer_weights, dim=0)
        pooled = 0.0
        for i, layer_idx in enumerate(self.pool_layers):
            h = states[layer_idx].float()
            mean = (h * pos_mask).sum(1) / valid
            if self.pool_mode == "mean_std":
                var = ((h - mean[:, None, :]).square() * pos_mask).sum(1) / valid
                std = (var + 1e-6).sqrt()
                feat = torch.cat([F.normalize(mean, p=2, dim=-1), F.normalize(std, p=2, dim=-1)], dim=-1)
            else:
                feat = F.normalize(mean, p=2, dim=-1)
            pooled = pooled + w[i] * feat
        feat = self.dropout(pooled)
        logits = self.head(feat)
        if return_edit and self.edit_head is not None:
            return logits, torch.sigmoid(self.edit_head(feat)).squeeze(-1)
        return logits

    def trainable_state_dict(self):
        return {k: p.detach().cpu() for k, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state):
        _, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected checkpoint keys: {unexpected}")


def load_tokenizer(backbone_name: str, model_path: str | Path | None = None):
    spec = BACKBONE_SPECS[backbone_name]
    src = str(model_path) if model_path is not None else spec["hf_id"]
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=spec.get("trust_remote_code", False))
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def encode_window(tok, text: str, max_tokens: int, rel_pos: float, spec: dict, crop_limit: int = 0) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    arch = spec["arch"]
    special = 2 if arch in ("xlmr", "eurobert") else 0
    limit = (crop_limit if crop_limit > 0 else max_tokens) - special
    limit = max(32, min(limit, max_tokens - special))
    if len(ids) > limit:
        start = int(rel_pos * (len(ids) - limit))
        ids = ids[start:start + limit]
    if arch == "xlmr":
        return [tok.cls_token_id, *ids, tok.sep_token_id]
    if arch == "eurobert":
        bos = tok.bos_token_id if tok.bos_token_id is not None else 128000
        eos = tok.eos_token_id if tok.eos_token_id is not None else 128001
        return [bos, *ids, eos]
    return ids if ids else [tok.eos_token_id]


def collate_ids(seqs, pad_id: int, max_tokens: int, fixed_len: bool = False):
    width = max_tokens if fixed_len else max(len(s) for s in seqs)
    arr = np.full((len(seqs), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return torch.from_numpy(arr).cuda(non_blocking=True), torch.from_numpy(mask).cuda(non_blocking=True)


@torch.inference_mode()
def score_texts_multiwin(
    model: CrossLingualLoRAModel,
    tok,
    texts: list[str],
    backbone_name: str,
    max_windows: int = 4,
    fixed_batch: bool = False,
) -> np.ndarray:
    """Deterministic single-document multi-window inference (1 to 4 windows per text)."""
    model.eval()
    spec = BACKBONE_SPECS[backbone_name]
    arch = spec["arch"]
    max_tokens = spec["max_tokens"]
    batch_size = spec["eval_batch"]
    pad_id = tok.pad_token_id
    special = 2 if arch in ("xlmr", "eurobert") else 0
    limit = max_tokens - special

    if arch == "xlmr":
        bos, eos = tok.cls_token_id, tok.sep_token_id
        wrap = lambda c: [bos, *c, eos]
        dummy = [bos, eos]
    elif arch == "eurobert":
        bos = tok.bos_token_id if tok.bos_token_id is not None else 128000
        eos = tok.eos_token_id if tok.eos_token_id is not None else 128001
        wrap = lambda c: [bos, *c, eos]
        dummy = [bos, eos]
    else:
        eos = tok.eos_token_id
        wrap = lambda c: c if c else [eos]
        dummy = [eos]

    windows = []
    for row, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False)
        n = len(ids)
        windows.append((row, wrap(ids[:limit])))
        if n > limit and max_windows >= 2:
            if max_windows >= 4 and n > 3 * limit:
                s1 = (n - limit) // 3
                s2 = (2 * (n - limit)) // 3
                windows.append((row, wrap(ids[s1:s1 + limit])))
                windows.append((row, wrap(ids[s2:s2 + limit])))
            elif max_windows >= 3 and n > 2 * limit:
                mid = (n - limit) // 2
                windows.append((row, wrap(ids[mid:mid + limit])))
            windows.append((row, wrap(ids[-limit:])))

    totals = np.zeros((len(texts), 3), dtype=np.float64)
    counts = np.zeros(len(texts), dtype=np.int32)
    for start in range(0, len(windows), batch_size):
        chunk = windows[start:start + batch_size]
        rows, seqs = zip(*chunk)
        seqs = list(seqs)
        real_n = len(seqs)
        if fixed_batch and real_n < batch_size:
            seqs.extend([dummy] * (batch_size - real_n))
        input_ids, attn_mask = collate_ids(seqs, pad_id, max_tokens, fixed_len=fixed_batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids, attn_mask, return_edit=False).float()[:real_n].cpu().numpy()
        np.add.at(totals, list(rows), out)
        np.add.at(counts, list(rows), 1)
    return (totals / counts[:, None]).astype(np.float32)
