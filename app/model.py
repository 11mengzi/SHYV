import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, PretrainedConfig


def _transformers_major():
    try:
        import transformers
        return int(str(transformers.__version__).split(".")[0])
    except (ImportError, AttributeError, ValueError):
        return 4


# Transformers 5.x expects `_tied_weights_keys` as a {target: source} mapping of
# regexes; 4.x expects a list of target regexes. Declaring the wrong shape makes
# `post_init()` raise AttributeError before the model can even be constructed.
_TIED_WEIGHTS_KEYS = ({"lm_head.weight": "embed_tokens.weight"}
                      if _transformers_major() >= 5 else ["lm_head.weight"])


class AnimaConfig(PretrainedConfig):
    model_type = "nano_anima"

    def __init__(self, vocab_size=16000, hidden_size=896, num_hidden_layers=22,
                 num_attention_heads=16, num_key_value_heads=4, intermediate_size=2368,
                 max_position_embeddings=4096, rms_norm_eps=1e-5, rope_theta=10000.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.architecture_id = kwargs.pop("architecture_id", "shyv_0.2b_v2")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.use_native_gqa = bool(kwargs.pop("use_native_gqa", True))
        # The input embedding and LM head intentionally share weights.
        self.tie_word_embeddings = True
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size 必须能被 num_attention_heads 整除")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads 必须能被 num_key_value_heads 整除")
        head_dim = hidden_size // num_attention_heads
        if head_dim % 2:
            raise ValueError("RoPE 要求每个注意力头的 head_dim 为偶数")
        if max_position_embeddings < 2:
            raise ValueError("max_position_embeddings 必须至少为 2")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32.to(x_dtype) * self.weight.to(x_dtype))


def precompute_rope_params(head_dim, max_seq_len, theta, device, dtype=torch.float32):
    # Frequencies and the resulting table stay in FP32: apply_rotary_emb casts
    # per call anyway, so storing a BF16/FP16 table only throws precision away
    # (visible as drift at long positions).
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_rotary_emb(x, cos, sin, position_offset=0):
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    seq_len = x.shape[-2]
    cos = cos[position_offset:position_offset + seq_len].to(dtype=x.dtype)[None, None, :, :]
    sin = sin[position_offset:position_offset + seq_len].to(dtype=x.dtype)[None, None, :, :]
    return x * cos + rotated * sin


_GQA_PROBE = {}
_GQA_FALLBACK_WARNED = {"done": False}


def native_gqa_supported():
    """True when F.scaled_dot_product_attention accepts enable_gqa (PyTorch >= 2.5).

    The check is cached because it is called from the training entry point and
    from every attention layer.
    """
    if "ok" in _GQA_PROBE:
        return _GQA_PROBE["ok"]
    try:
        q = torch.zeros(1, 2, 1, 8)
        k = torch.zeros(1, 1, 1, 8)
        v = torch.zeros(1, 1, 1, 8)
        F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        _GQA_PROBE["ok"] = True
    except TypeError:
        _GQA_PROBE["ok"] = False
    except Exception:
        # A backend-specific failure is not a missing-argument problem; keep the
        # conservative "unsupported" answer so callers do not over-promise.
        _GQA_PROBE["ok"] = False
    return _GQA_PROBE["ok"]


def _warn_gqa_fallback(groups):
    if _GQA_FALLBACK_WARNED["done"]:
        return
    _GQA_FALLBACK_WARNED["done"] = True
    print(f"警告：SDPA 不支持 enable_gqa，GQA 回退为 repeat_interleave"
          f"（KV 显存与注意力计算量约放大 {groups} 倍）。升级到 PyTorch >= 2.5 可恢复。",
          flush=True)


class StaticKVCache:
    """Preallocated inference cache; avoids concatenating the full KV history per token."""
    def __init__(self, config, batch_size, max_length, device, dtype):
        self.max_length = int(max_length)
        self.length = 0
        head_dim = config.hidden_size // config.num_attention_heads
        shape = (int(batch_size), config.num_key_value_heads, self.max_length, head_dim)
        self.key_cache = [torch.empty(shape, device=device, dtype=dtype)
                          for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.empty(shape, device=device, dtype=dtype)
                            for _ in range(config.num_hidden_layers)]

    def update(self, layer_idx, key, value, start):
        end = start + key.shape[-2]
        if end > self.max_length:
            raise ValueError("静态 KV cache 容量不足")
        self.key_cache[layer_idx][:, :, start:end, :].copy_(key)
        self.value_cache[layer_idx][:, :, start:end, :].copy_(value)
        return (self.key_cache[layer_idx][:, :, :end, :],
                self.value_cache[layer_idx][:, :, :end, :])


class GroupedQueryAttention(nn.Module):
    """GQA with SDPA; optional KV cache for autoregressive decoding."""
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.use_native_gqa = getattr(config, "use_native_gqa", True)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _sdpa(self, q, k, v, *, is_causal=False, attn_mask=None):
        """Use native GQA when supported; retain a portable repeat fallback."""
        if self.num_kv_groups > 1 and getattr(self, "use_native_gqa", True):
            if native_gqa_supported():
                try:
                    return F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                        enable_gqa=True,
                    )
                except (RuntimeError, TypeError):
                    # Some backends expose the argument but reject it at
                    # dispatch time. Latch it off so we do not pay the retry,
                    # and say so once instead of silently repeating KV heads.
                    _GQA_PROBE["ok"] = False
                    _warn_gqa_fallback(self.num_kv_groups)
            else:
                _warn_gqa_fallback(self.num_kv_groups)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal
        )

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False,
                static_cache=None, layer_idx=None):
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        past_len = static_cache.length if static_cache is not None else (0 if past_key_value is None else past_key_value[0].shape[-2])
        q = apply_rotary_emb(q, cos, sin, past_len)
        k = apply_rotary_emb(k, cos, sin, past_len)
        if static_cache is not None:
            k, v = static_cache.update(layer_idx, k, v, past_len)
            present = None
        else:
            if past_key_value is not None:
                k = torch.cat((past_key_value[0], k), dim=-2)
                v = torch.cat((past_key_value[1], v), dim=-2)
            present = (k, v) if use_cache else None

        # With a cached prefix, a multi-token suffix needs an explicit offset
        # causal mask. Single-token decoding can attend to the entire cache.
        if past_len == 0:
            out = self._sdpa(q, k, v, is_causal=(seq_len > 1))
        elif seq_len == 1:
            out = self._sdpa(q, k, v, is_causal=False)
        else:
            key_len = k.shape[-2]
            q_pos = past_len + torch.arange(seq_len, device=x.device)
            k_pos = torch.arange(key_len, device=x.device)
            causal_mask = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            out = self._sdpa(q, k, v, attn_mask=causal_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(out), present



class SwiGLUMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False,
                static_cache=None, layer_idx=None):
        attn, present = self.self_attn(self.input_layernorm(x), cos, sin, past_key_value, use_cache,
                                       static_cache=static_cache, layer_idx=layer_idx)
        x = x + attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present


class NanoAnimaModel(PreTrainedModel):
    config_class = AnimaConfig
    base_model_prefix = "nano_anima"
    main_input_name = "input_ids"
    # Tell Transformers/safetensors that these names intentionally alias.
    _tied_weights_keys = _TIED_WEIGHTS_KEYS

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.gradient_checkpointing = False
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)
        self.post_init()
        # Residual projection scaling helps keep deep residual streams controlled at initialization.
        scale = 1.0 / math.sqrt(2.0 * config.num_hidden_layers)
        with torch.no_grad():
            for layer in self.layers:
                layer.self_attn.o_proj.weight.mul_(scale)
                layer.mlp.down_proj.weight.mul_(scale)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def set_gradient_checkpointing(self, enable=True):
        self.gradient_checkpointing = enable

    def forward(self, input_ids, past_key_values=None, use_cache=False,
                validate_cache=True, logits_to_keep=None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids 必须是 [batch, sequence] 二维张量")
        batch, seq_len = input_ids.shape
        if seq_len < 1:
            raise ValueError("输入序列不能为空")
        static_cache = isinstance(past_key_values, StaticKVCache)
        if past_key_values is not None and not static_cache and len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values 层数与模型层数不一致")
        past_len = 0
        if static_cache:
            if not use_cache:
                raise ValueError("StaticKVCache 仅支持 use_cache=True")
            if len(past_key_values.key_cache) != len(self.layers):
                raise ValueError("静态 KV cache 层数与模型层数不一致")
            if validate_cache:
                first = past_key_values.key_cache[0]
                if first.shape[0] != batch or first.device != input_ids.device:
                    raise ValueError("静态 KV cache 的 batch/device 与 input_ids 不一致")
                if first.dtype != self.embed_tokens.weight.dtype:
                    raise ValueError("静态 KV cache dtype 与模型权重不一致")
            past_len = past_key_values.length
        elif past_key_values is not None:
            if len(past_key_values) != len(self.layers):
                raise ValueError("past_key_values 层数与模型层数不一致")
            if validate_cache:
                lengths = set()
                for layer_cache in past_key_values:
                    if not isinstance(layer_cache, (tuple, list)) or len(layer_cache) != 2:
                        raise ValueError("每层 KV cache 必须是 (key, value) 二元组")
                    key, value = layer_cache
                    if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
                        raise ValueError("KV cache 的 key/value 必须是形状一致的四维张量")
                    if key.shape[1] != self.config.num_key_value_heads or key.shape[-1] != self.config.hidden_size // self.config.num_attention_heads:
                        raise ValueError("KV cache 的头数或 head_dim 与模型配置不一致")
                    if key.device != input_ids.device or value.device != input_ids.device:
                        raise ValueError("KV cache 与 input_ids 必须位于同一设备")
                    lengths.add(key.shape[-2])
                if len(lengths) != 1:
                    raise ValueError("各层 KV cache 的序列长度必须一致")
                past_len = lengths.pop()
            else:
                first = past_key_values[0]
                if not isinstance(first, (tuple, list)) or len(first) != 2:
                    raise ValueError("首层 KV cache 格式无效")
                past_len = first[0].shape[-2]
        if past_len + seq_len > self.config.max_position_embeddings:
            raise ValueError("输入与缓存长度超过最大上下文长度")
        # The table is rebuilt whenever the device changes, or whenever a
        # `.to(dtype=...)` cast has down-converted it: half precision is not
        # enough for long-context angles, and rebuilding costs nothing at 4096.
        if (self.cos is None or self.cos.device != input_ids.device or
                self.cos.dtype != torch.float32):
            self.cos, self.sin = precompute_rope_params(
                self.config.hidden_size // self.config.num_attention_heads,
                self.config.max_position_embeddings, self.config.rope_theta,
                input_ids.device, dtype=torch.float32,
            )
        x = self.embed_tokens(input_ids)
        presents = [] if use_cache and not static_cache else None
        for i, layer in enumerate(self.layers):
            past = None if past_key_values is None or static_cache else past_key_values[i]
            if self.gradient_checkpointing and self.training and not use_cache and past is None:
                def custom_forward(hidden, c, s, block=layer):
                    return block(hidden, c, s, None, False)[0]
                x = checkpoint(custom_forward, x, self.cos, self.sin, use_reentrant=False)
            else:
                x, present = layer(x, self.cos, self.sin, past, use_cache,
                                   static_cache=past_key_values if static_cache else None,
                                   layer_idx=i if static_cache else None)
                if use_cache and not static_cache:
                    presents.append(present)
        if static_cache:
            past_key_values.length += seq_len
        # During autoregressive inference only the final hidden state is used
        # to choose the next token. Avoid projecting every prompt position to
        # the full vocabulary (16K logits per position).
        if logits_to_keep is not None:
            keep = max(1, int(logits_to_keep))
            x = x[:, -keep:, :]
        logits = self.lm_head(self.norm(x))
        if use_cache:
            return logits, (past_key_values if static_cache else tuple(presents))
        return logits

    def create_kv_cache(self, batch_size=1, max_length=None, device=None, dtype=None):
        """Allocate a bounded static KV cache for fast autoregressive inference."""
        device = device or self.embed_tokens.weight.device
        dtype = dtype or self.embed_tokens.weight.dtype
        max_length = int(max_length or self.config.max_position_embeddings)
        if max_length < 1 or max_length > self.config.max_position_embeddings:
            raise ValueError("KV cache max_length 超出模型上下文范围")
        return StaticKVCache(self.config, batch_size, max_length, device, dtype)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value
        self.lm_head.weight = value.weight

    def get_output_embeddings(self):
        return self.lm_head
