import torch


class ModelConfig:
    """SHYV 0.2B Core v2: balanced GQA layout for efficient attention kernels."""
    architecture_id: str = "shyv_0.2b_v2"
    vocab_size: int = 16000
    hidden_size: int = 896
    num_hidden_layers: int = 22
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    intermediate_size: int = 2368
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    use_native_gqa: bool = True

    # Conservative starting point. Start training at 2048 tokens; validate 4096 later.
    batch_size: int = 1  # conservative first-run default for rented GPU validation
    gradient_accumulation_steps: int = 16
    max_length: int = 2048
    learning_rate: float = 1.5e-4
    sft_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    eval_steps: int = 100
    save_steps: int = 100
    pretrain_epochs: int = 2
    sft_epochs: int = 3
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = False  # enable only if measured VRAM requires it
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class CompanionConfig:
    """Runtime budgets for the V0.16-era companion runtime.

    LEGACY, NOT WIRED: V0.18 removed personality rendering, reflection and
    automatic memory extraction from the default runtime, so most of these
    fields are inert. `chat.py` reads none of them. Kept because they document
    the budgets the retrieval layer was tuned against; delete together with
    `memory/encoder.py` if the companion path is abandoned for good.
    """
    max_recent_turns: int = 12
    max_memory_items: int = 5
    max_memory_chars: int = 1600
    max_session_summary_chars: int = 1400
    max_context_summary_chars: int = 1800
    reflect_on_each_user_turn: bool = True
    persist_raw_transcript: bool = False
    allow_automatic_sensitive_memory: bool = False
    allow_automatic_core_personality_mutation: bool = False
