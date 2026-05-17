from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainConfig:
    # Model
    model_path: str = "./models/gemma-2-9b-it-4bit"
    num_labels: int = 3
    num_layers: int = 42

    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = False

    # Data
    max_length: int = 2048
    data_path: str = "./data/train.csv"
    external_data_path: Optional[str] = None
    eval_ratio: float = 0.05

    # Dataset format
    prompt_prefix: str = "<prompt>: "
    response_a_prefix: str = "\n\n<response_a>: "
    response_b_prefix: str = "\n\n<response_b>: "

    # Augmentation
    swap_augmentation: bool = True
    label_smoothing: float = 0.05

    # Dataloader
    num_workers: int = 32
    pin_memory: bool = True
    prefetch_factor: int = 32

    # Training
    batch_size: int = 4
    eval_batch_size_multiplier: int = 4
    gradient_accumulation_steps: int = 1
    n_epochs: int = 2
    learning_rate: float = 1.5e-4
    classifier_lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    fp16: bool = True
    bf16: bool = False

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj"
    ])
    freeze_layers: int = 0

    # Optimizer
    optim_type: str = "adamw_8bit"

    # LR Scheduler — warmup → hold → cosine decay (all in fraction of total steps)
    warmup_ratio: float = 0.05
    hold_ratio: float = 0.05

    # Layer-wise LR Decay
    llrd_enable: bool = True
    llrd_decay_rate: float = 0.9

    # Pairwise Ranking Loss
    ranking_loss_enable: bool = True
    ranking_loss_alpha: float = 0.3
    ranking_loss_margin: float = 0.0

    # Tie Symmetry Loss
    tie_sym_loss_enable: bool = True
    tie_sym_loss_alpha: float = 0.1

    # Logging & Save
    log_steps: int = 5
    eval_save_steps: int = 500
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])

    # Output
    output_dir: str = "./outputs"
    tensorboard_dir: str = "./outputs/tensorboard"
    checkpoint_dir: Optional[str] = None
    resume_adapter_dir: Optional[str] = None
    seed: int = 42

    # Performance
    use_gradient_checkpointing: bool = False
    ddp_find_unused_parameters: bool = False
