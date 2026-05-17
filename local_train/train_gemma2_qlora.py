"""
Gemma-2-9b-4bit QLoRA Fine-tuning
"""
import os
import gc
import math
import time
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import (
    BitsAndBytesConfig,
    Gemma2ForSequenceClassification,
    GemmaTokenizerFast,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from sklearn.metrics import log_loss, accuracy_score

from .config import TrainConfig
from .utils import seed_everything, get_logger, setup_file_logging

logger = get_logger(__name__)


class LoggingCallback(TrainerCallback):

    def __init__(self):
        self.global_step = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or "loss" not in logs:
            return
        optimizer = kwargs.get("optimizer", None)
        if optimizer is not None:
            lr = max(pg["lr"] for pg in optimizer.param_groups)
        else:
            lr = logs.get("learning_rate", args.learning_rate)
        grad_norm = logs.get("grad_norm", None)

        total = state.max_steps
        elapsed = time.time() - self.start_time if hasattr(self, "start_time") else 0
        if self.global_step > 0 and elapsed > 0:
            eta_min = (total - self.global_step) / (self.global_step / elapsed) / 60
        else:
            eta_min = 0

        parts = [f"Step {self.global_step}/{total}", f"LR: {lr:.2e}"]
        for key in ["loss", "ce_loss", "ranking_loss", "tie_sym_loss"]:
            if key in logs:
                parts.append(f"{key}: {logs[key]:.4f}")
        if grad_norm is not None:
            parts.append(f"GradNorm: {grad_norm:.4f}")
        parts.append(f"ETA: {eta_min:.1f}min")
        logger.info(" | ".join(parts))

    def on_step_end(self, args, state, control, **kwargs):
        self.global_step = state.global_step
        if not hasattr(self, "start_time"):
            self.start_time = time.time()

    def on_train_begin(self, args, state, control, **kwargs):
        self.global_step = 0
        self.start_time = time.time()


class CustomTokenizer:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, cfg: TrainConfig, augment: bool = False) -> None:
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.augment = augment

    def __call__(self, batch: dict) -> dict:
        prompt = [self.cfg.prompt_prefix + self.process_text(t) for t in batch["prompt"]]
        response_a = [self.cfg.response_a_prefix + self.process_text(t) for t in batch["response_a"]]
        response_b = [self.cfg.response_b_prefix + self.process_text(t) for t in batch["response_b"]]

        if self.augment:
            # swap response_a and response_b
            texts = [p + r_b + r_a for p, r_a, r_b in zip(prompt, response_a, response_b)]
        else:
            texts = [p + r_a + r_b for p, r_a, r_b in zip(prompt, response_a, response_b)]

        tokenized = self.tokenizer(texts, max_length=self.cfg.max_length, truncation=True)

        labels = []
        for a_win, b_win in zip(batch["winner_model_a"], batch["winner_model_b"]):
            if self.augment:
                # flip label: a_win <-> b_win, tie stays
                if b_win:
                    label = 0
                elif a_win:
                    label = 1
                else:
                    label = 2
            else:
                if a_win:
                    label = 0
                elif b_win:
                    label = 1
                else:
                    label = 2
            labels.append(label)
        return {**tokenized, "labels": labels}

    @staticmethod
    def process_text(text: str) -> str:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return " ".join(eval(text, {"null": ""}))
        except Exception:
            return str(text)


class DifferentialLRTrainer(Trainer):
    """Trainer with LLRD for LoRA layers and optional pairwise ranking loss."""

    def __init__(self, classifier_lr: float, cfg: TrainConfig, **kwargs):
        super().__init__(**kwargs)
        self.classifier_lr = classifier_lr
        self.cfg = cfg
        self._loss_accum = {}
        self._loss_count = 0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        ce_loss = F.cross_entropy(logits, labels, label_smoothing=self.args.label_smoothing_factor)
        loss = ce_loss

        ranking_loss = torch.tensor(0.0, device=logits.device)
        tie_sym_loss = torch.tensor(0.0, device=logits.device)

        if self.cfg.ranking_loss_enable:
            score_a = logits[:, 0]
            score_b = logits[:, 1]
            non_tie_mask = labels != 2
            if non_tie_mask.sum() > 0:
                target = torch.where(labels[non_tie_mask] == 0,
                                     torch.ones(non_tie_mask.sum(), device=logits.device),
                                     -torch.ones(non_tie_mask.sum(), device=logits.device))
                ranking_loss = F.margin_ranking_loss(
                    score_a[non_tie_mask], score_b[non_tie_mask], target,
                    margin=self.cfg.ranking_loss_margin,
                )
                loss = (1 - self.cfg.ranking_loss_alpha) * loss + self.cfg.ranking_loss_alpha * ranking_loss

        if self.cfg.tie_sym_loss_enable:
            tie_mask = labels == 2
            if tie_mask.sum() > 0:
                tie_logits = logits[tie_mask]
                swapped = tie_logits[:, [1, 0, 2]]
                log_p = F.log_softmax(tie_logits, dim=-1)
                log_q = F.log_softmax(swapped, dim=-1)
                tie_sym_loss = 0.5 * (
                    F.kl_div(log_p, log_q.exp(), reduction="batchmean") +
                    F.kl_div(log_q, log_p.exp(), reduction="batchmean")
                )
                loss = loss + self.cfg.tie_sym_loss_alpha * tie_sym_loss

        # Accumulate individual losses for logging
        self._loss_count += 1
        for k, v in [("ce_loss", ce_loss), ("ranking_loss", ranking_loss), ("tie_sym_loss", tie_sym_loss)]:
            val = v.detach().item()
            self._loss_accum[k] = self._loss_accum.get(k, 0.0) + val

        if return_outputs:
            return loss, outputs
        return loss

    def log(self, logs: dict, **kwargs):
        if self._loss_count > 0 and "loss" in logs:
            for k, v in self._loss_accum.items():
                logs[k] = v / self._loss_count
            self._loss_accum = {}
            self._loss_count = 0
        super().log(logs, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        # Classifier head params — always use classifier_lr
        classifier_decay, classifier_no_decay = [], []
        # LoRA params grouped by layer index for LLRD
        # layer_params[i] = {"decay": [...], "no_decay": [...]}
        layer_params: dict = {}
        other_decay, other_no_decay = [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_classifier = "score" in name or "classifier" in name
            is_no_decay = "bias" in name or "norm" in name or "layernorm" in name

            if is_classifier:
                (classifier_no_decay if is_no_decay else classifier_decay).append(param)
                continue

            # Extract layer index from names like "...layers.17..."
            layer_idx = None
            if self.cfg.llrd_enable:
                for part in name.split("."):
                    if part.isdigit():
                        layer_idx = int(part)
                        break

            if layer_idx is not None:
                bucket = layer_params.setdefault(layer_idx, {"decay": [], "no_decay": []})
                bucket["no_decay" if is_no_decay else "decay"].append(param)
            else:
                (other_no_decay if is_no_decay else other_decay).append(param)

        optimizer_grouped_parameters = []

        if self.cfg.llrd_enable and layer_params:
            num_layers = self.cfg.num_layers
            for layer_idx, bucket in layer_params.items():
                # Top layer (num_layers-1) gets base lr; lower layers decay by rate^(distance from top)
                depth = num_layers - 1 - layer_idx
                layer_lr = self.args.learning_rate * (self.cfg.llrd_decay_rate ** depth)
                if bucket["decay"]:
                    optimizer_grouped_parameters.append(
                        {"params": bucket["decay"], "lr": layer_lr, "weight_decay": self.args.weight_decay}
                    )
                if bucket["no_decay"]:
                    optimizer_grouped_parameters.append(
                        {"params": bucket["no_decay"], "lr": layer_lr, "weight_decay": 0.0}
                    )
        else:
            if other_decay:
                optimizer_grouped_parameters.append(
                    {"params": other_decay, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay}
                )
            if other_no_decay:
                optimizer_grouped_parameters.append(
                    {"params": other_no_decay, "lr": self.args.learning_rate, "weight_decay": 0.0}
                )

        # Non-layer LoRA params (embeddings, etc.) at base lr
        if self.cfg.llrd_enable:
            if other_decay:
                optimizer_grouped_parameters.append(
                    {"params": other_decay, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay}
                )
            if other_no_decay:
                optimizer_grouped_parameters.append(
                    {"params": other_no_decay, "lr": self.args.learning_rate, "weight_decay": 0.0}
                )

        if classifier_decay:
            optimizer_grouped_parameters.append(
                {"params": classifier_decay, "lr": self.classifier_lr, "weight_decay": self.args.weight_decay}
            )
        if classifier_no_decay:
            optimizer_grouped_parameters.append(
                {"params": classifier_no_decay, "lr": self.classifier_lr, "weight_decay": 0.0}
            )

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if self.lr_scheduler is not None:
            return self.lr_scheduler
        if optimizer is None:
            optimizer = self.optimizer

        warmup_end = self.cfg.warmup_ratio
        hold_end = warmup_end + self.cfg.hold_ratio

        def lr_lambda(current_step: int):
            progress = current_step / max(num_training_steps, 1)
            if progress < warmup_end:
                return max(1.0 / max(num_training_steps * warmup_end, 1.0),
                           progress / max(warmup_end, 1e-8))
            elif progress < hold_end:
                return 1.0
            else:
                decay_progress = (progress - hold_end) / max(1.0 - hold_end, 1e-8)
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * decay_progress)))

        self.lr_scheduler = LambdaLR(optimizer, lr_lambda)
        return self.lr_scheduler

def load_data(cfg: TrainConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_path, engine='python', on_bad_lines='skip', header=None)
    df.columns = ['id', 'model_a', 'model_b', 'prompt', 'response_a', 'response_b',
                  'winner_model_a', 'winner_model_b', 'winner_tie']

    if "label" in df.columns:
        pass
    elif "winner" in df.columns:
        label_map = {"model_a": 0, "model_b": 1, "tie": 2}
        df["label"] = df["winner"].map(label_map)
    elif "winner_model_a" in df.columns:
        df["label"] = df[["winner_model_a", "winner_model_b", "winner_tie"]].values.argmax(axis=1)

    df["is_external"] = False

    if cfg.external_data_path and os.path.exists(cfg.external_data_path):
        ext_df = pd.read_csv(cfg.external_data_path, engine='python')
        logger.info(f"Loaded {len(ext_df)} external samples from {cfg.external_data_path}")

        if "label" in ext_df.columns:
            ext_df["winner_model_a"] = (ext_df["label"] == 0).astype(int)
            ext_df["winner_model_b"] = (ext_df["label"] == 1).astype(int)
            ext_df["winner_tie"] = (ext_df["label"] == 2).astype(int)

        ext_df["is_external"] = True
        df = pd.concat([
            df[["prompt", "response_a", "response_b", "winner_model_a", "winner_model_b", "winner_tie", "is_external", "label"]],
            ext_df[["prompt", "response_a", "response_b", "winner_model_a", "winner_model_b", "winner_tie", "is_external", "label"]]
        ], ignore_index=True)
        logger.info(f"Total samples after merge: {len(df)}")

    return df


def compute_metrics(eval_preds) -> dict:
    preds = eval_preds.predictions
    labels = eval_preds.label_ids
    probs = torch.from_numpy(preds).float().softmax(-1).numpy()
    loss = log_loss(y_true=labels, y_pred=probs, labels=[0, 1, 2])
    acc = accuracy_score(y_true=labels, y_pred=preds.argmax(-1))
    return {"acc": acc, "log_loss": loss}


def train(cfg: TrainConfig, df: pd.DataFrame):
    from datasets import Dataset, concatenate_datasets
    from peft import PeftModel
    from sklearn.model_selection import train_test_split

    # Split: stratified random split by eval_ratio
    train_df, eval_df = train_test_split(
        df, test_size=cfg.eval_ratio, random_state=cfg.seed, stratify=df["label"]
    )
    train_df = train_df.reset_index(drop=True)
    eval_df = eval_df.reset_index(drop=True)

    tokenizer = GemmaTokenizerFast.from_pretrained(cfg.model_path)
    tokenizer.add_eos_token = True
    tokenizer.padding_side = "right"

    train_ds_raw = Dataset.from_pandas(train_df)
    encode_normal = CustomTokenizer(tokenizer, cfg, augment=False)
    train_ds = train_ds_raw.map(encode_normal, batched=True, remove_columns=list(train_ds_raw.column_names))

    if cfg.swap_augmentation:
        encode_swap = CustomTokenizer(tokenizer, cfg, augment=True)
        train_ds_swap = train_ds_raw.map(encode_swap, batched=True, remove_columns=list(train_ds_raw.column_names))
        train_ds = concatenate_datasets([train_ds, train_ds_swap]).shuffle(seed=cfg.seed)
        logger.info(f"Swap augmentation: {len(train_ds_raw)} -> {len(train_ds)} samples")

    eval_ds_raw = Dataset.from_pandas(eval_df)
    encode_eval = CustomTokenizer(tokenizer, cfg, augment=False)
    eval_ds = eval_ds_raw.map(encode_eval, batched=True, remove_columns=list(eval_ds_raw.column_names))

    logger.info(f"Train: {len(train_ds)}, Eval: {len(eval_ds)}")
    logger.info(f"Loading model from {cfg.model_path}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )

    resume_from_checkpoint = None
    if cfg.checkpoint_dir and os.path.exists(cfg.checkpoint_dir):
        resume_from_checkpoint = cfg.checkpoint_dir
        logger.info(f"Resume from checkpoint: {resume_from_checkpoint}")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model = Gemma2ForSequenceClassification.from_pretrained(
        cfg.model_path,
        num_labels=cfg.num_labels,
        torch_dtype=torch.float16,
        quantization_config=bnb_config,
        device_map={"": local_rank},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    adapter_path = None
    if cfg.resume_adapter_dir and os.path.exists(cfg.resume_adapter_dir):
        adapter_path = cfg.resume_adapter_dir

    if adapter_path:
        logger.info(f"Loading adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.lora_target_modules,
            layers_to_transform=[i for i in range(cfg.num_layers) if i >= cfg.freeze_layers],
            lora_dropout=cfg.lora_dropout,
            bias=cfg.lora_bias,
            task_type=TaskType.SEQ_CLS,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        overwrite_output_dir=resume_from_checkpoint is None,
        report_to=cfg.report_to,
        logging_dir=cfg.tensorboard_dir,
        num_train_epochs=cfg.n_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        per_device_eval_batch_size=cfg.batch_size * cfg.eval_batch_size_multiplier,
        logging_steps=cfg.log_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_save_steps,
        save_strategy="steps",
        save_steps=cfg.eval_save_steps,
        optim=cfg.optim_type,
        lr_scheduler_type="constant",
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        learning_rate=cfg.learning_rate,
        warmup_steps=0,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        label_smoothing_factor=cfg.label_smoothing,
        dataloader_num_workers=cfg.num_workers,
        dataloader_pin_memory=cfg.pin_memory,
        dataloader_prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        ddp_find_unused_parameters=cfg.ddp_find_unused_parameters,
        gradient_checkpointing=cfg.use_gradient_checkpointing,
    )

    trainer = DifferentialLRTrainer(
        classifier_lr=cfg.classifier_lr,
        cfg=cfg,
        args=training_args,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    trainer.add_callback(LoggingCallback())

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = time.time() - t0

    logger.info(f"Training completed in {elapsed:.1f}s, train_loss={result.training_loss:.4f}")

    eval_result = trainer.evaluate()
    logger.info(f"Eval: {eval_result}")

    model.save_pretrained(cfg.output_dir)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    return eval_result["eval_log_loss"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--external_data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--n_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--freeze_layers", type=int, default=None)
    parser.add_argument("--eval_save_steps", type=int, default=None)
    parser.add_argument("--eval_ratio", type=float, default=None)
    parser.add_argument("--resume_adapter_dir", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig()

    for key in ["data_path", "external_data_path", "output_dir", "max_length",
                "batch_size", "n_epochs", "learning_rate", "lora_r", "lora_alpha",
                "freeze_layers", "eval_save_steps", "eval_ratio",
                "resume_adapter_dir", "checkpoint_dir"]:
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)

    seed_everything(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    setup_file_logging(os.path.join(cfg.output_dir, "train.log"))

    logger.info(f"Config: {cfg}")

    df = load_data(cfg)
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")

    score = train(cfg, df)
    logger.info(f"Final eval log_loss: {score:.4f}")


if __name__ == "__main__":
    main()
