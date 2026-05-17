import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss
from accelerate import Accelerator
from torch.utils.tensorboard import SummaryWriter

from .utils import get_logger

logger = get_logger(__name__)


def _gpu_mem_str():
    if not torch.cuda.is_available():
        return ""
    idx = torch.cuda.current_device()
    used = torch.cuda.memory_reserved(idx) / 1024 ** 3
    total = torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3
    return f"GPU[{idx}] {used:.1f}/{total:.0f}GB"


def train_one_epoch(model, dataloader, optimizer, scheduler, accelerator: Accelerator,
                    cfg, writer: SummaryWriter, global_step: int, fold: int):
    model.train()
    window_loss = 0.0
    window_steps = 0
    t0 = time.time()
    total_tokens = 0

    for step, batch in enumerate(dataloader):
        with accelerator.accumulate(model):
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)(logits, batch["target"])
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        window_loss += loss.item()
        window_steps += 1
        global_step += 1
        total_tokens += batch["attention_mask"].sum().item()

        if accelerator.is_main_process and (step + 1) % cfg.log_steps == 0:
            avg_loss = window_loss / window_steps
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - t0
            tok_per_sec = total_tokens / elapsed
            remaining = (len(dataloader) - step - 1) * elapsed / (step + 1)
            logger.info(
                f"Step {step+1}/{len(dataloader)} | Loss: {avg_loss:.4f} | LR: {lr:.2e} "
                f"| {tok_per_sec:.0f} tok/s | ETA: {remaining/60:.1f}min | {_gpu_mem_str()}"
            )
            writer.add_scalar(f"fold{fold}/train/loss", avg_loss, global_step)
            writer.add_scalar(f"fold{fold}/train/lr", lr, global_step)
            writer.add_scalar(f"fold{fold}/train/tok_per_sec", tok_per_sec, global_step)
            window_loss = 0.0
            window_steps = 0

    epoch_loss = window_loss / max(window_steps, 1) if window_steps > 0 else 0.0
    return epoch_loss, global_step


@torch.no_grad()
def validate(model, dataloader, accelerator: Accelerator, num_samples: int):
    model.eval()
    all_preds = []
    all_targets = []

    for batch in dataloader:
        logits = model(batch["input_ids"], batch["attention_mask"])
        preds = torch.softmax(logits.float(), dim=-1)

        gathered_preds = accelerator.gather(preds)
        gathered_targets = accelerator.gather(batch["target"].float())

        all_preds.append(gathered_preds.cpu().numpy())
        all_targets.append(gathered_targets.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)[:num_samples]
    all_targets = np.concatenate(all_targets, axis=0)[:num_samples]

    true_labels = all_targets.argmax(axis=1)
    score = log_loss(true_labels, all_preds, labels=[0, 1, 2])
    return score, all_preds


def train_fold(model, tokenizer, train_loader, val_loader, optimizer, scheduler,
               accelerator: Accelerator, cfg, fold: int, num_val_samples: int):
    best_score = float("inf")
    best_preds = None
    global_step = 0
    patience = getattr(cfg, "patience", 2)
    no_improve_count = 0

    writer = None
    if accelerator.is_main_process:
        tb_dir = os.path.join(cfg.tensorboard_dir, f"fold{fold}")
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_dir)

    for epoch in range(cfg.epochs):
        if accelerator.is_main_process:
            logger.info(f"Fold {fold} | Epoch {epoch+1}/{cfg.epochs}")

        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, accelerator,
            cfg, writer, global_step, fold,
        )
        val_score, val_preds = validate(model, val_loader, accelerator, num_val_samples)

        if accelerator.is_main_process:
            logger.info(f"  Train Loss: {train_loss:.4f} | Val Log Loss: {val_score:.4f}")
            writer.add_scalar(f"fold{fold}/val/log_loss", val_score, epoch)

            if val_score < best_score:
                best_score = val_score
                best_preds = val_preds.copy()
                no_improve_count = 0

                adapter_path = os.path.join(cfg.output_dir, f"fold_{fold}")
                os.makedirs(adapter_path, exist_ok=True)

                unwrapped = accelerator.unwrap_model(model)
                unwrapped.base_model.save_pretrained(adapter_path)
                torch.save(
                    unwrapped.classifier.state_dict(),
                    os.path.join(adapter_path, "classifier.pt"),
                )
                logger.info(f"  -> Saved best model (log loss: {best_score:.4f})")
            else:
                no_improve_count += 1
                logger.info(f"  -> No improvement ({no_improve_count}/{patience})")
                if no_improve_count >= patience:
                    logger.info(f"  -> Early stopping at epoch {epoch+1}")
                    break

    if writer is not None:
        writer.close()

    return best_preds, best_score
