import argparse
import gc
import os
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from accelerate import Accelerator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

from .config import TrainConfig
from .data import ArenaDataset, collate_fn, load_data
from .model import load_model
from .trainer import train_fold
from .utils import seed_everything, get_logger, setup_file_logging

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Gemma-3-12B LoRA Training")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4",
                        help="Comma-separated fold indices to train")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Override data path")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override per-device batch size")
    parser.add_argument("--max_length", type=int, default=None,
                        help="Override max sequence length")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--external_data_path", type=str, default=None,
                        help="Path to external arena data CSV")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig()

    if args.data_path:
        cfg.data_path = args.data_path
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.max_length:
        cfg.max_length = args.max_length
    if args.epochs:
        cfg.epochs = args.epochs
    if args.lr:
        cfg.learning_rate = args.lr
    if args.external_data_path:
        cfg.external_data_path = args.external_data_path

    seed_everything(cfg.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
    )

    folds_to_train = [int(f) for f in args.folds.split(",")]

    if accelerator.is_main_process:
        logger.info(f"Config: {cfg}")
        logger.info(f"Training folds: {folds_to_train}")
        os.makedirs(cfg.output_dir, exist_ok=True)
        setup_file_logging(os.path.join(cfg.output_dir, "train.log"))

    df = load_data(cfg.data_path, external_data_path=cfg.external_data_path)

    original_df = df[~df["is_external"]].reset_index(drop=True)
    external_df = df[df["is_external"]].reset_index(drop=True) if "is_external" in df.columns else pd.DataFrame()

    if accelerator.is_main_process:
        logger.info(f"Original data: {len(original_df)}, External data: {len(external_df)}")
        logger.info(f"Label distribution:\n{original_df['label'].value_counts()}")

    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    oof_preds = np.zeros((len(original_df), 3))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(original_df, original_df["label"])):
        if fold not in folds_to_train:
            continue

        if accelerator.is_main_process:
            logger.info(f"\n{'='*60}")
            logger.info(f"FOLD {fold}")
            logger.info(f"{'='*60}")

        train_df = original_df.iloc[train_idx]
        val_df = original_df.iloc[val_idx]

        if len(external_df) > 0:
            train_df = pd.concat([train_df, external_df], ignore_index=True)
            if accelerator.is_main_process:
                logger.info(f"  Train: {len(train_df)} ({len(external_df)} external) | Val: {len(val_df)}")

        model, tokenizer = load_model(cfg, local_rank=accelerator.local_process_index)

        train_ds = ArenaDataset(train_df, tokenizer, cfg, is_train=True)
        val_ds = ArenaDataset(val_df, tokenizer, cfg, is_train=False)

        pad_collate = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            collate_fn=pad_collate, num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory, persistent_workers=True,
            prefetch_factor=cfg.prefetch_factor,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            collate_fn=pad_collate, num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory, persistent_workers=True,
            prefetch_factor=cfg.prefetch_factor,
        )

        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        total_steps = len(train_loader) * cfg.epochs // cfg.gradient_accumulation_steps
        warmup_steps = int(total_steps * cfg.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, val_loader, scheduler
        )

        preds, score = train_fold(
            model, tokenizer, train_loader, val_loader,
            optimizer, scheduler, accelerator, cfg, fold, len(val_df),
        )

        if accelerator.is_main_process and preds is not None:
            oof_preds[val_idx] = preds
            fold_scores.append(score)

        accelerator.free_memory()
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    if accelerator.is_main_process:
        if fold_scores:
            overall_score = log_loss(
                original_df["label"].values, oof_preds, labels=[0, 1, 2]
            )
            logger.info(f"\n{'='*60}")
            logger.info(f"Fold scores: {fold_scores}")
            logger.info(f"Overall CV Log Loss: {overall_score:.4f}")
            logger.info(f"{'='*60}")

            np.save(os.path.join(cfg.output_dir, "oof_predictions.npy"), oof_preds)


if __name__ == "__main__":
    main()
