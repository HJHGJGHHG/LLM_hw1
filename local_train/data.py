import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import get_logger

logger = get_logger(__name__)


def truncate_tokens(token_ids: list, max_len: int) -> list:
    if len(token_ids) <= max_len:
        return token_ids
    half = max_len // 2
    return token_ids[:half] + token_ids[-half:]


def format_input(tokenizer, prompt: str, response_a: str, response_b: str,
                 max_prompt_length: int, max_response_length: int,
                 max_length: int, swap: bool = False):
    if swap:
        response_a, response_b = response_b, response_a

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    resp_a_tokens = tokenizer.encode(response_a, add_special_tokens=False)
    resp_b_tokens = tokenizer.encode(response_b, add_special_tokens=False)

    prompt_tokens = truncate_tokens(prompt_tokens, max_prompt_length)
    resp_a_tokens = truncate_tokens(resp_a_tokens, max_response_length)
    resp_b_tokens = truncate_tokens(resp_b_tokens, max_response_length)

    prompt_text = tokenizer.decode(prompt_tokens, skip_special_tokens=True)
    resp_a_text = tokenizer.decode(resp_a_tokens, skip_special_tokens=True)
    resp_b_text = tokenizer.decode(resp_b_tokens, skip_special_tokens=True)

    text = (
        f"<start_of_turn>user\n{prompt_text}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"Response A:\n{resp_a_text}\n\n"
        f"Response B:\n{resp_b_text}\n\n"
        f"Which response is better?<end_of_turn>"
    )

    encoded = tokenizer(
        text=text,
        max_length=max_length,
        padding=False,
        truncation=True,
        return_tensors=None,
    )
    return encoded


class ArenaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, cfg, is_train: bool = True):
        self.is_train = is_train
        self.cfg = cfg

        df = df.reset_index(drop=True)
        n = len(df)
        logger.info(f"Pre-tokenizing {n} samples (both orderings)...")

        self.samples = []
        for i, (_, row) in enumerate(df.iterrows()):
            prompt = str(row["prompt"])
            response_a = str(row["response_a"])
            response_b = str(row["response_b"])
            label = int(row["label"])

            enc_normal = format_input(
                tokenizer, prompt, response_a, response_b,
                cfg.max_prompt_length, cfg.max_response_length, cfg.max_length, swap=False,
            )
            enc_swapped = format_input(
                tokenizer, prompt, response_a, response_b,
                cfg.max_prompt_length, cfg.max_response_length, cfg.max_length, swap=True,
            )

            self.samples.append({
                "input_ids_normal": enc_normal["input_ids"],
                "mask_normal": enc_normal["attention_mask"],
                "input_ids_swapped": enc_swapped["input_ids"],
                "mask_swapped": enc_swapped["attention_mask"],
                "label": label,
            })

            if (i + 1) % 500 == 0 or (i + 1) == n:
                logger.info(f"  tokenized {i+1}/{n}")

        logger.info("Pre-tokenization done.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        label = s["label"]

        swap = self.is_train and self.cfg.swap_augmentation and random.random() < 0.5

        if swap:
            input_ids = s["input_ids_swapped"]
            attention_mask = s["mask_swapped"]
            if label == 0:
                label = 1
            elif label == 1:
                label = 0
        else:
            input_ids = s["input_ids_normal"]
            attention_mask = s["mask_normal"]

        if self.is_train and self.cfg.label_smoothing > 0:
            smooth = self.cfg.label_smoothing
            target = np.full(3, smooth / 2)
            target[label] = 1.0 - smooth
        else:
            target = np.zeros(3)
            target[label] = 1.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target": target,
        }


def collate_fn(batch, pad_token_id: int):
    max_len = max(len(item["input_ids"]) for item in batch)

    input_ids = []
    attention_mask = []
    targets = []

    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(item["attention_mask"] + [0] * pad_len)
        targets.append(item["target"])

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "target": torch.tensor(np.array(targets), dtype=torch.float32),
    }


def load_data(data_path: str, external_data_path: str = None) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    if "winner" not in df.columns and "winner_model_a" not in df.columns and "label" not in df.columns:
        cols = ["id", "model_a", "model_b", "prompt", "response_a", "response_b",
                "winner_model_a", "winner_model_b", "winner_tie"]
        df = pd.read_csv(data_path, skiprows=1, header=None, names=cols, on_bad_lines="skip")

    if "label" in df.columns:
        pass
    elif "winner" in df.columns:
        label_map = {"model_a": 0, "model_b": 1, "tie": 2}
        df["label"] = df["winner"].map(label_map)
    elif "winner_model_a" in df.columns:
        df["label"] = df[["winner_model_a", "winner_model_b", "winner_tie"]].values.argmax(axis=1)

    df["is_external"] = False

    if external_data_path and os.path.exists(external_data_path):
        ext_df = pd.read_csv(external_data_path)
        if "label" not in ext_df.columns:
            if "winner" in ext_df.columns:
                label_map = {"model_a": 0, "model_b": 1, "tie": 2}
                ext_df["label"] = ext_df["winner"].map(label_map)
            elif "winner_model_a" in ext_df.columns:
                ext_df["label"] = ext_df[["winner_model_a", "winner_model_b", "winner_tie"]].values.argmax(axis=1)
        ext_df["is_external"] = True
        logger.info(f"Loaded {len(ext_df)} external samples from {external_data_path}")
        df = pd.concat([df, ext_df[["prompt", "response_a", "response_b", "label", "is_external"]]], ignore_index=True)
        logger.info(f"Total samples after merge: {len(df)}")

    return df

