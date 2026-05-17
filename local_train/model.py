import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .config import TrainConfig


class Gemma3Classifier(nn.Module):
    def __init__(self, base_model, hidden_size: int = 3840, num_classes: int = 3):
        super().__init__()
        self.base_model = base_model
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        mask_expanded = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        sum_hidden = (last_hidden * mask_expanded).sum(dim=1)
        token_counts = mask_expanded.sum(dim=1).clamp(min=1)
        pooled = sum_hidden / token_counts
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled.to(self.classifier.weight.dtype))
        return logits


def load_model(cfg: TrainConfig, local_rank: int = 0):
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        device_map={"": local_rank},
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    hidden_size = getattr(model.config, 'hidden_size', None) or model.config.text_config.hidden_size
    classifier_model = Gemma3Classifier(
        base_model=model,
        hidden_size=hidden_size,
        num_classes=3,
    )
    return classifier_model, tokenizer
