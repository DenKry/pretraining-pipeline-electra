#!/usr/bin/env python3
"""
ELECTRA-style pretraining of mmBERT on Baltic language corpus.

Usage:
    python train.py configs/train.yaml    # тренинг на машине
    python train.py configs/debug.yaml   # локальный дебаг (20 шагов, CPU)
"""

import os
import sys

import torch
import wandb
from datasets import load_dataset
from omegaconf import OmegaConf
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
)

from src.data_collator import ELECTRADataCollator, tokenize_fn
from src.generator import ELECTRAGenerator
from src.trainer import ELECTRATrainer


def main(config_path: str) -> None:
    cfg = OmegaConf.load(config_path)
    print(OmegaConf.to_yaml(cfg))

    # ── Precision ─────────────────────────────────────────────────────────────
    bf16 = fp16 = False
    if cfg.training.precision == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            bf16 = True
        elif torch.cuda.is_available():
            fp16 = True
    elif cfg.training.precision == "bf16":
        bf16 = True
    elif cfg.training.precision == "fp16":
        fp16 = True
    # "no" → fp32 (для дебага на CPU)

    print(f"Precision: {'bf16' if bf16 else 'fp16' if fp16 else 'fp32'}")

    # ── Токенайзер (mmBERT — один для обоих моделей) ─────────────────────────
    print(f"Loading tokenizer: {cfg.model.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)

    # ── Датасет (streaming — не качаем весь корпус на диск) ──────────────────
    # Две независимые сессии чтобы take/skip не конфликтовали
    print(f"Loading dataset: {cfg.dataset.repo_id}")
    train_dataset = (
        load_dataset(cfg.dataset.repo_id, split="train", streaming=True)
        .skip(cfg.dataset.val_size)
    )
    val_dataset = (
        load_dataset(cfg.dataset.repo_id, split="train", streaming=True)
        .take(cfg.dataset.val_size)
    )

    # Токенизация on-the-fly; оставляем только три колонки для коллатора.
    # Датасет имеет колонки ["text", "lang"] — убираем обе, нужны только токены.
    _keep = {"input_ids", "attention_mask", "special_tokens_mask"}

    def _tokenize(examples: dict) -> dict:
        out = tokenize_fn(examples, tokenizer, cfg.training.max_seq_length)
        return {k: out[k] for k in _keep}

    train_dataset = train_dataset.map(_tokenize, batched=True, remove_columns=["text", "lang"])
    val_dataset   = val_dataset.map(_tokenize,   batched=True, remove_columns=["text", "lang"])

    # ── Data collator: маскирует 15% токенов, сохраняет special_tokens_mask ──
    collator = ELECTRADataCollator(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=cfg.training.mlm_probability,
        pad_to_multiple_of=8,
    )

    # ── Генератор: ettin-XXS архитектура + mmBERT vocab, случайные веса ──────
    print(f"Initializing generator from config: {cfg.model.generator_base}")
    generator = ELECTRAGenerator(
        config_name=cfg.model.generator_base,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
    )
    gen_params = sum(p.numel() for p in generator.parameters())
    print(f"Generator parameters: {gen_params:,}")

    # ── Дискриминатор: mmBERT-small pretrained + новый RTD-head ──────────────
    print(f"Loading discriminator: {cfg.model.discriminator}")
    discriminator = AutoModelForTokenClassification.from_pretrained(
        cfg.model.discriminator,
        num_labels=2,                       # 0=оригинал, 1=подменён
        ignore_mismatched_sizes=True,       # RTD-head новый, размер не совпадёт
        attn_implementation=cfg.model.attn_implementation,
    )
    if cfg.model.gradient_checkpointing:
        discriminator.gradient_checkpointing_enable()
    disc_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Discriminator parameters: {disc_params:,}")

    # ── TrainingArguments ─────────────────────────────────────────────────────
    run_name = f"electra-{cfg.model.discriminator.split('/')[-1]}"
    training_args = TrainingArguments(
        output_dir=cfg.training.output_dir,
        max_steps=cfg.training.max_steps,
        per_device_train_batch_size=cfg.training.per_device_batch,
        per_device_eval_batch_size=cfg.training.per_device_batch,
        gradient_accumulation_steps=cfg.training.gradient_accumulation,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_steps=cfg.training.warmup_steps,
        lr_scheduler_type=cfg.training.lr_scheduler,
        bf16=bf16,
        fp16=fp16,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        eval_strategy="steps",
        eval_steps=cfg.training.save_steps,
        max_grad_norm=cfg.training.gradient_clip_val,
        remove_unused_columns=False,    # special_tokens_mask не в forward() модели
        report_to=cfg.wandb.report_to,
        run_name=run_name,
        dataloader_num_workers=0,       # 0 обязателен для streaming датасета
        save_total_limit=3,
        load_best_model_at_end=False,   # streaming — нет чёткого конца эпохи
    )

    # ── WandB ─────────────────────────────────────────────────────────────────
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=run_name,
        mode=cfg.wandb.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = ELECTRATrainer(
        generator=generator,
        rtd_lambda=cfg.electra.rtd_lambda,
        model=discriminator,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    # ── Тренинг ───────────────────────────────────────────────────────────────
    print("\n=== Starting training ===")
    trainer.train()

    # ── Сохранение ────────────────────────────────────────────────────────────
    print(f"\n=== Saving to {cfg.training.output_dir} ===")
    trainer.save_model(cfg.training.output_dir)
    generator.model.save_pretrained(
        os.path.join(cfg.training.output_dir, "generator")
    )
    tokenizer.save_pretrained(
        os.path.join(cfg.training.output_dir, "tokenizer")
    )

    wandb.finish()
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py <config_path>")
        print("  configs/train.yaml  — full training run")
        print("  configs/debug.yaml  — local debug (20 steps, CPU)")
        sys.exit(1)
    main(sys.argv[1])
