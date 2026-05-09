
from dataclasses import dataclass
from typing import Any

import torch
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase


def tokenize_fn(
    examples: dict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> dict:
    """Токенизирует батч текстов для ELECTRA pretraining.

    Возвращает input_ids, attention_mask и special_tokens_mask.
    special_tokens_mask нужна коллатору чтобы не маскировать служебные токены
    и трейнеру чтобы не строить RTD-метки на их позициях.
    """
    return tokenizer(
        examples["text"],
        max_length=max_length,
        truncation=True,
        padding=False,
        return_special_tokens_mask=True,
    )


@dataclass
class ELECTRADataCollator(DataCollatorForLanguageModeling):
    """MLM-коллатор для ELECTRA.

    HF-шный DataCollatorForLanguageModeling делает всё нужное (маскирует 15%,
    падит батч), но после паддинга выбрасывает special_tokens_mask — она нужна
    нам в trainer.py для построения RTD-меток. Этот класс её сохраняет.

    Наследует:
        tokenizer        — токенайзер (mmBERT)
        mlm_probability  — доля маскируемых токенов (0.15)
    """

    pad_to_multiple_of: int = 8  # кратность паддинга для эффективности на tensor cores

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # Сохраняем special_tokens_mask до того как родитель её удалит
        special_tokens_masks = None
        if examples and "special_tokens_mask" in examples[0]:
            special_tokens_masks = [e["special_tokens_mask"] for e in examples]

        batch = super().torch_call(examples)

        # Восстанавливаем special_tokens_mask с правильным паддингом:
        # PAD-позиции = 1 (помечаем как "служебные" чтобы RTD их игнорировал)
        if special_tokens_masks is not None:
            seq_len = batch["input_ids"].shape[1]
            stm = torch.ones(len(special_tokens_masks), seq_len, dtype=torch.long)
            for i, mask in enumerate(special_tokens_masks):
                t = torch.tensor(mask[:seq_len], dtype=torch.long)
                stm[i, : len(t)] = t
            batch["special_tokens_mask"] = stm

        return batch
