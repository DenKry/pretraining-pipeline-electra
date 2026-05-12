
from dataclasses import dataclass
from typing import Any

import torch
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase


def tokenize_fn(examples: dict, tokenizer: PreTrainedTokenizerBase, max_length: int,) -> dict:
    return tokenizer(
        examples["text"],
        max_length=max_length,
        truncation=True,
        padding=False,
        return_special_tokens_mask=True,
    )


@dataclass
class ELECTRADataCollator(DataCollatorForLanguageModeling):
    """MLM collator for ELECTRA: masking 15% and pading batches and discarding special_tokens_mask"""

    pad_to_multiple_of: int = 8

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        
        special_tokens_masks = None  # Save before parent discards it
        if examples and "special_tokens_mask" in examples[0]:
            special_tokens_masks = [e["special_tokens_mask"] for e in examples]

        batch = super().torch_call(examples)

        # Restore special_tokens_mask with proper padding:
        # Mark PAD positions as special tokens (1) to ignore in RTD
        if special_tokens_masks is not None:
            seq_len = batch["input_ids"].shape[1]
            stm = torch.ones(len(special_tokens_masks), seq_len, dtype=torch.long)
            for i, mask in enumerate(special_tokens_masks):
                t = torch.tensor(mask[:seq_len], dtype=torch.long)
                stm[i, : len(t)] = t
            batch["special_tokens_mask"] = stm

        return batch
