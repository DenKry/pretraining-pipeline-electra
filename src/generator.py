import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForMaskedLM, PreTrainedTokenizerBase


class ELECTRAGenerator(nn.Module):
    """Генератор для ELECTRA-pretraining.

    Маленькая MLM-модель (ettin-XXS архитектура, ~17M params).
    Инициализируется с нуля — берём только конфиг архитектуры, веса случайные.
    Vocab заменяется на vocab mmBERT-токенайзера чтобы оба работали в одном пространстве токенов.

    Роль в ELECTRA:
        1. forward()          — MLM фаза, возвращает loss и logits (с градиентами)
        2. build_rtd_inputs() — строит вход для дискриминатора из предсказаний генератора
    """

    def __init__(
        self,
        config_name: str,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int,
    ) -> None:
        super().__init__()

        config = AutoConfig.from_pretrained(config_name)

        # Приводим vocab и позиционный лимит к mmBERT-токенайзеру
        config.vocab_size = len(tokenizer)
        config.max_position_embeddings = max_seq_length
        if tokenizer.pad_token_id is not None:
            config.pad_token_id = tokenizer.pad_token_id

        # Random init — веса с нуля, только архитектура из config_name
        self.model = AutoModelForMaskedLM.from_config(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ):
        """MLM-forward с градиентами. mlm_loss идёт в total_loss."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    @staticmethod
    def build_rtd_inputs(
        masked_input_ids: torch.Tensor,
        mlm_labels: torch.Tensor,
        mlm_logits: torch.Tensor,
        special_tokens_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Строит вход для дискриминатора из предсказаний генератора.

        Градиенты не нужны: argmax уже отсоединяет граф.
        RTD-loss не будет течь обратно в генератор.

        Args:
            masked_input_ids:   input_ids с [MASK] токенами  [batch, seq]
            mlm_labels:         оригинальные токены на маскированных позициях,
                                -100 везде остальном              [batch, seq]
            mlm_logits:         выход генератора                  [batch, seq, vocab]
            special_tokens_mask: 1 на служебных и PAD позициях   [batch, seq]

        Returns:
            rtd_input_ids: masked_input_ids, где [MASK] заменён предсказаниями генератора
            rtd_labels:    0 = токен оригинальный
                           1 = токен подменён генератором
                          -100 = служебный/PAD токен (игнорировать)
        """
        masked_positions = mlm_labels != -100

        # Восстанавливаем оригинальные токены (без маски)
        real_ids = masked_input_ids.clone()
        real_ids[masked_positions] = mlm_labels[masked_positions]

        # Предсказание генератора — argmax детачит граф автоматически
        predicted_ids = mlm_logits.argmax(dim=-1)

        # Подставляем предсказания генератора на маскированные позиции
        rtd_input_ids = masked_input_ids.clone()
        rtd_input_ids[masked_positions] = predicted_ids[masked_positions]

        # RTD-метки: 1 если токен изменился, 0 если генератор угадал правильно
        # Служебные и PAD позиции → -100 (дискриминатор их игнорирует)
        rtd_labels = torch.where(
            special_tokens_mask == 0,
            (rtd_input_ids != real_ids).long(),
            torch.full_like(rtd_input_ids, -100),
        )

        return rtd_input_ids, rtd_labels
