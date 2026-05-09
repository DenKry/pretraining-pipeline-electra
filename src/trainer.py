import torch
import torch.nn as nn
from transformers import Trainer, TrainerCallback

from src.generator import ELECTRAGenerator


class ELECTRALoggingCallback(TrainerCallback):
    """Добавляет ELECTRA-метрики в стандартный лог HF Trainer (и WandB).

    HF Trainer логирует только 'loss' и 'learning_rate'. Этот callback
    читает _step_metrics из трейнера и вставляет их в тот же лог-словарь,
    который уходит в WandB/консоль.
    """

    def __init__(self, trainer: "ELECTRATrainer") -> None:
        self.trainer = trainer

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if logs is not None and self.trainer._step_metrics:
            logs.update(self.trainer._step_metrics)
            self.trainer._step_metrics = {}


class ELECTRATrainer(Trainer):
    """Кастомный HuggingFace Trainer для ELECTRA-style pretraining.

    model  (передаётся в Trainer) = дискриминатор, AutoModelForTokenClassification(num_labels=2)
    generator                     = MLM-модель (ettin-XXS архитектура), обучается одновременно

    Поток градиентов за один шаг:
        mlm_loss  → generator (через backward)
        rtd_loss  → discriminator (через backward)
        rtd_loss  ↛ generator  (argmax в build_rtd_inputs разрывает граф)
    """

    def __init__(
        self,
        generator: ELECTRAGenerator,
        rtd_lambda: float,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.generator = generator
        self.rtd_lambda = rtd_lambda
        self._step_metrics: dict = {}
        self.add_callback(ELECTRALoggingCallback(self))

    # ── Обучающий шаг ────────────────────────────────────────────────────────

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ) -> torch.Tensor:
        """ELECTRA training step: MLM фаза → RTD фаза → total_loss."""

        # special_tokens_mask нужна только нам для RTD-меток,
        # дискриминатор её не принимает — убираем из inputs заранее
        special_tokens_mask = inputs.pop("special_tokens_mask")
        masked_input_ids = inputs["input_ids"]
        mlm_labels       = inputs["labels"]
        attention_mask   = inputs["attention_mask"]

        # Генератор должен быть на том же устройстве что и батч
        device = masked_input_ids.device
        self.generator = self.generator.to(device)

        # ── 1. MLM фаза: генератор предсказывает замаскированные токены ──────
        gen_output = self.generator(
            input_ids=masked_input_ids,
            attention_mask=attention_mask,
            labels=mlm_labels,
        )
        mlm_loss = gen_output.loss  # градиент течёт в генератор

        # ── 2. Строим вход для дискриминатора ────────────────────────────────
        # argmax разрывает граф → rtd_loss не обновит генератор
        rtd_input_ids, rtd_labels = ELECTRAGenerator.build_rtd_inputs(
            masked_input_ids,
            mlm_labels,
            gen_output.logits,
            special_tokens_mask,
        )

        # ── 3. RTD фаза: дискриминатор классифицирует токены (0/1 на позицию) ─
        disc_output = model(
            input_ids=rtd_input_ids,
            attention_mask=attention_mask,
            labels=rtd_labels,          # -100 на служебных позициях игнорируется
        )
        rtd_loss = disc_output.loss     # градиент течёт только в дискриминатор

        # ── 4. Итоговый loss ──────────────────────────────────────────────────
        # rtd_lambda=50 уравнивает масштаб MLM (большой словарь) и RTD (бинарный)
        total_loss = mlm_loss + self.rtd_lambda * rtd_loss

        # ── 5. Метрики без градиентов (только для логирования) ────────────────
        with torch.no_grad():
            self._step_metrics = _compute_electra_metrics(
                mlm_logits=gen_output.logits,
                mlm_labels=mlm_labels,
                rtd_logits=disc_output.logits,
                rtd_labels=rtd_labels,
                mlm_loss=mlm_loss,
                rtd_loss=rtd_loss,
            )

        if return_outputs:
            return total_loss, disc_output
        return total_loss

    # ── Оптимизатор ──────────────────────────────────────────────────────────

    def create_optimizer(self) -> torch.optim.Optimizer:
        """AdamW с раздельным weight decay для дискриминатора и генератора.

        bias и параметры с ndim<=1 (LayerNorm, embedding нормы) — без weight decay.
        Остальные веса — weight decay из конфига.
        """
        decay, no_decay = [], []

        for module in (self.model, self.generator):
            for name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)

        param_groups = [
            {"params": decay,    "weight_decay": self.args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        return self.optimizer


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _compute_electra_metrics(
    mlm_logits: torch.Tensor,
    mlm_labels: torch.Tensor,
    rtd_logits: torch.Tensor,
    rtd_labels: torch.Tensor,
    mlm_loss: torch.Tensor,
    rtd_loss: torch.Tensor,
) -> dict:
    """MLM и RTD метрики для WandB. Вызывается внутри torch.no_grad()."""

    # MLM accuracy: доля правильно предсказанных [MASK]-позиций
    mlm_mask     = mlm_labels != -100
    mlm_preds    = mlm_logits.argmax(-1)
    mlm_accuracy = (mlm_preds[mlm_mask] == mlm_labels[mlm_mask]).float().mean().item()

    # RTD: precision / recall / F1 для класса 1 ("токен подменён генератором")
    rtd_mask = rtd_labels != -100
    preds    = rtd_logits.argmax(-1)[rtd_mask]
    labels   = rtd_labels[rtd_mask]

    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()

    precision = (tp / (tp + fp + 1e-8)).item()
    recall    = (tp / (tp + fn + 1e-8)).item()
    f1        = (2 * tp / (2 * tp + fp + fn + 1e-8)).item()

    return {
        "mlm_loss":      mlm_loss.item(),
        "rtd_loss":      rtd_loss.item(),
        "perplexity":    torch.exp(mlm_loss).item(),
        "mlm_accuracy":  mlm_accuracy,
        "rtd_precision": precision,
        "rtd_recall":    recall,
        "rtd_f1":        f1,
    }
