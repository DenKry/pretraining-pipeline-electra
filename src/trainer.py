import torch
import torch.nn as nn
from transformers import Trainer, TrainerCallback

from src.generator import ELECTRAGenerator


class ELECTRALoggingCallback(TrainerCallback):
    """Add ELECTRA metrics to standard HF Trainer logging (and WandB)"""

    def __init__(self, trainer: "ELECTRATrainer") -> None:
        self.trainer = trainer

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if logs is None:
            return

        if 'loss' in logs:
            logs['loss'] = logs['loss'] / args.gradient_accumulation_steps

        num_steps = len(self.trainer._accumulated_metrics['mlm_loss'])
        if num_steps > 0:
            averaged_metrics = {
                'mlm_loss': sum(self.trainer._accumulated_metrics['mlm_loss']) / num_steps,
                'rtd_loss': sum(self.trainer._accumulated_metrics['rtd_loss']) / num_steps,
                'perplexity': sum(self.trainer._accumulated_metrics['perplexity']) / num_steps,
                'mlm_accuracy': sum(self.trainer._accumulated_metrics['mlm_accuracy']) / num_steps,
                'rtd_precision': sum(self.trainer._accumulated_metrics['rtd_precision']) / num_steps,
                'rtd_recall': sum(self.trainer._accumulated_metrics['rtd_recall']) / num_steps,
                'rtd_f1': sum(self.trainer._accumulated_metrics['rtd_f1']) / num_steps,
            }
            logs.update(averaged_metrics)

            # Clear accumulated metrics
            self.trainer._accumulated_metrics = {
                'mlm_loss': [],
                'rtd_loss': [],
                'perplexity': [],
                'mlm_accuracy': [],
                'rtd_precision': [],
                'rtd_recall': [],
                'rtd_f1': [],
            }


class ELECTRATrainer(Trainer):
    """Custom HF Trainer for ELECTRA-style pretraining"""

    def __init__(self, generator: ELECTRAGenerator, rtd_lambda: float, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.generator = generator
        self.rtd_lambda = rtd_lambda
        self._step_metrics: dict = {}

        self._accumulated_metrics = {
            'mlm_loss': [],
            'rtd_loss': [],
            'perplexity': [],
            'mlm_accuracy': [],
            'rtd_precision': [],
            'rtd_recall': [],
            'rtd_f1': [],
        }

        self.callback_handler.callbacks.insert(0, ELECTRALoggingCallback(self))

    # Training step
    def compute_loss(self, model: nn.Module, inputs: dict, return_outputs: bool = False, num_items_in_batch=None) -> torch.Tensor:
        """ELECTRA: MLM -> RTD phase -> total_loss"""

        # special_tokens_mask for RTD;
        special_tokens_mask = inputs.pop("special_tokens_mask")
        masked_input_ids = inputs["input_ids"]
        mlm_labels = inputs["labels"]
        attention_mask = inputs["attention_mask"]

        device = masked_input_ids.device
        self.generator = self.generator.to(device)

        # MLM
        gen_output = self.generator(
            input_ids=masked_input_ids,
            attention_mask=attention_mask,
            labels=mlm_labels,
        )
        mlm_loss = gen_output.loss  # gradient to generator

        # Discriminator (argmax detaches graph, so rtd_loss won't update generator)
        rtd_input_ids, rtd_labels = ELECTRAGenerator.build_rtd_inputs(
            masked_input_ids,
            mlm_labels,
            gen_output.logits,
            special_tokens_mask,
        )

        # RTD
        disc_output = model(
            input_ids=rtd_input_ids,
            attention_mask=attention_mask,
            labels=rtd_labels, # -100 labels ignored
        )
        rtd_loss = disc_output.loss

        # Total loss
        total_loss = mlm_loss + self.rtd_lambda * rtd_loss

        # Metrics
        with torch.no_grad():
            metrics = _compute_electra_metrics(
                mlm_logits=gen_output.logits,
                mlm_labels=mlm_labels,
                rtd_logits=disc_output.logits,
                rtd_labels=rtd_labels,
                mlm_loss=mlm_loss,
                rtd_loss=rtd_loss,
            )

            self._accumulated_metrics['mlm_loss'].append(metrics['mlm_loss'])
            self._accumulated_metrics['rtd_loss'].append(metrics['rtd_loss'])
            self._accumulated_metrics['perplexity'].append(metrics['perplexity'])
            self._accumulated_metrics['mlm_accuracy'].append(metrics['mlm_accuracy'])
            self._accumulated_metrics['rtd_precision'].append(metrics['rtd_precision'])
            self._accumulated_metrics['rtd_recall'].append(metrics['rtd_recall'])
            self._accumulated_metrics['rtd_f1'].append(metrics['rtd_f1'])

        if return_outputs:
            return total_loss, disc_output
        return total_loss

    # Optimizer

    def create_optimizer(self) -> torch.optim.Optimizer:
        """AdamW with separate weight decay for discriminator and generator.

        bias and ndim≤1 parameters (LayerNorm, embedding norms) -> no weight decay.
        Other weights use configured weight_decay.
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

        param_groups = [{"params": decay, "weight_decay": self.args.weight_decay}]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        return self.optimizer


# Helper funcs

def _compute_electra_metrics(
    mlm_logits: torch.Tensor,
    mlm_labels: torch.Tensor,
    rtd_logits: torch.Tensor,
    rtd_labels: torch.Tensor,
    mlm_loss: torch.Tensor,
    rtd_loss: torch.Tensor,
) -> dict:

    # MLM acc
    mlm_mask = mlm_labels != -100
    mlm_preds = mlm_logits.argmax(-1)
    mlm_accuracy = (mlm_preds[mlm_mask] == mlm_labels[mlm_mask]).float().mean().item()

    # RTD precision/recall/F1 for class 1 (token replaced by generator)
    rtd_mask = rtd_labels != -100
    preds = rtd_logits.argmax(-1)[rtd_mask]
    labels = rtd_labels[rtd_mask]

    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()

    precision = (tp / (tp + fp + 1e-8)).item()
    recall = (tp / (tp + fn + 1e-8)).item()
    f1 = (2 * tp / (2 * tp + fp + fn + 1e-8)).item()

    return {
        "mlm_loss": mlm_loss.item(),
        "rtd_loss": rtd_loss.item(),
        "perplexity": torch.exp(mlm_loss).item(),
        "mlm_accuracy": mlm_accuracy,
        "rtd_precision": precision,
        "rtd_recall": recall,
        "rtd_f1": f1,
    }
