import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForMaskedLM, PreTrainedTokenizerBase

try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
    _FLASH_CE_AVAILABLE = True
except ImportError:
    _FLASH_CE_AVAILABLE = False


class ELECTRAGenerator(nn.Module):
    def __init__(self, config_name: str, tokenizer: PreTrainedTokenizerBase, max_seq_length: int, torch_dtype=None) -> None:
        super().__init__()

        config = AutoConfig.from_pretrained(config_name)

        # Vocab size and position embeddings as mmBERT tokenizer
        config.vocab_size = len(tokenizer)
        config.max_position_embeddings = max_seq_length
        if tokenizer.pad_token_id is not None:
            config.pad_token_id = tokenizer.pad_token_id

        # Random weight init
        if torch_dtype is not None:
            self.model = AutoModelForMaskedLM.from_config(config).to(dtype=torch_dtype)
        else:
            self.model = AutoModelForMaskedLM.from_config(config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor, use_flash_ce: bool = True):
        
        # MLM forward with gradients
        if use_flash_ce and _FLASH_CE_AVAILABLE:
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]  # [batch, seq, hidden]

            # Loss only for masked positions (labels != -100)
            mask = labels != -100
            hidden_flat = hidden_states.view(-1, hidden_states.size(-1))
            labels_flat = labels.view(-1)
            mask_flat = mask.view(-1)

            hidden_masked = hidden_flat[mask_flat]
            labels_masked = labels_flat[mask_flat]

            # Decoder (LM head) for masked tokens only
            logits_masked = self.model.decoder(hidden_masked)

            # Flash cross-entropy
            losses, z_losses = cross_entropy_loss(
                logits_masked,
                labels_masked,
                label_smoothing=0.0,
                logit_scale=1.0,
                lse_square_scale=0.0,
                ignore_index=-100,
                inplace_backward=False,
            )
            mlm_loss = losses.mean()

            # Full logits needed for build_rtd_inputs
            # Compute without gradients for all positions
            with torch.no_grad():
                full_logits = self.model.decoder(hidden_states)

            # Return HF-compatible output object
            class MLMOutput:
                def __init__(self, loss, logits):
                    self.loss = loss
                    self.logits = logits

            del losses, z_losses, hidden_flat, labels_flat, mask_flat
            del hidden_masked, labels_masked, logits_masked

            return MLMOutput(loss=mlm_loss, logits=full_logits)
        else:
            # Fallback to standard path
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

    @staticmethod
    def build_rtd_inputs(masked_input_ids: torch.Tensor, mlm_labels: torch.Tensor, mlm_logits: torch.Tensor, special_tokens_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Substitute generator predictions for [MASK] tokens and create RTD labels (0/1 for correct/corrupted)."""
        masked_positions = mlm_labels != -100

        # Unmask
        real_ids = masked_input_ids.clone()
        real_ids[masked_positions] = mlm_labels[masked_positions]

        # Generator predictions via argmax (detaches gradient automatically)
        predicted_ids = mlm_logits.argmax(dim=-1)

        # Substitute generator predictions at masked positions
        rtd_input_ids = masked_input_ids.clone()
        rtd_input_ids[masked_positions] = predicted_ids[masked_positions]

        # RTD labels: 1 for changed, 0 for guessed
        rtd_labels = torch.where(
            special_tokens_mask == 0,
            (rtd_input_ids != real_ids).long(),
            torch.full_like(rtd_input_ids, -100),
        )

        return rtd_input_ids, rtd_labels
