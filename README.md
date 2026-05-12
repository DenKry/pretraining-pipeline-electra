# mmBERT ELECTRA Pretraining

ELECTRA-style pretraining of `jhu-clsp/mmBERT-small` on Baltic languages corpus (`denkry/mmbert-pretraining-corpus`).

- **Generator:** `jhu-clsp/ettin-encoder-17m` (random init, 70M params)
- **Discriminator:** `jhu-clsp/mmBERT-small` (pretrained weights, continued pretraining)
- **Tokenizer:** `jhu-clsp/mmBERT-small` (256K vocab)

## Setup

```bash
pip install -r requirements.txt
wandb login
```

## Run

```bash
python train.py configs/train.yaml   # full run (8000ish steps, 1 GPU)
python train.py configs/debug.yaml   # smoke test (20 steps, CPU)
```

## Key configs

| | `train.yaml` | `debug.yaml` |
|---|---|---|
| steps | 8000 | 20 |
| global batch | 256 (2×128 accum) | 1 |
| seq len | 1024 | 128 |
| precision | auto (bf16/fp16) | fp32 |
