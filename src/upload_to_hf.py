#!/usr/bin/env python3

'''
from datasets import load_dataset

REPO_ID = "denkry/mmbert-pretraining-corpus"

ds = load_dataset("{REPO_ID}", data_files="data/train.jsonl", split="train", streaming=True)')
for example in ds:
    text = example["text"]
    lang = example["lang"]  # "en"|"lt"|"lv"|"et"
'''

import os
from pathlib import Path
from huggingface_hub import HfApi

CORPUS_FILE = Path(__file__).parent.parent / "data" / "final_corpus.jsonl"
REPO_ID = "denkry/mmbert-pretraining-corpus"

token = os.environ.get("HF_TOKEN")
if not token:
    raise SystemExit("Set HF_TOKEN env var first:  export HF_TOKEN=hf_...")

if not CORPUS_FILE.exists():
    raise SystemExit(f"File not found: {CORPUS_FILE}")

size_gb = CORPUS_FILE.stat().st_size / 1e9
print(f"File: {CORPUS_FILE.name}  ({size_gb:.1f} GB)")
print(f"Repo: {REPO_ID}")

api = HfApi(token=token)
api.create_repo(REPO_ID, repo_type="dataset", exist_ok=True, private=False)

print(f"\nUploading...")
api.upload_file(
    path_or_fileobj=str(CORPUS_FILE),
    path_in_repo="data/train.jsonl",
    repo_id=REPO_ID,
    repo_type="dataset",
)

print(f"\n✓ https://huggingface.co/datasets/{REPO_ID}")