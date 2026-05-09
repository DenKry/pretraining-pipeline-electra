#!/usr/bin/env python3
'''
Build 2B-token pretraining corpus.

  EN  fineweb-edu  sample-10BT  → 1 000 000 000 tokens
  LT  fineweb-2    lit_Latn     →   333 333 333 tokens
  LV  fineweb-2    lvs_Latn     →   333 333 333 tokens
  ET  fineweb-2    ekk_Latn     →   333 333 333 tokens

Texts longer than MAX_TOKENS: tokenize → slice → detokenize.
Output: data/final_corpus.jsonl  (~10 GB, shuffled)
Each line: {"text": "...", "lang": "en|lt|lv|et"}
'''

import json, random, time
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

DATA_DIR = Path(__file__).parent.parent / "data"
MAX_TOKENS = 1024
TOKENIZER = "jhu-clsp/mmBERT-base"
BUFFER = 1_000   # docs per flush/checkpoint

LANGS = [
    {"lang": "en", "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "target": 1_000_000_000},
    {"lang": "lt", "dataset": "HuggingFaceFW/fineweb-2",   "config": "lit_Latn",    "target":   333_333_333},
    {"lang": "lv", "dataset": "HuggingFaceFW/fineweb-2",   "config": "lvs_Latn",    "target":   333_333_333},
    {"lang": "et", "dataset": "HuggingFaceFW/fineweb-2",   "config": "ekk_Latn",    "target":   333_333_333},
]


# Checkpoint 
def load_ckpt(lang):
    p = DATA_DIR / f".ckpt_{lang}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["docs"], d["tokens"]
    return 0, 0

def save_ckpt(lang, docs, tokens):
    (DATA_DIR / f".ckpt_{lang}.json").write_text(json.dumps({"docs": docs, "tokens": tokens}))

# Collect 
def collect(cfg, tok):
    lang, target = cfg["lang"], cfg["target"]
    out = DATA_DIR / f"{lang}_chunks.jsonl"
    docs, tokens = load_ckpt(lang)

    if tokens >= target:
        print(f"[{lang.upper()}] already done ({tokens:,} tokens), skipping")
        return

    print(f"\n[{lang.upper()}] {tokens:,} / {target:,} tokens")
    ds = load_dataset(cfg["dataset"], name=cfg["config"], split="train", streaming=True)
    if docs:
        print(f"  resuming from doc {docs:,}")
        ds = ds.skip(docs)

    buf, new_tok = [], 0
    pbar = tqdm(total=target, initial=tokens, unit="tok", unit_scale=True, desc=lang.upper())

    with open(out, "a" if docs else "w", encoding="utf-8") as f:
        for ex in ds:
            if tokens + new_tok >= target:
                break
            text = ex.get("text", "").strip()
            if not text:
                continue

            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > MAX_TOKENS:
                text = tok.decode(ids[:MAX_TOKENS], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
                n = MAX_TOKENS
            else:
                n = len(ids)
            if not text:
                continue

            docs += 1
            new_tok += n
            pbar.update(n)
            buf.append(json.dumps({"text": text, "lang": lang}, ensure_ascii=False))

            if len(buf) >= BUFFER:
                f.write("\n".join(buf) + "\n")
                f.flush()
                buf.clear()
                save_ckpt(lang, docs, tokens + new_tok)

        if buf:
            f.write("\n".join(buf) + "\n")

    save_ckpt(lang, docs, tokens + new_tok)
    pbar.close()
    print(f"[{lang.upper()}] ✓  {tokens + new_tok:,} tokens  {docs:,} docs")


# Shuffle
def shuffle():
    final = DATA_DIR / "final_corpus.jsonl"
    if final.exists():
        print(f"\nfinal_corpus.jsonl already exists ({final.stat().st_size / 1e9:.1f} GB), skipping")
        return

    files = [DATA_DIR / f"{c['lang']}_chunks.jsonl" for c in LANGS
             if (DATA_DIR / f"{c['lang']}_chunks.jsonl").exists()]

    index = []
    for f in files:
        print(f"  indexing {f.name} ...", end=" ", flush=True)
        offsets = []
        with open(f, "rb") as fh:
            while True:
                pos = fh.tell()
                if not fh.readline():
                    break
                offsets.append(pos)
        index.extend((str(f), off) for off in offsets)
        print(f"{len(offsets):,} docs")

    print(f"  shuffling {len(index):,} docs ...")
    random.shuffle(index)

    handles = {}
    try:
        with open(final, "wb") as out:
            for path, off in tqdm(index, desc="writing", unit="doc"):
                if path not in handles:
                    handles[path] = open(path, "rb")
                handles[path].seek(off)
                out.write(handles[path].readline())
    finally:
        for fh in handles.values():
            fh.close()

    print(f"  → {final.name}  ({final.stat().st_size / 1e9:.1f} GB)")


# Main
if __name__ == "__main__":
    print(f"Loading tokenizer: {TOKENIZER} ...")
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    DATA_DIR.mkdir(exist_ok=True)

    for cfg in LANGS:
        while True:
            try:
                collect(cfg, tok)
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"\n[{cfg['lang'].upper()}] error: {e}")
                print("  retrying in 30s ...")
                time.sleep(30)

    shuffle()
