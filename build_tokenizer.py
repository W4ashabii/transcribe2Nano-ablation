"""Graft Nepali tokens from the Himalaya 128k SentencePiece vocab onto Cohere's tokenizer.

Design: added tokens keep their SentencePiece '▁' word-boundary marker. Cohere's normalizer
turns spaces into '▁' before added-token matching, so these pieces match exactly at word
starts and decode back to the original text (unlike marker-less tokens, which lose the space).
"""
import json
import os

import sentencepiece as spm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import torch

BASE_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
SPM = "tokenizer/nepali128k.model"
OUT = "checkpoints/nano_nepali_init"
N_TOKENS = 6000

processor = AutoProcessor.from_pretrained(BASE_MODEL)
tok = processor.tokenizer
sp = spm.SentencePieceProcessor(model_file=SPM)

existing = set(tok.get_vocab())

# rank candidate pieces by how often they actually occur in Nepali text
from collections import Counter
cnt = Counter()
with open("tokenizer/cc100_sample.txt", encoding="utf-8") as f:
    for line in f:
        for piece in sp.encode(line, out_type=str):
            cnt[piece] += 1

new_tokens = []
for t, _ in cnt.most_common():
    if len(new_tokens) >= N_TOKENS:
        break
    bare = t.lstrip("\u2581")
    if not bare or bare in existing or bare in new_tokens:
        continue
    if t.startswith("\u2581") and any("\u0900" <= c <= "\u097F" for c in t):
        new_tokens.append(bare)
print("candidates:", len(new_tokens), "e.g.", new_tokens[:8])
# lstrip=False keeps the preceding space as its own '▁' token, so decode round-trips exactly
from transformers.tokenization_utils_base import AddedToken
added = tok.add_tokens([AddedToken(t, lstrip=False) for t in new_tokens])
print("added:", added, "-> vocab", len(tok))

model = AutoModelForSpeechSeq2Seq.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
model.resize_token_embeddings(len(tok))
print("embedding:", model.get_input_embeddings().weight.shape)
model.save_pretrained(OUT)
processor.save_pretrained(OUT)
json.dump(new_tokens, open(os.path.join(OUT, "nepali_added_tokens.json"), "w"), ensure_ascii=False, indent=0)
