"""Whisper large-v3-turbo reference on the same FLEURS test split."""
import json

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from eval_asr import error_rate, normalize

MODEL = "openai/whisper-large-v3-turbo"

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()

rows = [json.loads(l) for l in open("data/test.jsonl", encoding="utf-8")]
refs, hyps = [], []
for i, r in enumerate(rows):
    arr, sr = sf.read(r["wav"], dtype="float32")
    feats = processor(arr, sampling_rate=sr, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(
            feats.input_features.to("cuda", torch.float16),
            language="ne",
            task="transcribe",
            max_new_tokens=256,
        )
    hyps.append(normalize(processor.batch_decode(ids, skip_special_tokens=True)[0]))
    refs.append(normalize(r["text"]))
    if i < 5:
        print("REF:", refs[-1])
        print("HYP:", hyps[-1])

print(f"\nwhisper test WER {error_rate(refs, hyps, 'word'):.3f}  CER {error_rate(refs, hyps, 'char'):.3f}  (n={len(refs)})")
json.dump({"refs": refs, "hyps": hyps}, open("whisper_eval.json", "w"), ensure_ascii=False, indent=1)
