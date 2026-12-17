"""Cache log-Mel input features so the encoder can be trained in the loop."""
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoProcessor

MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
processor = AutoProcessor.from_pretrained(MODEL)


def save(path, feats, j=None):
    feat = feats["input_features"] if j is None else feats["input_features"][j]
    mask = feats["attention_mask"] if j is None else feats["attention_mask"][j]
    if feat.dim() == 3:  # single file: drop the batch dim
        feat, mask = feat.squeeze(0), mask.squeeze(0)
    torch.save({"input_features": feat.to(torch.bfloat16), "attention_mask": mask}, path)


def main():
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(f"data/{split}.jsonl", encoding="utf-8")]
        os.makedirs(f"mel/{split}", exist_ok=True)
        for i, r in enumerate(rows):
            path = f"mel/{split}/{i:05d}.pt"
            if os.path.exists(path):
                continue
            save(path, processor.apply_transcription_request(r["wav"], language=None))
        print(split, len(rows), flush=True)

    for split in ("train", "validation"):
        ds = load_dataset("ManojRoka/nepalivoice-asr-clean", split=split)
        os.makedirs(f"mel_nv/{split}", exist_ok=True)
        B = 16
        for s in range(0, len(ds), B):
            rows = ds[s : s + B]
            feats = processor.apply_transcription_request([a["array"].astype("float32") for a in rows["audio"]], language=None)
            for j in range(len(rows["audio"])):
                path = f"mel_nv/{split}/{s + j:06d}.pt"
                if os.path.exists(path):
                    continue
                save(path, feats, j)
            if s % (B * 200) == 0:
                print(f"{split}: {s}/{len(ds)}", flush=True)


if __name__ == "__main__":
    main()
