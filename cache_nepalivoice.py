"""Cache frozen-encoder features for the Nepalivoice ASR dataset (batched)."""
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
BATCH = 16

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
encoder = model.get_encoder()


def main():
    for split in ("train", "validation"):
        ds = load_dataset("ManojRoka/nepalivoice-asr-clean", split=split)
        outdir = f"features_nv/{split}"
        os.makedirs(outdir, exist_ok=True)
        os.makedirs("data", exist_ok=True)
        with open(f"data/nv_{split}.jsonl", "w", encoding="utf-8") as mf, torch.no_grad():
            for start in range(0, len(ds), BATCH):
                rows = ds[start : start + BATCH]
                arrays = [a["array"].astype("float32") for a in rows["audio"]]
                feats = processor.apply_transcription_request(arrays, language=None)
                input_features = feats["input_features"].to("cuda", dtype=torch.bfloat16)
                attention_mask = feats["attention_mask"].to("cuda")
                enc = encoder(input_features, attention_mask=attention_mask)
                m = enc.attention_mask if enc.attention_mask is not None else torch.ones(
                    enc.last_hidden_state.shape[:2], device="cuda"
                )
                for j, text in enumerate(rows["sentence"]):
                    path = os.path.join(outdir, f"{start + j:06d}.pt")
                    if not os.path.exists(path):
                        valid = enc.last_hidden_state[j][m[j].bool()]
                        torch.save(
                            {"hidden": valid.to("cpu", torch.bfloat16), "mask": torch.ones(valid.shape[0], dtype=torch.int32)},
                            path,
                        )
                    mf.write(json.dumps({"feat": path, "text": text}, ensure_ascii=False) + "\n")
                if start % (BATCH * 100) == 0:
                    print(f"{split}: {start}/{len(ds)}", flush=True)


if __name__ == "__main__":
    main()
