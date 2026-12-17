"""Run the frozen encoder once over each split and cache its hidden states to disk."""
import json
import os

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from tqdm import tqdm

MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
OUT = "features"

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
encoder = model.get_encoder()


def main():
    for split in ("train", "val", "test"):
        outdir = os.path.join(OUT, split)
        os.makedirs(outdir, exist_ok=True)
        rows = [json.loads(l) for l in open(f"data/{split}.jsonl", encoding="utf-8")]
        with torch.no_grad():
            for i, r in enumerate(tqdm(rows, desc=split)):
                path = os.path.join(outdir, f"{i:05d}.pt")
                if os.path.exists(path):
                    continue
                feats = processor.apply_transcription_request(r["wav"], language=None)
                input_features = feats["input_features"].to(device, dtype=torch.bfloat16)
                attention_mask = feats["attention_mask"].to(device)
                # long audio arrives as several chunks (one per 35 s segment): encode each
                # separately and concatenate the valid frames back into a single time axis
                hidden, valid = [], []
                for c in range(input_features.shape[0]):
                    enc = encoder(input_features[c : c + 1], attention_mask=attention_mask[c : c + 1])
                    m = enc.attention_mask[0] if enc.attention_mask is not None else torch.ones(enc.last_hidden_state.shape[1], device=device)
                    hidden.append(enc.last_hidden_state[0][m.bool()])
                hidden = torch.cat(hidden)
                torch.save(
                    {
                        "hidden": hidden.to("cpu", torch.bfloat16),
                        # only valid frames are kept, so the encoder mask is all ones
                        "mask": torch.ones(hidden.shape[0], dtype=torch.int32),
                    },
                    path,
                )


if __name__ == "__main__":
    main()
