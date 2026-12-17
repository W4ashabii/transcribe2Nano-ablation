"""Build Nepali ASR manifests (wav path + transcript) from FLEURS ne_np."""
import json
import os
import unicodedata

import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm

OUT = "data"
AUDIO = os.path.join(OUT, "wav")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    return text.strip()


def main():
    os.makedirs(AUDIO, exist_ok=True)
    for split, hf_split in (("train", "train"), ("val", "validation"), ("test", "test")):
        ds = load_dataset("google/fleurs", "ne_np", split=hf_split)
        rows = []
        for i, row in enumerate(tqdm(ds, desc=split)):
            wav = os.path.join(AUDIO, f"{split}_{i:05d}.wav")
            if not os.path.exists(wav):
                a = row["audio"]
                sf.write(wav, a["array"], a["sampling_rate"])
            rows.append({"wav": wav, "text": normalize(row["raw_transcription"])})
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows))


if __name__ == "__main__":
    main()
