import json
import sys

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = sys.argv[1] if len(sys.argv) > 1 else "CohereLabs/cohere-transcribe-2.0"
items = json.load(open("audio/items.json"))

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")
model.eval()

results = []
for it in items:
    inputs = processor.apply_transcription_request(it["wav"], language=None).to(
        model.device, dtype=model.dtype
    )
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    text = processor.decode(
        outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
    )[0]
    results.append({"wav": it["wav"], "ref": it["ref"], "hyp": text})
    print(f"--- {it['wav']} ({it['dur']:.1f}s)")
    print("REF:", it["ref"])
    print("HYP:", text)

json.dump(results, open(f"results_{model_id.split('/')[-1]}.json", "w"), ensure_ascii=False, indent=1)
