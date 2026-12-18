"""Greedy-decode FLEURS test with a fine-tuned checkpoint and report WER/CER."""
import json
import os
import sys
import unicodedata

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def normalize(s):
    s = unicodedata.normalize("NFC", s)
    return " ".join(s.split())


def edit_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def error_rate(refs, hyps, unit):
    tot_e = tot_n = 0
    for r, h in zip(refs, hyps):
        r, h = (r.split(), h.split()) if unit == "word" else (list(r), list(h))
        tot_e += edit_distance(r, h)
        tot_n += len(r)
    return tot_e / max(1, tot_n)


def main(ckpt, live=False):
    processor = AutoProcessor.from_pretrained(ckpt)
    tok = processor.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ckpt, dtype=torch.bfloat16).to("cuda").eval()
    prefix = [13764, 7, 4, 5, 221, tok.convert_tokens_to_ids("<|ne|>")]
    rows = [json.loads(l) for l in open("data/test.jsonl", encoding="utf-8")]
    refs, hyps = [], []
    for i, r in enumerate(rows):
        if live:  # encoder was trained too: run it, do not reuse the frozen-encoder cache
            fm = torch.load(f"mel/test/{i:05d}.pt", map_location="cpu")
            kwargs = {
                "input_features": fm["input_features"].unsqueeze(0).to("cuda", torch.bfloat16),
                "attention_mask": fm["attention_mask"].unsqueeze(0).to("cuda"),
            }
        else:
            f = torch.load(f"features/test/{i:05d}.pt", map_location="cpu")
            kwargs = {
                "encoder_outputs": (f["hidden"].unsqueeze(0).to("cuda", torch.bfloat16),),
                "attention_mask": f["mask"].unsqueeze(0).to("cuda"),
            }
        with torch.inference_mode():
            out = model.generate(
                **kwargs,
                decoder_input_ids=torch.tensor([prefix], device="cuda"),
                max_new_tokens=256,
                num_beams=1,
                do_sample=False,
            )
        hyp = normalize(tok.decode(out[0, len(prefix):], skip_special_tokens=True))
        refs.append(normalize(r["text"]))
        hyps.append(hyp)
        if i < 5:
            print("REF:", refs[-1])
            print("HYP:", hyp)
    print(f"\ntest WER {error_rate(refs, hyps, 'word'):.3f}  CER {error_rate(refs, hyps, 'char'):.3f}  (n={len(refs)})")
    name = os.path.basename(ckpt.rstrip("/"))
    json.dump({"refs": refs, "hyps": hyps}, open(f"eval_{name}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "runs/decoder_only", live="--live" in sys.argv)
