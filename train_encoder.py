"""Full fine-tuning of all components (encoder + projector + decoder) on Nepali."""
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

CKPT = "checkpoints/nano_nepali_init"
OUT = os.environ.get("RUN_DIR", "runs/all_components")
EPOCHS = int(os.environ.get("EPOCHS", 3))
PATIENCE = int(os.environ.get("PATIENCE", 1))
BATCH = int(os.environ.get("BATCH", 2))
ACCUM = int(os.environ.get("ACCUM", 8))
LR = float(os.environ.get("LR", 2e-5))
MAX_ROWS = int(os.environ.get("MAX_ROWS", 30000))
WD = 0.01
WARMUP = 100
CLIP = 1.0
EOS, PAD = 3, 2

processor = AutoProcessor.from_pretrained(CKPT)
tok = processor.tokenizer
PREFIX = [13764, 7, 4, 5, 221, tok.convert_tokens_to_ids("<|ne|>")]

model = AutoModelForSpeechSeq2Seq.from_pretrained(CKPT, dtype=torch.bfloat16).to("cuda")
model.config.use_cache = False
model.gradient_checkpointing_enable()
for p in model.parameters():
    p.requires_grad = True
for n, p in model.named_parameters():  # timestamp heads stay frozen and out of the loss
    if n.startswith("alignment_head"):
        p.requires_grad = False
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"trainable: {sum(p.numel() for p in trainable)/1e6:.1f}M", flush=True)


class ASRData(Dataset):
    def __init__(self, splits):
        self.items = []
        long = set(open("data/long_clips.txt").read().split()) if os.path.exists("data/long_clips.txt") else set()
        for manifest, meldir, cap in splits:
            rows = [json.loads(l) for l in open(manifest, encoding="utf-8")]
            idx = list(range(len(rows)))
            if cap and len(idx) > cap:
                g = torch.Generator().manual_seed(42)
                idx = torch.randperm(len(idx), generator=g)[:cap].tolist()
            for i in idx:
                if meldir.startswith("mel_nv"):
                    path = os.path.join(meldir, os.path.basename(rows[i]["feat"]))
                else:
                    path = os.path.join(meldir, f"{i:05d}.pt")
                if path in long:  # overlong audio would blow up the encoder's attention
                    continue
                self.items.append((path, rows[i]["text"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        f = torch.load(path, map_location="cpu")
        full = PREFIX + tok(text)["input_ids"] + [EOS]
        dec_in = torch.tensor(full[:-1])
        labels = torch.tensor(full[1:])
        labels[: len(PREFIX) - 1] = -100
        return f["input_features"], f["attention_mask"], dec_in, labels


def collate(batch):
    fs, ms, di, lb = zip(*batch)
    T = max(f.shape[0] for f in fs)
    L = max(d.shape[0] for d in di)
    # cached mels are [frames, n_mels], matching what the encoder's front-end expects
    feats = torch.zeros(len(fs), T, fs[0].shape[1])
    mask = torch.zeros(len(fs), T, dtype=torch.long)
    dec_in = torch.full((len(di), L), PAD, dtype=torch.long)
    labels = torch.full((len(lb), L), -100, dtype=torch.long)
    for j, (f, m, d, l) in enumerate(batch):
        feats[j, : f.shape[0]] = f
        mask[j, : m.shape[0]] = m
        dec_in[j, : d.shape[0]] = d
        labels[j, : l.shape[0]] = l
    return feats, mask, dec_in, labels


def run(loader, opt=None, sched=None):
    model.train(opt is not None)
    tot, n = 0.0, 0
    if opt is not None:
        opt.zero_grad()
    for k, (feats, mask, dec_in, labels) in enumerate(loader):
        feats, mask = feats.to("cuda", torch.bfloat16), mask.to("cuda")
        dec_in, labels = dec_in.to("cuda"), labels.to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_features=feats, attention_mask=mask, decoder_input_ids=dec_in).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
        if opt is not None:
            (loss / ACCUM).backward()
            if (k + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, CLIP)
                opt.step()
                sched.step()
                opt.zero_grad()
        tot += loss.item()
        n += 1
    return tot / max(1, n)


def main():
    os.makedirs(OUT, exist_ok=True)
    tr = ASRData([("data/train.jsonl", "mel/train", 0), ("data/nv_train.jsonl", "mel_nv/train", MAX_ROWS)])
    va = ASRData([("data/val.jsonl", "mel/val", 0), ("data/nv_validation.jsonl", "mel_nv/validation", 1000)])
    print(f"train rows: {len(tr)}  val rows: {len(va)}", flush=True)
    train_loader = DataLoader(tr, batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=4)
    val_loader = DataLoader(va, batch_size=BATCH, collate_fn=collate, num_workers=2)
    try:
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(trainable, lr=LR, weight_decay=WD)
        print("optimizer: 8-bit AdamW", flush=True)
    except Exception as e:
        print("8-bit Adam unavailable, using Adafactor:", e, flush=True)
        opt = torch.optim.Adafactor(trainable, lr=LR, weight_decay=WD)
    total = EPOCHS * math.ceil(len(train_loader) / ACCUM)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
    best, bad = float("inf"), 0
    for epoch in range(EPOCHS):
        a = run(train_loader, opt, sched)
        b = run(val_loader)
        print(f"epoch {epoch:2d}  train {a:.4f}  val {b:.4f}", flush=True)
        if b < best:
            best, bad = b, 0
            model.save_pretrained(OUT)
            processor.save_pretrained(OUT)
            print("  saved best", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("  early stop", flush=True)
                break


if __name__ == "__main__":
    main()
