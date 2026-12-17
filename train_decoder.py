"""Decoder-only fine-tuning of Cohere Transcribe 2 Nano on Nepali, on cached encoder features."""
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

CKPT = "checkpoints/nano_nepali_init"
OUT = os.environ.get("RUN_DIR", "runs/decoder_only")
device = "cuda"
EOS = 3
PAD = 2
PREFIX = [13764, 7, 4, 5, 221]  # decoder start, startofcontext, startoftranscript, pnc, verbatim
EPOCHS = int(os.environ.get("EPOCHS", 8))
PATIENCE = int(os.environ.get("PATIENCE", 2))
TRAIN_PROJECTOR = os.environ.get("TRAIN_PROJECTOR") == "1"
BATCH = 16
LR = 1e-4
WD = 0.01
WARMUP = 200
CLIP = 1.0

TRAIN_SPLITS = [("data/train.jsonl", "features/train"), ("data/nv_train.jsonl", "features_nv/train")]
VAL_SPLITS = [("data/val.jsonl", "features/val"), ("data/nv_validation.jsonl", "features_nv/validation")]

processor = AutoProcessor.from_pretrained(CKPT)
tok = processor.tokenizer
NE = tok.convert_tokens_to_ids("<|ne|>")
PREFIX = PREFIX + [NE]

model = AutoModelForSpeechSeq2Seq.from_pretrained(CKPT, dtype=torch.bfloat16).to(device)
for p in model.parameters():
    p.requires_grad = False
for name, p in model.named_parameters():
    if name.startswith("model.decoder") or (TRAIN_PROJECTOR and name.startswith("model.multi_modal_projector")):
        p.requires_grad = True
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"trainable: {sum(p.numel() for p in trainable)/1e6:.1f}M / {sum(p.numel() for p in model.parameters())/1e6:.1f}M")


class NepaliASR(Dataset):
    def __init__(self, splits):
        self.items = []
        for manifest, featdir in splits:
            for i, line in enumerate(open(manifest, encoding="utf-8")):
                row = json.loads(line)
                feat = row.get("feat") or os.path.join(featdir, f"{i:05d}.pt")
                self.items.append((feat, row["text"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        feat, text = self.items[i]
        f = torch.load(feat, map_location="cpu")
        ids = tok(text)["input_ids"]
        full = PREFIX + ids + [EOS]
        dec_in = torch.tensor(full[:-1])
        labels = torch.tensor(full[1:])
        labels[: len(PREFIX) - 1] = -100  # do not supervise the prompt prefix
        return f["hidden"], f["mask"], dec_in, labels


def collate(batch):
    hs, ms, di, lb = zip(*batch)
    T = max(h.shape[0] for h in hs)
    L = max(d.shape[0] for d in di)
    hidden = torch.zeros(len(hs), T, hs[0].shape[1], dtype=torch.bfloat16)
    mask = torch.zeros(len(hs), T, dtype=torch.long)
    dec_in = torch.full((len(di), L), PAD, dtype=torch.long)
    labels = torch.full((len(lb), L), -100, dtype=torch.long)
    for j, (h, m, d, l) in enumerate(batch):
        hidden[j, : h.shape[0]] = h
        if m is not None:
            mask[j, : m.shape[0]] = m
        else:
            mask[j, : h.shape[0]] = 1
        dec_in[j, : d.shape[0]] = d
        labels[j, : l.shape[0]] = l
    return hidden, mask, dec_in, labels


def run_epoch(loader, opt=None, sched=None, step=0):
    model.train(opt is not None)
    model.get_encoder().eval()  # frozen encoder: never update its batch-norm statistics
    tot, n = 0.0, 0
    for hidden, mask, dec_in, labels in loader:
        hidden, mask = hidden.to(device), mask.to(device)
        dec_in, labels = dec_in.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(
                encoder_outputs=(hidden,), attention_mask=mask, decoder_input_ids=dec_in
            ).logits
            loss = F.cross_entropy(
                logits.float().view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100
            )
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, CLIP)
            opt.step()
            sched.step()
            step += 1
        tot += loss.item()
        n += 1
    return tot / n, step


def main():
    os.makedirs(OUT, exist_ok=True)
    train_loader = DataLoader(NepaliASR(TRAIN_SPLITS), batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=4)
    val_loader = DataLoader(NepaliASR(VAL_SPLITS), batch_size=BATCH, collate_fn=collate, num_workers=2)
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WD)
    total_steps = EPOCHS * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * s / total_steps))
    )
    best = float("inf")
    bad = 0
    step = 0
    for epoch in range(EPOCHS):
        tr, step = run_epoch(train_loader, opt, sched, step)
        va, _ = run_epoch(val_loader)
        print(f"epoch {epoch:2d}  train {tr:.4f}  val {va:.4f}  lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if va < best:
            best = va
            bad = 0
            model.save_pretrained(OUT)
            processor.save_pretrained(OUT)
            print("  saved best", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop (no improvement for {bad} epochs)", flush=True)
                break


if __name__ == "__main__":
    main()
