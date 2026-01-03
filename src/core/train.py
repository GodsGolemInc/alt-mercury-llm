import argparse
import json
import math
import os
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .utils import BOS_TOKEN, EOS_TOKEN, MASK_TOKEN, PAD_TOKEN, encode, load_json


class TextDataset(Dataset):
    def __init__(self, text, vocab, seq_len):
        self.vocab = vocab
        self.seq_len = seq_len
        self.ids = encode(text, vocab)
        # Drop the last incomplete chunk to keep shapes simple.
        self.n = (len(self.ids) // seq_len) * seq_len

    def __len__(self):
        return self.n // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        return torch.tensor(self.ids[start:end], dtype=torch.long)


class TinyDiffusionLM(nn.Module):
    def __init__(self, vocab_size, model_dim, layers, heads, seq_len, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, model_dim)
        self.pos = nn.Embedding(seq_len, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.ln = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, vocab_size)

    def forward(self, x):
        b, s = x.shape
        pos = torch.arange(s, device=x.device).unsqueeze(0).expand(b, s)
        h = self.tok(x) + self.pos(pos)
        h = self.enc(h)
        h = self.ln(h)
        return self.head(h)


def mask_schedule(t, t_max, kind):
    if kind == "linear":
        return t / t_max
    # cosine in [0, 1]
    return 0.5 * (1 - math.cos(math.pi * t / t_max))


def forward_mask(x, mask_id, pad_id, bos_id, eos_id, t, t_max, schedule, mode):
    m = mask_schedule(t, t_max, schedule)
    # Avoid masking special tokens to stabilize training.
    keep = (x != mask_id) & (x != pad_id) & (x != bos_id) & (x != eos_id)
    x_noisy = x.clone()

    if mode == "span":
        # Mask a contiguous span per sequence for FIM-like behavior.
        b, s = x.shape
        span_len = max(1, int(m * s))
        for i in range(b):
            start = random.randint(1, max(1, s - span_len - 1))
            end = start + span_len
            span = torch.zeros(s, dtype=torch.bool, device=x.device)
            span[start:end] = True
            mask = span & keep[i]
            x_noisy[i][mask] = mask_id
    else:
        noise = torch.rand_like(x.float())
        mask = (noise < m) & keep
        x_noisy[mask] = mask_id

    return x_noisy


def gamma_weight(t, t_max):
    # Emphasize mid-noise levels.
    return 1.0 - math.cos(math.pi * t / t_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--model-dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    ap.add_argument("--mask-mode", choices=["token", "span"], default="token")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    vocab = load_json(args.vocab)
    id_to_tok = {i: t for t, i in vocab.items()}
    mask_id = vocab[MASK_TOKEN]
    pad_id = vocab[PAD_TOKEN]
    bos_id = vocab[BOS_TOKEN]
    eos_id = vocab[EOS_TOKEN]

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    ds = TextDataset(text, vocab, args.seq_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = TinyDiffusionLM(len(vocab), args.model_dim, args.layers, args.heads, args.seq_len)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    loss_fn = nn.CrossEntropyLoss(reduction="none")

    os.makedirs(args.out, exist_ok=True)

    step = 0
    model.train()
    def save_checkpoint(step_id):
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_dim": args.model_dim,
                    "layers": args.layers,
                    "heads": args.heads,
                    "seq_len": args.seq_len,
                    "schedule": args.schedule,
                    "vocab_size": len(vocab),
                },
                f,
                indent=2,
            )
        with open(os.path.join(args.out, "last_step.txt"), "w", encoding="utf-8") as f:
            f.write(str(step_id))

    while step < args.steps:
        for batch in dl:
            step += 1
            if step > args.steps:
                break
            batch = batch.to(device)
            t = random.randint(1, 12)
            noisy = forward_mask(
                batch,
                mask_id,
                pad_id,
                bos_id,
                eos_id,
                t,
                12,
                args.schedule,
                args.mask_mode,
            )

            logits = model(noisy)
            loss = loss_fn(logits.view(-1, logits.size(-1)), batch.view(-1))
            loss = loss.mean() * gamma_weight(t, 12)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.4f}")
            if args.save_every > 0 and step % args.save_every == 0:
                save_checkpoint(step)
                print(f"checkpoint saved at step {step}")

    save_checkpoint(step)
    print("Saved model to", args.out)


if __name__ == "__main__":
    main()
