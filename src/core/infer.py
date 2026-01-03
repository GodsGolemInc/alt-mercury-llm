import argparse
import json
import math

import torch
from torch import nn

from .utils import BOS_TOKEN, EOS_TOKEN, MASK_TOKEN, PAD_TOKEN, decode, encode, load_json
from .train import TinyDiffusionLM


def conf_schedule(i, steps):
    return 0.4 + 0.5 * (i / max(steps - 1, 1))


def diffuse_generate(
    model,
    vocab,
    prompt,
    target_len,
    steps,
    temp_start=1.0,
    temp_end=0.6,
    prefix=None,
    suffix=None,
    return_steps=False,
    mask_placeholder=None,
    fill_rate=1.0,
    pin_text=None,
    pin_offset=0,
):
    id_to_tok = {i: t for t, i in vocab.items()}
    mask_id = vocab[MASK_TOKEN]

    if prefix is not None and suffix is not None:
        prompt_ids = encode(prefix, vocab)
        # Remove trailing EOS to append masks.
        prompt_ids = prompt_ids[:-1]
        suffix_ids = encode(suffix, vocab)
        # Remove BOS/EOS from suffix to keep prompt + mask + suffix.
        suffix_ids = suffix_ids[1:-1]
    else:
        prompt_ids = encode(prompt, vocab)
        # Remove trailing EOS to append masks.
        prompt_ids = prompt_ids[:-1]
        suffix_ids = []

    z = prompt_ids + [mask_id] * target_len + suffix_ids

    device = next(model.parameters()).device
    z = torch.tensor(z, dtype=torch.long, device=device).unsqueeze(0)

    # Freeze prefix/suffix positions; committed tracks filled tokens.
    frozen = torch.zeros_like(z, dtype=torch.bool)
    frozen[:, : len(prompt_ids)] = True
    if suffix_ids:
        frozen[:, -len(suffix_ids) :] = True
    committed = frozen.clone()

    # Optional pinning inside the generated region.
    if pin_text:
        pin_ids = []
        for ch in pin_text:
            if ch in vocab:
                pin_ids.append(vocab[ch])
            elif " " in vocab:
                pin_ids.append(vocab[" "])
        start = len(prompt_ids) + max(0, pin_offset)
        end = min(start + len(pin_ids), len(z[0]) - len(suffix_ids))
        for i, pid in enumerate(pin_ids[: end - start]):
            z[0, start + i] = pid
            committed[0, start + i] = True

    def decode_with_masks(ids):
        out = []
        for i in ids:
            tok = id_to_tok.get(i, "")
            if tok == MASK_TOKEN:
                out.append(mask_placeholder if mask_placeholder is not None else "")
                continue
            if tok in (BOS_TOKEN, EOS_TOKEN, PAD_TOKEN):
                continue
            out.append(tok)
        return "".join(out)

    snapshots = []
    # Ensure progress lasts across steps by reserving a minimum remaining budget.
    total_targets = (~frozen).sum().item()
    reserve_per_step = max(1, int(total_targets / max(steps, 1)))

    for i in range(steps):
        t = steps - i
        temperature = temp_end + (temp_start - temp_end) * (t / steps)

        logits = model(z)
        probs = torch.softmax(logits / temperature, dim=-1)
        conf, tokens = torch.max(probs, dim=-1)

        thr = conf_schedule(i, steps)
        update = (conf >= thr) & (~committed)

        if fill_rate < 1.0 or True:
            # Limit how many tokens get finalized per step (progressive fill).
            eligible = (~committed).squeeze(0)
            eligible_idx = torch.nonzero(eligible, as_tuple=False).squeeze(1)
            if eligible_idx.numel() > 0:
                # Keep some tokens uncommitted until later steps.
                remaining_steps = max(1, steps - i - 1)
                keep_remaining = reserve_per_step * remaining_steps
                max_commit = max(1, eligible_idx.numel() - keep_remaining)
                k = max(1, int(fill_rate * eligible_idx.numel()))
                k = min(k, max_commit)
                conf_vals = conf[0, eligible_idx]
                topk = torch.topk(conf_vals, k=k, largest=True).indices
                chosen = eligible_idx[topk]
                chosen_mask = torch.zeros_like(update, dtype=torch.bool)
                chosen_mask[0, chosen] = True
                update = update & chosen_mask

        # Apply updates; low confidence gets masked again.
        z = torch.where(update, tokens, z)
        committed = committed | update
        z = torch.where(~committed, torch.full_like(z, mask_id), z)
        if return_steps:
            if mask_placeholder is not None:
                snapshots.append(decode_with_masks(z[0].tolist()))
            else:
                snapshots.append(decode(z[0].tolist(), id_to_tok))

    out = decode(z[0].tolist(), id_to_tok)
    if return_steps:
        return out, snapshots
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--target-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()

    vocab = load_json(args.vocab)
    with open(args.model.replace("model.pt", "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = TinyDiffusionLM(
        cfg["vocab_size"], cfg["model_dim"], cfg["layers"], cfg["heads"], cfg["seq_len"]
    )
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()

    if args.prefix is not None and args.suffix is not None:
        out = diffuse_generate(
            model, vocab, "", args.target_len, args.steps, prefix=args.prefix, suffix=args.suffix
        )
    else:
        out = diffuse_generate(model, vocab, args.prompt, args.target_len, args.steps)

    print(out)


if __name__ == "__main__":
    main()
