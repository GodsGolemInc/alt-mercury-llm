import json

PAD_TOKEN = "<PAD>"
MASK_TOKEN = "<MASK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, MASK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_char_vocab(text):
    chars = sorted(set(text))
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode(text, vocab):
    # Allow "<MASK>" sequences in FIM text.
    out = [vocab[BOS_TOKEN]]
    i = 0
    while i < len(text):
        if text.startswith(MASK_TOKEN, i):
            out.append(vocab[MASK_TOKEN])
            i += len(MASK_TOKEN)
            continue
        ch = text[i]
        if ch in vocab:
            out.append(vocab[ch])
        elif " " in vocab:
            out.append(vocab[" "])
        i += 1
    out.append(vocab[EOS_TOKEN])
    return out


def decode(ids, id_to_tok):
    out = []
    for i in ids:
        tok = id_to_tok.get(i, "")
        if tok in SPECIAL_TOKENS:
            continue
        out.append(tok)
    return "".join(out)
