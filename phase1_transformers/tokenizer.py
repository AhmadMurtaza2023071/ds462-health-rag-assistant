"""
A simple word-level tokenizer written from scratch (no HuggingFace tokenizers).

Why word-level? It is easy to explain in the viva and good enough for toy tasks.
Trade-off: unseen words become [UNK] (a subword/BPE tokenizer would avoid that).
"""
import json
import re
from collections import Counter

SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]"]
# words, numbers (incl. decimals / percentages), or single punctuation marks
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?%?|[^\sa-z\d]")


def basic_tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())


class WordTokenizer:
    def __init__(self, itos=None):
        self.itos = itos or list(SPECIALS)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # special token ids
    pad_id = property(lambda self: self.stoi["[PAD]"])
    unk_id = property(lambda self: self.stoi["[UNK]"])
    bos_id = property(lambda self: self.stoi["[BOS]"])
    eos_id = property(lambda self: self.stoi["[EOS]"])
    cls_id = property(lambda self: self.stoi["[CLS]"])
    sep_id = property(lambda self: self.stoi["[SEP]"])

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, texts, max_vocab=15000, min_freq=2):
        """Keep the `max_vocab` most frequent words that appear at least `min_freq` times."""
        counts = Counter()
        for t in texts:
            counts.update(basic_tokenize(t))
        words = [w for w, c in counts.most_common(max_vocab) if c >= min_freq]
        return cls(list(SPECIALS) + words)

    def encode(self, text, max_len=None, add_cls=False, add_bos=False, add_eos=False):
        ids = [self.stoi.get(w, self.unk_id) for w in basic_tokenize(text)]
        prefix = ([self.cls_id] if add_cls else []) + ([self.bos_id] if add_bos else [])
        suffix = [self.eos_id] if add_eos else []
        if max_len is not None:
            ids = ids[: max_len - len(prefix) - len(suffix)]   # truncate, keep room for specials
        return prefix + ids + suffix

    def decode(self, ids, skip_special=True):
        words = []
        for i in ids:
            tok = self.itos[i] if 0 <= i < len(self.itos) else "[UNK]"
            if tok == "[EOS]" and skip_special:
                break
            if skip_special and tok in SPECIALS:
                continue
            words.append(tok)
        text = " ".join(words)
        return re.sub(r"\s+([.,;:!?%)])", r"\1", text).replace("( ", "(")

    def pad(self, batch_ids, max_len=None):
        """Right-pad a list of id lists to equal length -> list of lists."""
        L = max(len(x) for x in batch_ids) if max_len is None else max_len
        return [x[:L] + [self.pad_id] * (L - len(x[:L])) for x in batch_ids]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
