"""Predeclared Phase 1 observations on continuations and fixed contexts."""

from collections import Counter
from itertools import pairwise
import math
import unicodedata

import torch

from ..data import BOS


TERMS = ("藝", "工藝", "美", "民藝", "民衆", "自然", "下手物")
CONTEXTS = ("", "民藝", "工", "工藝の", "その")
KINDS = ("hiragana", "katakana", "kanji", "latin", "digit", "space", "punctuation_symbol", "other")
PANELS = ("legacy", "additional", "all")


def character_kind(char):
    name = unicodedata.name(char, "")
    if name.startswith("HIRAGANA"):
        return "hiragana"
    if name.startswith(("KATAKANA", "HALFWIDTH KATAKANA")):
        return "katakana"
    if name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")):
        return "kanji"
    if name.startswith(("LATIN", "FULLWIDTH LATIN")):
        return "latin"
    if char.isdecimal():
        return "digit"
    if char.isspace():
        return "space"
    if unicodedata.category(char)[0] in "PS":
        return "punctuation_symbol"
    return "other"


def occurrences(text, term):
    return sum(text.startswith(term, i) for i in range(len(text) - len(term) + 1))


def score_sample(sample, training, corpus):
    text = sample["continuation"]
    bigrams = list(pairwise(text))
    return {
        "prompt": sample["prompt"], "seed": sample["seed"],
        "length": len(text), "term_counts": {term: occurrences(text, term) for term in TERMS},
        "kinds": dict(Counter(map(character_kind, text))),
        "distinct_char_ratio": len(set(text)) / len(text),
        "distinct_bigram_ratio": len(set(bigrams)) / len(bigrams) if bigrams else None,
        "train_overlap": training.score(text), "corpus_overlap": corpus.score(text),
    }


def summarize(samples, scores, vocab):
    texts = [s["continuation"] for s in samples]
    frequencies = Counter(char for text in texts for char in text)
    length = sum(map(len, texts))
    n = len(texts)
    if not n or not length:
        raise ValueError("A generation panel must have nonempty continuations")
    kinds = Counter()
    for score in scores:
        kinds.update(score["kinds"])
    terms = {}
    for term in TERMS:
        counts = [s["term_counts"][term] for s in scores]
        terms[term] = {
            "count": sum(counts), "per_1000_characters": 1000 * sum(counts) / length,
            "samples_present": sum(c > 0 for c in counts),
        }
    overlap = {}
    for span in ("train_overlap", "corpus_overlap"):
        items = [s[span] for s in scores]
        windows = sum(item["windows"] for item in items)
        overlap[span] = {
            "maximum_longest_match": max(item["longest_match"] for item in items),
            "eight_char_ratio": sum(item["matching_windows"] for item in items) / windows if windows else None,
        }
    bigram_values = [s["distinct_bigram_ratio"] for s in scores if s["distinct_bigram_ratio"] is not None]
    return {
        "samples": n, "characters": length, "term_counts": terms,
        "kinds": {key: {"count": kinds[key], "ratio": kinds[key] / length} for key in KINDS},
        "mean_distinct_char_ratio": sum(s["distinct_char_ratio"] for s in scores) / n,
        "mean_distinct_bigram_ratio": sum(bigram_values) / len(bigram_values) if bigram_values else None,
        "duplicate_continuations": n - len(set(texts)), "overlap": overlap,
        "vocabulary_frequencies": [frequencies[ch] for ch in vocab.characters],
    }


def divergence(left, right):
    if len(left) != len(right) or not sum(left) or not sum(right):
        raise ValueError("Expected nonempty frequency vectors over the same vocabulary")
    scale_left, scale_right = sum(left), sum(right)
    terms = []
    for a, b in zip(left, right):
        p, q = a / scale_left, b / scale_right
        if p:
            terms.append(p * math.log2(2 * p / (p + q)))
        if q:
            terms.append(q * math.log2(2 * q / (p + q)))
    return min(1.0, max(0.0, math.fsum(terms) / 2))


def token_probe(logits, index, temperature, top_k):
    raw = logits[2:]
    position = index - 2
    value = raw[position]
    rank = 1 + (raw > value).sum().item() + (raw[:position] == value).sum().item()
    logp = torch.log_softmax(raw.double(), dim=0)[position].item()
    values, indices = (raw / temperature).topk(min(top_k, len(raw)))
    match = (indices == position).nonzero()
    sampling_p = values.softmax(dim=-1)[match[0, 0]].item() if match.numel() else 0.0
    return {"rank": rank, "probability": math.exp(logp), "log_probability": logp,
            "in_top_k": bool(match.numel()), "sampling_probability": sampling_p}


@torch.inference_mode()
def probe(model, vocabulary, config):
    model.eval()
    results = []
    for context in CONTEXTS:
        initial = [BOS, *vocabulary.encode(context)]
        cache = {}
        for term in TERMS:
            ids = initial.copy()
            factors = []
            for char in term:
                key = tuple(ids[-model.config.context:])
                if key not in cache:
                    cache[key] = model(torch.tensor([key]))[0, -1]
                index = vocabulary.ids[char]
                factors.append({"character": char, **token_probe(cache[key], index, config.temperature, config.top_k)})
                ids.append(index)
            results.append({
                "context": context, "term": term, "characters": factors,
                "log_probability": math.fsum(item["log_probability"] for item in factors),
                "sampling_probability": math.prod(item["sampling_probability"] for item in factors),
            })
    return results
