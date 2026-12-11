#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "scikit-learn>=1.4",
#     "joblib>=1.3",
# ]
# ///
"""Export the Bag-of-Words detector to the compact binary that `docs/index.html` loads.

The scikit-learn pipeline (word 1-2g + char_wb 3-5g TF-IDF -> L2 logistic
regression, 2.46M features) is flattened into one open-addressing hash table so
the browser needs no vocabulary strings, no parsing step, and ~26 MiB of RAM:

    "WBOW" | uint32 header_len | uint32 slots | header JSON | fp: uint32[slots] | idf: uint16[slots] | coef: int16[slots]

  - Each n-gram is hashed (UTF-16 code units, two 32-bit streams) to a home slot
    and a 32-bit fingerprint. Lookups probe linearly from the home slot until
    they hit the fingerprint (found) or an empty slot, `fp == 0` (unknown n-gram).
    The table has slack at the end so probes never wrap around.
  - `idf = q * idf_scale` and `coef = sign(q) * (q / 32767)**2 * coef_max`
    (square-root companding keeps the many small weights precise).
  - Everything is little-endian, then gzipped; the page inflates it with
    `DecompressionStream`.

The hash here must stay in lockstep with `hashing` in `index.html`; `test.mjs`
checks the page's scores against the scikit-learn scores saved by this script.

Usage (from the repo root; downloads the release weights on first run):
  uv run docs/build_model.py
  node docs/test.mjs
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
M32 = np.uint64(0xFFFFFFFF)
LOAD_FACTOR = 0.8


def load_standalone():
    """Import `standalone/predict.py` so export and reference scores share its exact code."""
    spec = importlib.util.spec_from_file_location("wb_standalone", REPO / "standalone" / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fmix32(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(16))
    h = (h * np.uint64(0x85EBCA6B)) & M32
    h = h ^ (h >> np.uint64(13))
    h = (h * np.uint64(0xC2B2AE35)) & M32
    return h ^ (h >> np.uint64(16))


def hash_keys(keys: list[str], seed_a: int, seed_b: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized twin of the page's hash: one pass per character position over all keys."""
    enc = [k.encode("utf-16-le") for k in keys]
    lens = np.fromiter((len(e) >> 1 for e in enc), dtype=np.int64, count=len(enc))
    units = np.frombuffer(b"".join(enc), dtype="<u2").astype(np.uint64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    order = np.argsort(-lens, kind="stable")  # longest first, so position j touches a prefix
    lens_s, starts_s = lens[order], starts[order]
    a = np.full(len(keys), seed_a, dtype=np.uint64)
    b = np.full(len(keys), seed_b, dtype=np.uint64)
    for j in range(int(lens_s[0])):
        k = int(np.searchsorted(-lens_s, -j, side="left"))  # keys longer than j
        c = units[starts_s[:k] + j]
        a[:k] = ((a[:k] ^ c) * np.uint64(0x01000193)) & M32
        rot = ((b[:k] << np.uint64(5)) | (b[:k] >> np.uint64(27))) & M32
        b[:k] = ((rot ^ c) * np.uint64(0x2C1B3C6D)) & M32
    out_a = np.empty_like(a)
    out_b = np.empty_like(b)
    out_a[order], out_b[order] = fmix32(a), fmix32(b)
    out_b[out_b == 0] = 1  # 0 marks an empty slot
    return out_a, out_b


def build_table(home_hash: np.ndarray, fp: np.ndarray, home_slots: int) -> tuple[np.ndarray, int] | None:
    """Place every key by linear probing; return (slot per key, total slots) or None on ambiguity."""
    home = (home_hash % np.uint64(home_slots)).astype(np.int64)
    order = np.argsort(home, kind="stable")
    rank = np.arange(len(home), dtype=np.int64)
    pos_sorted = rank + np.maximum.accumulate(home[order] - rank)  # pos_i = max(home_i, pos_{i-1} + 1)
    pos = np.empty_like(pos_sorted)
    pos[order] = pos_sorted
    total = max(home_slots, int(pos_sorted[-1]) + 1) + 1  # always ends on an empty slot

    # A lookup returns the first slot at or after `home` holding the key's fingerprint, so two
    # keys sharing a fingerprint must not sit inside each other's probe run.
    by_fp = np.argsort(fp, kind="stable")
    dup = np.flatnonzero(fp[by_fp][1:] == fp[by_fp][:-1])
    for d in dup:
        lo = hi = int(d)
        while lo > 0 and fp[by_fp[lo - 1]] == fp[by_fp[d]]:
            lo -= 1
        while hi + 1 < len(by_fp) and fp[by_fp[hi + 1]] == fp[by_fp[d]]:
            hi += 1
        group = by_fp[lo : hi + 1]
        for x in group:
            for y in group:
                if x != y and home[x] <= pos[y] < pos[x]:
                    return None
    return pos, total


def extract_samples() -> list[dict]:
    """Pull the human / AI excerpts printed in `results/*.md` to use as parity test texts."""
    out = []
    for f in sorted((REPO / "results").glob("*.md")):
        lines = f.read_text(encoding="utf-8").split("\n")
        i = 0
        while i < len(lines):
            m = re.match(r"\*\*(Human|AI Mirror)[^*]*\*\*", lines[i])
            if m and i + 1 < len(lines) and lines[i + 1].startswith(">"):
                j, buf = i + 1, []
                while j < len(lines) and lines[j].startswith(">"):
                    buf.append(lines[j][1:].lstrip(" "))
                    j += 1
                out.append({"source": f.name, "label": "human" if m.group(1) == "Human" else "ai", "text": "\n".join(buf).strip()})
                i = j
            else:
                i += 1
    return out


def reference(sp, pipe, text: str) -> dict:
    """Score one text exactly as `standalone/predict.py --model bow` does (v3 settings)."""
    base = sp.normalize_text(text, mask_digits=False, collapse_whitespace=True)
    wins = sp.make_windows(base)
    norm = [sp.normalize_text(w[2], mask_digits=True, collapse_whitespace=True) for w in wins]
    probs = [float(p) for p in pipe.predict_proba(norm)[:, 1]]
    return {"n_words": len(base.split()), "windows": [[s, e, p] for (s, e, _), p in zip(wins, probs)]}


def build_test_vectors(sp, pipe, out_path: Path) -> None:
    samples = extract_samples()
    human = [s for s in samples if s["label"] == "human"]
    ai = [s for s in samples if s["label"] == "ai"]
    texts = [s["text"] for s in samples[::5]]
    # Long documents exercise the sliding windows: all-human, all-AI, and interleaved.
    texts.append("\n\n".join(s["text"] for s in human[:12]))
    texts.append("\n\n".join(s["text"] for s in ai[:9]))
    texts.append("\n\n".join(s["text"] for pair in zip(human[12:24], ai[9:21]) for s in pair))
    texts.append(" ".join(s["text"] for s in human[24:27]))  # 2-3 windows, no paragraph breaks
    # Normalization and tokenizer edge cases (PDF artifacts, Unicode classes, astral characters).
    texts += [
        "The re-\nsults were sig-\n  nificant.12 However,3 the au-\nthors note that p<0.05 in 1,234.5 cases.See Table 2.Next we’ll “quote” ``this'' and [a link](_URL_3_) plus _URL_12_ here.",
        "Naïve café résumé — coöperate; ﬁnancial ﬂow, x² + ½ ① ٣٤٥ items. İstanbul ΟΔΥΣΣΕΥΣ said \U0001F600 ok \U0001D4D7ello áb.",
        "Tabs\tand\x0bvertical\x0cfeeds\x1cand\x85next line　ideographic nbsp  double  spaces \n\n\n\n end",
        "a b c. I do. Oh! x_y_z 3.14 1,000,000 a.Bc.De e.g.Xy ok",
        "word",
    ]
    vectors = [{"text": t, **reference(sp, pipe, t)} for t in texts]
    out_path.write_text(json.dumps(vectors, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"Wrote {len(vectors)} test vectors -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the BoW detector for the in-browser tool.")
    ap.add_argument("--version", default="v3", help="Release key in standalone/predict.py VERSION_SPECS")
    ap.add_argument("--out", type=Path, default=HERE / "bow.bin.gz")
    ap.add_argument("--test-vectors", type=Path, default=HERE / "test_vectors.json")
    args = ap.parse_args()

    import joblib

    sp = load_standalone()
    weights_p = sp.resolve_asset(args.version, "bow", "weights", sp.DEFAULT_CACHE_DIR)
    meta = json.loads(sp.resolve_asset(args.version, "bow", "meta", sp.DEFAULT_CACHE_DIR).read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = joblib.load(weights_p)
    union, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
    parts = dict(union.transformer_list)
    word, char = parts["word"], parts["char"]
    # The page hard-codes these analyzer settings; refuse to export anything else.
    assert (word.analyzer, word.ngram_range, word.lowercase, word.token_pattern) == ("word", (1, 2), True, r"(?u)\b\w+\b")
    assert (char.analyzer, char.ngram_range, char.lowercase) == ("char_wb", (3, 5), False)
    for v in (word, char):
        assert v.sublinear_tf and v.use_idf and v.norm == "l2" and not v.binary and v.strip_accents is None
    assert union.transformer_weights is None and meta["mask_digits"] and meta["collapse_whitespace"]

    coef_all = clf.coef_[0]
    n_word = len(word.vocabulary_)
    keys = {
        "word": sorted(word.vocabulary_, key=word.vocabulary_.get),
        "char": sorted(char.vocabulary_, key=char.vocabulary_.get),
    }
    idf = np.concatenate([word.idf_, char.idf_])
    assert len(idf) == len(coef_all) and coef_all.shape == (n_word + len(char.vocabulary_),)
    n = len(idf)
    home_slots = int(np.ceil(n / LOAD_FACTOR))

    for attempt in range(16):
        seeds = {"word": [0x811C9DC5 + attempt, 0x1B873593 + attempt], "char": [0x4F6CDD1D + attempt, 0x6A09E667 + attempt]}
        ha, hb = zip(*(hash_keys(keys[p], *seeds[p]) for p in ("word", "char")))
        home_hash, fp = np.concatenate(ha), np.concatenate(hb)
        built = build_table(home_hash, fp, home_slots)
        if built is not None:
            break
    else:
        raise SystemExit("Could not find a collision-free seed.")
    pos, total = built

    idf_scale = float(idf.max()) / 65535.0
    coef_max = float(np.abs(coef_all).max())
    t_fp = np.zeros(total, dtype="<u4")
    t_idf = np.zeros(total, dtype="<u2")
    t_coef = np.zeros(total, dtype="<i2")
    t_fp[pos] = fp.astype(np.uint32)
    t_idf[pos] = np.rint(idf / idf_scale).astype(np.uint16)
    t_coef[pos] = (np.sign(coef_all) * np.rint(np.sqrt(np.abs(coef_all) / coef_max) * 32767)).astype(np.int16)

    header = {
        "format": 1,
        "name": Path(weights_p).stem,
        "release": sp.VERSION_SPECS[args.version]["tag"],
        "source_sha256": hashlib.sha256(Path(weights_p).read_bytes()).hexdigest(),
        "features": n,
        "home_slots": home_slots,
        "slots": total,
        "seeds": seeds,
        "intercept": float(clf.intercept_[0]),
        "idf_scale": idf_scale,
        "coef_max": coef_max,
        "thresholds": meta["thresholds"],
        "dev_metrics": meta.get("dev_metrics", {}),
    }
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hj += b" " * (-len(hj) % 4)  # keep the uint32 table 4-byte aligned after the 12-byte prefix
    prefix = b"WBOW" + len(hj).to_bytes(4, "little") + total.to_bytes(4, "little")
    blob = prefix + hj + t_fp.tobytes() + t_idf.tobytes() + t_coef.tobytes()
    with args.out.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as gz:
        gz.write(blob)
    probe = float(np.mean(pos - (home_hash % np.uint64(home_slots)).astype(np.int64))) + 1
    print(f"{header['name']}: {n:,} features in {total:,} slots (seed attempt {attempt}, mean probe {probe:.2f})")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB gzipped, {len(blob) / 2**20:.1f} MiB in memory)")

    if args.test_vectors:
        build_test_vectors(sp, pipe, args.test_vectors)


if __name__ == "__main__":
    main()
