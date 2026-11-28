#!/usr/bin/env python3
"""Memory-safe, chunked preprocessing for the cross-domain project.

Raw files (never loaded whole):
    data/YELP/train.csv          560k rows, headerless ("class","text")
    data/YELP/test.csv            38k rows, headerless
    data/IMDB/IMDB Dataset.csv    50k rows (review, sentiment)
    data/STEAM/output.csv        201k rows (id, app_id, content, author_id, is_positive)

Outputs (default data/processed/):
    yelp_train.csv  yelp_val.csv  yelp_test.csv
    imdb_val.csv    imdb_test.csv  imdb_test_lengthmatched.csv
    steam_val.csv   steam_test.csv steam_test_lengthmatched.csv steam_test_min5.csv
    split_meta.json

Memory strategy
---------------
* Every CSV is read with pandas `chunksize` (default 20,000 rows).  A chunk is
  cleaned, processed and released before the next one is read.
* Deduplication/conflict detection keeps only a hash -> label dict (one entry
  per unique text), not the texts themselves.
* Sampling uses bounded heaps: each stratum keeps at most k candidate rows,
  where k is the requested sample size (50k for Yelp train).  Rank is a
  deterministic 64-bit value derived from the text hash, so sampling is
  reproducible and does not depend on file order or chunk size.
* No stage materialises the full 560k-row Yelp corpus as a DataFrame.

Cleaning (one function per dataset, selected through a version registry):
    clean_yelp_text / clean_imdb_text / clean_steam_text  (v1, default)
        light, case-preserving: html.unescape, literal "\\n"/"\\r"/"\\t"
        replacement, HTML-tag/URL/e-mail removal, whitespace collapse.
        v1 is identical across domains, so TF-IDF and the frozen encoder see
        the same input.
    *_lexical  (v2)
        optional lexical view: v1 + lowercase + non-alphanumeric removal.
    Use `--cleaner yelp=v1,imdb=v1,steam=v1` (default) or select a different
    version per dataset; `clean_texts(series, dataset, version)` exposes the
    same cleaners for direct use.

Splits and leak control
-----------------------
* Yelp test is the official test.csv; any test text occurring in the full Yelp
  train pool is removed (reported in split_meta.json).
* Target rows whose text occurs in a Yelp split are removed before sampling.
  If IMDb and Steam share a text, IMDb keeps it and Steam drops it.
* IMDb/Steam val sets are audit-only.  Never use them for hyper-parameter
  search, early stopping, thresholds or calibration fitting.
* Length-matched target tests follow the Yelp *train* word-count distribution
  over bins 0-50 / 51-100 / 101-200 / 201-400 / 401+, with an even class split
  inside each bin where possible.  If a bin cannot supply its quota, the matched
  set shrinks and the achieved size is recorded.

Usage
-----
    /home/lhc/miniconda3/envs/DSC5001/bin/python preprocess_data.py
    /home/lhc/miniconda3/envs/DSC5001/bin/python preprocess_data.py --seed 42 --chunk-size 20000
    /home/lhc/miniconda3/envs/DSC5001/bin/python preprocess_data.py --cleaner yelp=v1,imdb=v1,steam=v2
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import html
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_OUT_DIR = DATA_DIR / "processed"

SPLIT_SIZES = {
    "yelp_train": 50_000,
    "yelp_val": 5_000,
    "yelp_test": 5_000,
    "imdb_val": 2_000,
    "imdb_test": 5_000,
    "steam_val": 2_000,
    "steam_test": 5_000,
}
LENGTH_MATCHED_SIZE = 5_000
LENGTH_BINS = [0, 50, 100, 200, 400, float("inf")]
LENGTH_LABELS = ["0-50", "51-100", "101-200", "201-400", "401+"]
STEAM_MIN_WORDS = 5

YELP_LABEL_MAP = {"1": 0, "2": 1}
SENTIMENT_MAP = {"negative": 0, "positive": 1}

# Tag pattern anchored on a letter avoids pathological scans over "<3<3<3..."
# (common in Steam reviews).  URL/email patterns are bounded, and the email
# pattern avoids the quadratic "\S+@\S+" form on very long unbroken strings.
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^<>]{0,500}>")
URL_RE = re.compile(r"https?://\S{1,2000}|www\.\S{1,2000}", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
LEXICAL_RE = re.compile(r"[^a-z0-9\s]")

SPLIT_ROLES = {
    "yelp_train": "source train",
    "yelp_val": "source validation (model selection)",
    "yelp_test": "source in-domain test",
    "imdb_val": "target audit pool (never used for model selection)",
    "imdb_test": "target cross-domain test",
    "imdb_test_lengthmatched": "target test, length-matched to Yelp train",
    "steam_val": "target audit pool (never used for model selection)",
    "steam_test": "target cross-domain test",
    "steam_test_lengthmatched": "target test, length-matched to Yelp train",
    "steam_test_min5": "target test, reviews with >= 5 words",
}


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------
def is_missing(value) -> bool:
    """Fast NaN/None check for scalar CSV values (avoids pd.isna overhead)."""
    return value is None or (isinstance(value, float) and value != value)


# --------------------------------------------------------------------------
# cleaning: shared primitives + one selectable function per dataset
# --------------------------------------------------------------------------
def _clean_common(
    value,
    *,
    literal_newlines: bool = True,
    strip_tags: bool = True,
    strip_urls: bool = True,
    strip_emails: bool = True,
) -> str:
    """Light, case-preserving normalisation shared by the v1 cleaners.

    Flags exist so each dataset cleaner can be changed independently without
    touching the other two.  With the default flags every dataset receives the
    same treatment, which is what the fairness protocol requires for reported
    experiments.
    """
    if is_missing(value):
        return ""
    text = str(value)
    if "&" in text:
        text = html.unescape(text)
    if literal_newlines and "\\" in text:
        text = (
            text.replace("\\r\\n", " ")
            .replace("\\n", " ")
            .replace("\\r", " ")
            .replace("\\t", " ")
        )
    if strip_tags and "<" in text:
        text = HTML_TAG_RE.sub(" ", text)
    if strip_urls and ("://" in text or "www." in text):
        text = URL_RE.sub(" ", text)
    if strip_emails and "@" in text:
        text = EMAIL_RE.sub(" ", text)
    # split()/join is C-speed and collapses all whitespace, replacing \s+.
    return " ".join(text.split())


def _lexical(text: str) -> str:
    """Lowercase and keep only alphanumerics (optional TF-IDF-style view)."""
    return " ".join(LEXICAL_RE.sub(" ", text.lower()).split())


# ---- v1: light cleaning (default; shared normalisation) -------------------
def clean_yelp_text(value) -> str:
    """Yelp, v1: light cleaning.

    The Yelp CSV stores line breaks as the two characters ``\\n``, so literal
    newline unescaping matters here.  HTML, URLs and e-mails are removed; case
    and punctuation are kept (TfidfVectorizer lowercases on its own).
    """
    return _clean_common(value)


def clean_imdb_text(value) -> str:
    """IMDb, v1: light cleaning.

    IMDb reviews carry ``<br />`` markup and HTML entities.  Tags, entities,
    URLs and e-mails are removed; case and punctuation are kept.
    """
    return _clean_common(value)


def clean_steam_text(value) -> str:
    """Steam, v1: light cleaning.

    Steam reviews contain real (quoted) newlines, URLs, emoticons such as
    ``<3`` and heavy duplication.  Whitespace is collapsed and URLs/e-mails
    removed; ``<3`` survives because HTML tags must start with a letter.
    """
    return _clean_common(value)


# ---- v2: lexical cleaning (optional; for TF-IDF-style diagnostics) --------
def clean_yelp_text_lexical(value) -> str:
    """Yelp, v2: v1 + lowercase + non-alphanumeric removal."""
    return _lexical(clean_yelp_text(value))


def clean_imdb_text_lexical(value) -> str:
    """IMDb, v2: v1 + lowercase + non-alphanumeric removal."""
    return _lexical(clean_imdb_text(value))


def clean_steam_text_lexical(value) -> str:
    """Steam, v2: v1 + lowercase + non-alphanumeric removal (drops emoticons)."""
    return _lexical(clean_steam_text(value))


CLEANERS: dict[str, dict[str, Callable]] = {
    "yelp": {"v1": clean_yelp_text, "v2": clean_yelp_text_lexical},
    "imdb": {"v1": clean_imdb_text, "v2": clean_imdb_text_lexical},
    "steam": {"v1": clean_steam_text, "v2": clean_steam_text_lexical},
}


def resolve_cleaner(dataset: str, version: str = "v1") -> Callable:
    """Return the cleaning function for one dataset/version."""
    if dataset not in CLEANERS:
        raise ValueError(
            f"unknown dataset {dataset!r}; choose from {sorted(CLEANERS)}"
        )
    versions = CLEANERS[dataset]
    if version not in versions:
        raise ValueError(
            f"unknown cleaner version {version!r} for {dataset}; "
            f"choose from {sorted(versions)}"
        )
    return versions[version]


def clean_texts(values, dataset: str, version: str = "v1"):
    """Clean a pandas Series or a list of raw texts for one dataset.

    Example:
        clean_texts(df["content"], "steam", version="v1")
    """
    cleaner = resolve_cleaner(dataset, version)
    if isinstance(values, pd.Series):
        return values.map(cleaner)
    return [cleaner(v) for v in values]


def parse_cleaner_arg(spec: str) -> dict[str, str]:
    """Parse 'yelp=v1,imdb=v1,steam=v2' into {dataset: version}."""
    versions = {name: "v1" for name in CLEANERS}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"invalid --cleaner item {item!r}; expected dataset=version"
            )
        name, version = (part.strip() for part in item.split("=", 1))
        name = name.lower()
        if name not in CLEANERS:
            raise ValueError(
                f"unknown dataset {name!r}; choose from {sorted(CLEANERS)}"
            )
        if version not in CLEANERS[name]:
            raise ValueError(
                f"unknown cleaner version {version!r} for {name}; "
                f"choose from {sorted(CLEANERS[name])}"
            )
        versions[name] = version
    return versions


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def rank_key(h: str, seed: int) -> int:
    """Deterministic uniform 64-bit rank for a text hash."""
    return int(h[:16], 16) ^ seed


def length_bin(n_words: int) -> str:
    if n_words <= 50:
        return "0-50"
    if n_words <= 100:
        return "51-100"
    if n_words <= 200:
        return "101-200"
    if n_words <= 400:
        return "201-400"
    return "401+"


def file_info(path: Path) -> dict:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": path.relative_to(PROJECT_DIR).as_posix(),
        "size_bytes": stat.st_size,
        "md5": digest.hexdigest(),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------
# chunked readers
# --------------------------------------------------------------------------
def iter_raw(path: Path, kind: str, chunk_size: int):
    """Yield (texts, labels, extras, offset) one chunk at a time."""
    offset = 0
    if kind == "yelp":
        reader = pd.read_csv(
            path,
            header=None,
            names=["raw_label", "raw_text"],
            usecols=[0, 1],
            dtype=str,
            chunksize=chunk_size,
        )
        for chunk in reader:
            texts = chunk["raw_text"].tolist()
            labels = chunk["raw_label"].str.strip().map(YELP_LABEL_MAP).tolist()
            yield texts, labels, None, offset
            offset += len(chunk)
    elif kind == "imdb":
        reader = pd.read_csv(
            path, usecols=["review", "sentiment"], chunksize=chunk_size
        )
        for chunk in reader:
            texts = chunk["review"].tolist()
            labels = (
                chunk["sentiment"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(SENTIMENT_MAP)
                .tolist()
            )
            yield texts, labels, None, offset
            offset += len(chunk)
    elif kind == "steam":
        reader = pd.read_csv(
            path, usecols=["content", "is_positive", "app_id"], chunksize=chunk_size
        )
        for chunk in reader:
            texts = chunk["content"].tolist()
            labels = (
                chunk["is_positive"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(SENTIMENT_MAP)
                .tolist()
            )
            extra = chunk["app_id"].tolist()
            yield texts, labels, extra, offset
            offset += len(chunk)
    else:
        raise ValueError(kind)


# --------------------------------------------------------------------------
# pass A: statistics, dedup bookkeeping, conflict detection
# --------------------------------------------------------------------------
def scan_dataset(
    path: Path,
    kind: str,
    chunk_size: int,
    excluded=None,
    excluded2=None,
    track_bins: bool = False,
    cleaner: Callable | None = None,
):
    """Stream once and return (seen, conflicts, stats, bin_counts).

    seen        hash -> first observed label (one entry per unique text)
    conflicts   hashes whose occurrences carry both labels
    stats       row-level counts used in split_meta.json
    bin_counts  (length bin, label) -> number of first occurrences

    `cleaner` selects the dataset cleaner (default: that dataset's v1).
    """
    if cleaner is None:
        cleaner = resolve_cleaner(kind, "v1")
    seen: dict[str, int] = {}
    dup_counts: dict[str, int] = {}
    conflicts: set[str] = set()
    conflict_occ: dict[str, int] = {}
    bin_counts: dict[tuple[str, int], int] = defaultdict(int)
    c = Counter()

    for texts, labels, extras, offset in iter_raw(path, kind, chunk_size):
        c["raw_rows"] += len(texts)
        for raw, lab in zip(texts, labels):
            if is_missing(raw):
                c["missing_text"] += 1
                continue
            if is_missing(lab):
                c["unmapped_labels"] += 1
                continue
            text = cleaner(raw)
            if not text:
                c["empty_after_cleaning"] += 1
                continue
            h = text_hash(text)
            if excluded is not None and h in excluded:
                c["overlap_rows"] += 1
                continue
            if excluded2 is not None and h in excluded2:
                c["overlap2_rows"] += 1
                continue
            c["eligible_rows"] += 1

            if h in conflicts:
                conflict_occ[h] += 1
                continue
            prev = seen.get(h)
            if prev is None:
                seen[h] = int(lab)
                if track_bins:
                    bin_counts[(length_bin(text.count(" ") + 1), int(lab))] += 1
            elif prev == int(lab):
                dup_counts[h] = dup_counts.get(h, 0) + 1
            else:
                conflicts.add(h)
                conflict_occ[h] = 1 + dup_counts.pop(h, 0) + 1

    conflict_rows = sum(conflict_occ.values())
    duplicate_rows = sum(dup_counts.values())
    eligible = c["eligible_rows"]
    unique = len(seen)
    groups = len(conflicts)
    expected = unique + duplicate_rows + (conflict_rows - groups)
    if expected != eligible:
        raise RuntimeError(
            f"dedup bookkeeping mismatch for {path.name}: "
            f"eligible={eligible} expected={expected}"
        )

    rows_after_dedup = unique - groups
    stats = {
        "raw_rows": int(c["raw_rows"]),
        "missing_text": int(c["missing_text"]),
        "unmapped_labels": int(c["unmapped_labels"]),
        "empty_after_cleaning": int(c["empty_after_cleaning"]),
        "overlap_rows": int(c["overlap_rows"]),
        "overlap2_rows": int(c["overlap2_rows"]),
        "eligible_rows": int(eligible),
        "unique_texts": int(unique),
        "conflicting_label_groups": int(groups),
        "conflicting_label_rows_dropped": int(conflict_rows),
        "duplicate_rows_dropped": int(duplicate_rows),
        "rows_after_dedup": int(rows_after_dedup),
        "duplicate_rate_before": round(
            (eligible - rows_after_dedup) / eligible, 4
        )
        if eligible
        else 0.0,
    }
    return seen, conflicts, stats, bin_counts


# --------------------------------------------------------------------------
# bounded top-k sampling
# --------------------------------------------------------------------------
def push_topk(heap, cap: int, key: int, h: str, payload: tuple) -> None:
    """Keep the `cap` smallest keys; heap items are (-key, h, payload)."""
    if cap <= 0:
        return
    item = (-key, h, payload)
    if len(heap) < cap:
        heapq.heappush(heap, item)
    elif key < -heap[0][0]:
        heapq.heapreplace(heap, item)


def ordered(heap):
    """Return heap items sorted by key ascending (ties by hash)."""
    return sorted(heap, key=lambda e: (-e[0], e[1]))


def sample_stream(
    path: Path,
    kind: str,
    chunk_size: int,
    conflicts: set[str],
    seed: int,
    excluded=None,
    excluded2=None,
    per_class_cap: int | None = None,
    per_bin_caps: dict[str, int] | None = None,
    cleaner: Callable | None = None,
):
    """Second streaming pass: keep bounded top-k candidates per stratum."""
    if cleaner is None:
        cleaner = resolve_cleaner(kind, "v1")
    class_heaps = {0: [], 1: []} if per_class_cap is not None else None
    bin_heaps: dict[tuple[str, int], list] = defaultdict(list)
    emitted: set[str] = set()

    for texts, labels, extras, offset in iter_raw(path, kind, chunk_size):
        for i, (raw, lab) in enumerate(zip(texts, labels)):
            if is_missing(raw) or is_missing(lab):
                continue
            text = cleaner(raw)
            if not text:
                continue
            h = text_hash(text)
            if excluded is not None and h in excluded:
                continue
            if excluded2 is not None and h in excluded2:
                continue
            if h in conflicts or h in emitted:
                continue
            emitted.add(h)

            n_words = text.count(" ") + 1
            key = rank_key(h, seed)
            app_id = extras[i] if extras is not None else None
            payload = (text, int(lab), offset + i, n_words, len(text), app_id)

            if class_heaps is not None:
                push_topk(class_heaps[int(lab)], per_class_cap, key, h, payload)
            if per_bin_caps is not None:
                b = length_bin(n_words)
                cap = per_bin_caps.get(b, 0)
                if cap > 0:
                    push_topk(bin_heaps[(b, int(lab))], cap, key, h, payload)

    return class_heaps, bin_heaps


def to_records(entries) -> list[tuple]:
    """(h, text, label, source_index, n_words, n_chars, app_id)"""
    out = []
    for _, h, p in entries:
        out.append((h, p[0], p[1], p[2], p[3], p[4], p[5]))
    return out


def finalize_train_val(heaps, train_per_class: int, val_per_class: int):
    train, val = [], []
    for lab in (0, 1):
        items = ordered(heaps[lab])
        if len(items) < train_per_class + val_per_class:
            print(
                f"    WARNING: class {lab} pool has {len(items)} rows, "
                f"wanted {train_per_class + val_per_class}"
            )
        train.extend(items[:train_per_class])
        val.extend(items[train_per_class : train_per_class + val_per_class])
    return to_records(train), to_records(val)


def finalize_one(heaps, per_class: int, name: str):
    entries = []
    for lab in (0, 1):
        items = ordered(heaps[lab])
        if len(items) < per_class:
            print(f"    WARNING: {name} class {lab} only {len(items)} rows")
        entries.extend(items[:per_class])
    return to_records(entries)


def finalize_test_val(heaps, test_per_class: int, val_per_class: int, name: str):
    test, val = [], []
    for lab in (0, 1):
        items = ordered(heaps[lab])
        if len(items) < test_per_class + val_per_class:
            print(
                f"    WARNING: {name} class {lab} only {len(items)} rows, "
                f"wanted {test_per_class + val_per_class}"
            )
        test.extend(items[:test_per_class])
        val.extend(items[test_per_class : test_per_class + val_per_class])
    return to_records(test), to_records(val)


def finalize_matched(bin_heaps, quotas: dict[str, int]):
    entries = []
    per_bin = {}
    for b in LENGTH_LABELS:
        d = int(quotas.get(b, 0))
        if d <= 0:
            continue
        neg = ordered(bin_heaps.get((b, 0), []))
        pos = ordered(bin_heaps.get((b, 1), []))
        want_neg = d // 2
        want_pos = d - want_neg
        if len(neg) >= want_neg and len(pos) >= want_pos:
            pick_neg, pick_pos = neg[:want_neg], pos[:want_pos]
        elif len(neg) < want_neg:
            pick_neg = neg
            pick_pos = pos[: min(len(pos), d - len(neg))]
        else:
            pick_pos = pos
            pick_neg = neg[: min(len(neg), d - len(pos))]
        entries.extend(pick_neg + pick_pos)
        per_bin[b] = {
            "target": d,
            "achieved": len(pick_neg) + len(pick_pos),
            "negative": len(pick_neg),
            "positive": len(pick_pos),
        }
    return to_records(entries), per_bin


def _allocate_counts(props: np.ndarray, size: int) -> np.ndarray:
    raw = props * size
    base = np.floor(raw).astype(int)
    short = size - int(base.sum())
    if short > 0:
        order = np.argsort(-(raw - base))
        base[order[:short]] += 1
    return base


def plan_matched(props: pd.Series, avail: dict[str, int], requested: int):
    p = np.array([float(props.get(b, 0.0)) for b in LENGTH_LABELS])
    p = p / p.sum() if p.sum() > 0 else p
    caps = [avail[b] / p[i] for i, b in enumerate(LENGTH_LABELS) if p[i] > 0]
    size = min(requested, int(np.floor(min(caps)))) if caps else 0
    counts = _allocate_counts(p, size) if size > 0 else np.zeros(len(p), dtype=int)
    while size > 0 and any(
        counts[i] > avail[LENGTH_LABELS[i]] for i in range(len(counts))
    ):
        size -= 1
        counts = _allocate_counts(p, size)
    quotas = {b: int(counts[i]) for i, b in enumerate(LENGTH_LABELS)}
    return size, quotas, {b: round(float(p[i]), 4) for i, b in enumerate(LENGTH_LABELS)}


# --------------------------------------------------------------------------
# frames, stats, output
# --------------------------------------------------------------------------
def make_df(records, kind: str) -> pd.DataFrame:
    df = pd.DataFrame(
        records,
        columns=["h", "text", "label", "source_index", "n_words", "n_chars", "app_id"],
    )
    if kind != "steam":
        df = df.drop(columns=["app_id"])
    df["bin"] = df["n_words"].map(length_bin)
    return df


def split_stats(df: pd.DataFrame) -> dict:
    bins = df["bin"].value_counts().reindex(LENGTH_LABELS).fillna(0).astype(int)
    n = len(df)
    return {
        "n": int(n),
        "positive": int((df["label"] == 1).sum()),
        "negative": int((df["label"] == 0).sum()),
        "positive_ratio": round(float((df["label"] == 1).mean()), 4) if n else 0.0,
        "mean_words": round(float(df["n_words"].mean()), 2) if n else 0.0,
        "median_words": float(df["n_words"].median()) if n else 0.0,
        "p90_words": round(float(df["n_words"].quantile(0.90)), 2) if n else 0.0,
        "mean_chars": round(float(df["n_chars"].mean()), 2) if n else 0.0,
        "length_bins": {k: int(v) for k, v in bins.items()},
        "length_bin_props": {k: round(float(v) / n, 4) for k, v in bins.items() if n},
    }


def save_split(df: pd.DataFrame, path: Path) -> None:
    cols = ["text", "label", "n_words", "n_chars", "source_index"]
    if "app_id" in df.columns:
        cols.append("app_id")
    df[cols].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def print_summary(report: dict) -> None:
    print()
    print("Split summary")
    header = (
        f"{'split':28s} {'N':>6s} {'pos':>6s} {'neg':>6s} "
        f"{'mean_w':>7s} {'med_w':>6s} {'p90_w':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, s in report["splits"].items():
        print(
            f"{name:28s} {s['n']:6d} {s['positive']:6d} {s['negative']:6d} "
            f"{s['mean_words']:7.1f} {s['median_words']:6.0f} {s['p90_words']:7.1f}"
        )
    print()
    for name, d in report["datasets"].items():
        print(
            f"{name:12s} raw={d['raw_rows']:6d} missing={d['missing_text']:4d} "
            f"empty={d['empty_after_cleaning']:4d} overlap={d['overlap_rows']:4d} "
            f"dups={d['duplicate_rows_dropped']:6d} "
            f"label_conflicts={d['conflicting_label_rows_dropped']:5d} "
            f"after_dedup={d['rows_after_dedup']:6d}"
        )


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunked preprocessing for Yelp/IMDb/Steam cross-domain splits."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--cleaner",
        default="yelp=v1,imdb=v1,steam=v1",
        help=(
            "per-dataset cleaning version, comma-separated dataset=version "
            "(default: yelp=v1,imdb=v1,steam=v1). "
            "v1 = light, case/punctuation preserved; "
            "v2 = lexical, lowercased with non-alphanumerics removed."
        ),
    )
    args = parser.parse_args()

    try:
        cleaner_versions = parse_cleaner_arg(args.cleaner)
    except ValueError as exc:
        parser.error(str(exc))
    cleaners = {
        name: resolve_cleaner(name, version)
        for name, version in cleaner_versions.items()
    }

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    chunk_size = args.chunk_size
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}")

    paths = {
        "yelp_train": DATA_DIR / "YELP" / "train.csv",
        "yelp_test": DATA_DIR / "YELP" / "test.csv",
        "imdb": DATA_DIR / "IMDB" / "IMDB Dataset.csv",
        "steam": DATA_DIR / "STEAM" / "output.csv",
    }
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(p)

    report: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "chunk_size": chunk_size,
        "config": {
            "split_sizes": SPLIT_SIZES,
            "length_matched_size": LENGTH_MATCHED_SIZE,
            "length_bins": LENGTH_LABELS,
            "steam_min_words": STEAM_MIN_WORDS,
            "label_mapping": {
                "yelp": "1 -> 0 (negative), 2 -> 1 (positive)",
                "imdb": "negative -> 0, positive -> 1",
                "steam": "Negative -> 0, Positive -> 1 (recommendation polarity)",
            },
            "cleaning": (
                "per-dataset functions in CLEANERS; v1 = html.unescape, replace "
                "literal \\\\n/\\\\r/\\\\t, strip HTML tags/URLs/e-mails, collapse "
                "whitespace, keep case and punctuation; v2 = v1 + lowercase + "
                "non-alphanumeric removal"
            ),
            "cleaner_versions": cleaner_versions,
            "cleaner_note": (
                "v1 is recommended for all reported experiments (same normalisation "
                "across domains); v2 is a lexical diagnostic view. Use the same "
                "version for all three datasets when comparing results."
            ),
            "sampling": (
                "class-balanced top-k by deterministic hash rank; "
                "length-matched sets follow yelp_train word-count bin proportions"
            ),
            "yelp_test_source": "official data/YELP/test.csv (not sampled from train.csv)",
            "leak_control": (
                "target rows whose text occurs in any Yelp split are dropped; "
                "Steam rows overlapping IMDb splits are dropped; Yelp test rows "
                "overlapping the full Yelp train pool are dropped"
            ),
            "target_validation_role": (
                "imdb_val / steam_val are audit-only and must never be used for "
                "model selection, early stopping, thresholds or calibration"
            ),
            "length_matched_note": (
                "full tests are drawn first from the natural target distribution; "
                "length-matched sets are then drawn from the remaining pool, so "
                "scarce short-length bins (IMDb 0-50) can shrink the matched set"
            ),
        },
        "source_files": {name: file_info(p) for name, p in paths.items()},
        "datasets": {},
        "splits": {},
    }

    # ---------------- Yelp train / val ------------------------------------
    log("scan Yelp train (pass 1/2)")
    train_seen, train_conflicts, train_stats, _ = scan_dataset(
        paths["yelp_train"], "yelp", chunk_size, cleaner=cleaners["yelp"]
    )
    log(
        f"    rows={train_stats['raw_rows']} unique={train_stats['unique_texts']} "
        f"conflicts={train_stats['conflicting_label_groups']}"
    )

    log("sample Yelp train/val (pass 2/2)")
    class_heaps, _ = sample_stream(
        paths["yelp_train"],
        "yelp",
        chunk_size,
        conflicts=train_conflicts,
        seed=seed,
        per_class_cap=SPLIT_SIZES["yelp_train"] // 2
        + SPLIT_SIZES["yelp_val"] // 2,
        cleaner=cleaners["yelp"],
    )
    train_recs, val_recs = finalize_train_val(
        class_heaps,
        SPLIT_SIZES["yelp_train"] // 2,
        SPLIT_SIZES["yelp_val"] // 2,
    )
    yelp_train = make_df(train_recs, "yelp")
    yelp_val = make_df(val_recs, "yelp")
    del class_heaps, train_recs, val_recs
    gc.collect()
    log(f"    train={len(yelp_train)} val={len(yelp_val)}")

    yelp_props = yelp_train["bin"].value_counts(normalize=True)

    # ---------------- Yelp test -------------------------------------------
    log("scan Yelp test (pass 1/2)")
    _, test_conflicts, test_stats, _ = scan_dataset(
        paths["yelp_test"],
        "yelp",
        chunk_size,
        excluded=train_seen,
        cleaner=cleaners["yelp"],
    )
    log(
        f"    rows={test_stats['raw_rows']} "
        f"overlap_with_train_pool={test_stats['overlap_rows']}"
    )

    log("sample Yelp test (pass 2/2)")
    class_heaps, _ = sample_stream(
        paths["yelp_test"],
        "yelp",
        chunk_size,
        conflicts=test_conflicts,
        seed=seed,
        excluded=train_seen,
        per_class_cap=SPLIT_SIZES["yelp_test"] // 2,
        cleaner=cleaners["yelp"],
    )
    test_recs = finalize_one(class_heaps, SPLIT_SIZES["yelp_test"] // 2, "yelp_test")
    yelp_test = make_df(test_recs, "yelp")
    del class_heaps, test_recs, test_conflicts, train_seen, train_conflicts
    gc.collect()
    log(f"    test={len(yelp_test)}")

    yelp_hashes = (
        set(yelp_train["h"]) | set(yelp_val["h"]) | set(yelp_test["h"])
    )
    report["datasets"]["yelp_train"] = train_stats
    report["datasets"]["yelp_test"] = test_stats
    report["length_matching_reference"] = {
        "source": "yelp_train",
        "bin_props": {
            b: round(float(yelp_props.get(b, 0.0)), 4) for b in LENGTH_LABELS
        },
    }

    # ---------------- IMDb target -----------------------------------------
    log("scan IMDb (pass 1/3)")
    _, imdb_conflicts, imdb_stats, imdb_bins = scan_dataset(
        paths["imdb"],
        "imdb",
        chunk_size,
        excluded=yelp_hashes,
        track_bins=True,
        cleaner=cleaners["imdb"],
    )
    imdb_avail = {
        b: int(imdb_bins.get((b, 0), 0) + imdb_bins.get((b, 1), 0))
        for b in LENGTH_LABELS
    }
    planned, quotas, props_used = plan_matched(
        yelp_props, imdb_avail, LENGTH_MATCHED_SIZE
    )
    log(
        f"    eligible={imdb_stats['eligible_rows']} "
        f"overlap_with_yelp={imdb_stats['overlap_rows']} "
        f"matched_plan={planned}"
    )

    log("sample IMDb test/val (pass 2/3)")
    class_heaps, _ = sample_stream(
        paths["imdb"],
        "imdb",
        chunk_size,
        conflicts=imdb_conflicts,
        seed=seed,
        excluded=yelp_hashes,
        per_class_cap=SPLIT_SIZES["imdb_test"] // 2 + SPLIT_SIZES["imdb_val"] // 2,
        cleaner=cleaners["imdb"],
    )
    imdb_test_recs, imdb_val_recs = finalize_test_val(
        class_heaps,
        SPLIT_SIZES["imdb_test"] // 2,
        SPLIT_SIZES["imdb_val"] // 2,
        "imdb",
    )
    imdb_test = make_df(imdb_test_recs, "imdb")
    imdb_val = make_df(imdb_val_recs, "imdb")
    imdb_tv_hashes = set(imdb_test["h"]) | set(imdb_val["h"])
    del class_heaps, imdb_test_recs, imdb_val_recs
    gc.collect()
    log(f"    test={len(imdb_test)} val={len(imdb_val)}")

    log("sample IMDb length-matched test (pass 3/3)")
    _, bin_heaps = sample_stream(
        paths["imdb"],
        "imdb",
        chunk_size,
        conflicts=imdb_conflicts,
        seed=seed,
        excluded=yelp_hashes | imdb_tv_hashes,
        per_bin_caps=quotas,
        cleaner=cleaners["imdb"],
    )
    matched_recs, imdb_per_bin = finalize_matched(bin_heaps, quotas)
    imdb_matched = make_df(matched_recs, "imdb")
    del bin_heaps, matched_recs, imdb_conflicts
    gc.collect()
    log(f"    matched={len(imdb_matched)}")
    if len(imdb_matched) < planned:
        log(
            f"    NOTE: length-matched set shrank to {len(imdb_matched)} "
            f"because short-length bins were partially used by test/val"
        )

    imdb_hashes = imdb_tv_hashes | set(imdb_matched["h"])
    report["datasets"]["imdb"] = imdb_stats
    report["length_matched"] = report.get("length_matched", {})
    report["length_matched"]["imdb_test_lengthmatched"] = {
        "planned_size": int(planned),
        "achieved": int(len(imdb_matched)),
        "quotas": quotas,
        "bin_props_used": props_used,
        "available_by_bin": imdb_avail,
        "per_bin": imdb_per_bin,
    }

    # ---------------- Steam target ----------------------------------------
    log("scan Steam (pass 1/3)")
    _, steam_conflicts, steam_stats, steam_bins = scan_dataset(
        paths["steam"],
        "steam",
        chunk_size,
        excluded=yelp_hashes,
        excluded2=imdb_hashes,
        track_bins=True,
        cleaner=cleaners["steam"],
    )
    steam_avail = {
        b: int(steam_bins.get((b, 0), 0) + steam_bins.get((b, 1), 0))
        for b in LENGTH_LABELS
    }
    planned_s, quotas_s, props_used_s = plan_matched(
        yelp_props, steam_avail, LENGTH_MATCHED_SIZE
    )
    log(
        f"    eligible={steam_stats['eligible_rows']} "
        f"overlap_with_yelp={steam_stats['overlap_rows']} "
        f"overlap_with_imdb={steam_stats['overlap2_rows']} "
        f"matched_plan={planned_s}"
    )

    log("sample Steam test/val (pass 2/3)")
    class_heaps, _ = sample_stream(
        paths["steam"],
        "steam",
        chunk_size,
        conflicts=steam_conflicts,
        seed=seed,
        excluded=yelp_hashes,
        excluded2=imdb_hashes,
        per_class_cap=SPLIT_SIZES["steam_test"] // 2
        + SPLIT_SIZES["steam_val"] // 2,
        cleaner=cleaners["steam"],
    )
    steam_test_recs, steam_val_recs = finalize_test_val(
        class_heaps,
        SPLIT_SIZES["steam_test"] // 2,
        SPLIT_SIZES["steam_val"] // 2,
        "steam",
    )
    steam_test = make_df(steam_test_recs, "steam")
    steam_val = make_df(steam_val_recs, "steam")
    steam_tv_hashes = set(steam_test["h"]) | set(steam_val["h"])
    del class_heaps, steam_test_recs, steam_val_recs
    gc.collect()
    log(f"    test={len(steam_test)} val={len(steam_val)}")

    log("sample Steam length-matched test (pass 3/3)")
    _, bin_heaps = sample_stream(
        paths["steam"],
        "steam",
        chunk_size,
        conflicts=steam_conflicts,
        seed=seed,
        excluded=yelp_hashes | steam_tv_hashes,
        excluded2=imdb_hashes,
        per_bin_caps=quotas_s,
        cleaner=cleaners["steam"],
    )
    steam_matched_recs, steam_per_bin = finalize_matched(bin_heaps, quotas_s)
    steam_matched = make_df(steam_matched_recs, "steam")
    del bin_heaps, steam_matched_recs, steam_conflicts
    gc.collect()
    log(f"    matched={len(steam_matched)}")
    if len(steam_matched) < planned_s:
        log(
            f"    NOTE: length-matched set shrank to {len(steam_matched)} "
            f"because short-length bins were partially used by test/val"
        )

    steam_test_min5 = steam_test[steam_test["n_words"] >= STEAM_MIN_WORDS].copy()
    report["datasets"]["steam"] = steam_stats
    report["length_matched"]["steam_test_lengthmatched"] = {
        "planned_size": int(planned_s),
        "achieved": int(len(steam_matched)),
        "quotas": quotas_s,
        "bin_props_used": props_used_s,
        "available_by_bin": steam_avail,
        "per_bin": steam_per_bin,
    }

    # ---------------- integrity check + write -----------------------------
    splits = {
        "yelp_train": yelp_train,
        "yelp_val": yelp_val,
        "yelp_test": yelp_test,
        "imdb_val": imdb_val,
        "imdb_test": imdb_test,
        "imdb_test_lengthmatched": imdb_matched,
        "steam_val": steam_val,
        "steam_test": steam_test,
        "steam_test_lengthmatched": steam_matched,
        "steam_test_min5": steam_test_min5,
    }
    # steam_test_min5 is by construction a subset of steam_test, so exclude it
    # from the leak check.
    primary = {k: v for k, v in splits.items() if k != "steam_test_min5"}
    all_hashes = [h for df in primary.values() for h in df["h"]]
    n_cross = len(all_hashes) - len(set(all_hashes))
    report["cross_split_duplicate_texts"] = n_cross
    report["steam_test_min5_is_subset_of"] = "steam_test"
    if n_cross:
        print(f"    WARNING: {n_cross} texts appear in more than one split")

    log("write CSVs and split_meta.json")
    for name, df in splits.items():
        out_path = out_dir / f"{name}.csv"
        save_split(df, out_path)
        try:
            rel_path = out_path.relative_to(PROJECT_DIR).as_posix()
        except ValueError:
            rel_path = str(out_path)
        report["splits"][name] = {
            "file": rel_path,
            "role": SPLIT_ROLES[name],
            **split_stats(df),
        }

    try:
        import resource

        report["max_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        )
    except Exception:
        pass

    with open(out_dir / "split_meta.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print_summary(report)
    print()
    print(f"Wrote {len(splits)} CSVs and split_meta.json to {out_dir}")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    if "max_rss_mb" in report:
        print(f"Peak RSS: {report['max_rss_mb']} MB")


if __name__ == "__main__":
    main()
