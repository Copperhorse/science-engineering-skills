#!/usr/bin/env python3
"""Zero-dependency structural dataset profiler for CSV, TSV, and JSONL files.

Streams input line-by-line to inspect row count, column schemas, inferred types,
missing and sentinel values, exact row duplicates, primary-key duplicates
(separating identical vs. conflicting key records), bounded-memory cardinality,
and numeric quantiles + IQR/MAD outlier counts.

Uses Python standard library only. Suitable for initial EDA triage and
memory-constrained environments before loading data into pandas or Polars.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, TextIO

DEFAULT_STRING_SENTINELS: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "null",
        "none",
        "nan",
        "nil",
        "-",
        "?",
        "unknown",
        "missing",
        "#n/a",
    }
)

DEFAULT_NUMERIC_SENTINELS: frozenset[float] = frozenset(
    {-999.0, -9999.0, -99999.0, 9999.0, 99999.0, 999999.0}
)

ISO_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
BOOL_TOKENS: frozenset[str] = frozenset({"true", "false"})


def redact_pii(value: str, max_len: int = 48) -> str:
    """Mask common PII patterns (emails, SSNs) and truncate long strings."""
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    masked = SSN_RE.sub("[REDACTED_SSN]", masked)
    if len(masked) > max_len:
        return masked[: max_len - 3] + "..."
    return masked


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted float list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


@dataclass
class ColumnStats:
    """Streaming accumulator for a single column."""

    name: str
    max_cardinality_track: int = 50_000
    reservoir_size: int = 20_000
    string_sentinels: frozenset[str] = DEFAULT_STRING_SENTINELS
    numeric_sentinels: frozenset[float] = DEFAULT_NUMERIC_SENTINELS
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    total_count: int = 0
    null_count: int = 0
    sentinel_string_count: int = 0
    sentinel_numeric_count: int = 0
    type_counts: Counter[str] = field(default_factory=Counter)
    value_counts: Counter[str] = field(default_factory=Counter)
    cardinality_capped: bool = False
    pii_like_count: int = 0

    # Welford one-pass numeric stats (excluding null and numeric sentinels)
    num_n: int = 0
    num_mean: float = 0.0
    num_m2: float = 0.0
    num_min: float | None = None
    num_max: float | None = None
    num_zero_count: int = 0
    num_neg_count: int = 0
    num_reservoir: list[float] = field(default_factory=list)

    def _update_numeric(self, val: float) -> None:
        if math.isnan(val) or math.isinf(val):
            self.null_count += 1
            return
        if val in self.numeric_sentinels:
            self.sentinel_numeric_count += 1
            return

        self.num_n += 1
        if val == 0.0:
            self.num_zero_count += 1
        if val < 0.0:
            self.num_neg_count += 1
        if self.num_min is None or val < self.num_min:
            self.num_min = val
        if self.num_max is None or val > self.num_max:
            self.num_max = val

        delta = val - self.num_mean
        self.num_mean += delta / self.num_n
        delta2 = val - self.num_mean
        self.num_m2 += delta * delta2

        if len(self.num_reservoir) < self.reservoir_size:
            self.num_reservoir.append(val)
        else:
            j = self.rng.randint(0, self.num_n - 1)
            if j < self.reservoir_size:
                self.num_reservoir[j] = val

    def _track_value(self, key: str) -> None:
        if key in self.value_counts:
            self.value_counts[key] += 1
        elif len(self.value_counts) < self.max_cardinality_track:
            self.value_counts[key] = 1
        else:
            self.cardinality_capped = True

    def observe(self, raw: Any) -> None:
        self.total_count += 1
        if raw is None:
            self.null_count += 1
            return

        if isinstance(raw, bool):
            self.type_counts["bool"] += 1
            self._track_value("true" if raw else "false")
            return

        if isinstance(raw, int):
            self.type_counts["int"] += 1
            self._track_value(str(raw))
            self._update_numeric(float(raw))
            return

        if isinstance(raw, float):
            if math.isnan(raw):
                self.null_count += 1
                return
            self.type_counts["float"] += 1
            self._track_value(str(raw))
            self._update_numeric(raw)
            return

        text = str(raw)
        stripped = text.strip()
        lowered = stripped.lower()

        if lowered in self.string_sentinels:
            if stripped == "":
                self.null_count += 1
            else:
                self.sentinel_string_count += 1
            return

        if EMAIL_RE.search(stripped) or SSN_RE.search(stripped):
            self.pii_like_count += 1

        self._track_value(stripped)

        if lowered in BOOL_TOKENS:
            self.type_counts["bool"] += 1
            return

        # Attempt integer then float parsing
        try:
            int_val = int(stripped)
            # Preserve leading-zero identifiers (e.g., ZIP codes "02138") as strings
            if len(stripped) > 1 and stripped.startswith("0") and not stripped.startswith("0."):
                self.type_counts["string"] += 1
            else:
                self.type_counts["int"] += 1
                self._update_numeric(float(int_val))
            return
        except ValueError:
            pass

        try:
            float_val = float(stripped)
            if math.isnan(float_val) or math.isinf(float_val):
                self.sentinel_string_count += 1
            else:
                self.type_counts["float"] += 1
                self._update_numeric(float_val)
            return
        except ValueError:
            pass

        if ISO_DATE_RE.match(stripped):
            self.type_counts["iso_datetime"] += 1
        else:
            self.type_counts["string"] += 1

    def inferred_type(self) -> str:
        if not self.type_counts:
            return "all_null_or_sentinel"
        types = set(self.type_counts.keys())
        if types == {"int", "float"}:
            return "float"
        if len(types) == 1:
            return next(iter(types))
        dominant, dom_count = self.type_counts.most_common(1)[0]
        total_typed = sum(self.type_counts.values())
        if dom_count / total_typed >= 0.98:
            return f"{dominant} (mixed)"
        return "mixed:" + "+".join(sorted(types))

    def summarize(self, top_k: int = 5, redact: bool = True) -> dict[str, Any]:
        effective_missing = (
            self.null_count + self.sentinel_string_count + self.sentinel_numeric_count
        )
        non_missing = max(0, self.total_count - effective_missing)
        top_vals = []
        for val, cnt in self.value_counts.most_common(top_k):
            label = redact_pii(val) if redact else val
            top_vals.append({"value": label, "count": cnt})

        singletons = sum(1 for c in self.value_counts.values() if c == 1)
        summary: dict[str, Any] = {
            "inferred_type": self.inferred_type(),
            "type_breakdown": dict(self.type_counts),
            "null_count": self.null_count,
            "sentinel_string_count": self.sentinel_string_count,
            "sentinel_numeric_count": self.sentinel_numeric_count,
            "effective_missing_pct": round(
                100.0 * effective_missing / self.total_count, 3
            )
            if self.total_count
            else 0.0,
            "unique_tracked": len(self.value_counts),
            "cardinality_capped": self.cardinality_capped,
            "singleton_tracked": singletons,
            "pii_pattern_hits": self.pii_like_count,
            "top_values": top_vals,
        }

        if self.num_n > 0:
            std = math.sqrt(self.num_m2 / (self.num_n - 1)) if self.num_n > 1 else 0.0
            svals = sorted(self.num_reservoir)
            q01 = percentile(svals, 0.01)
            q05 = percentile(svals, 0.05)
            q25 = percentile(svals, 0.25)
            q50 = percentile(svals, 0.50)
            q75 = percentile(svals, 0.75)
            q95 = percentile(svals, 0.95)
            q99 = percentile(svals, 0.99)
            iqr = q75 - q25
            iqr_lo = q25 - 1.5 * iqr
            iqr_hi = q75 + 1.5 * iqr
            iqr_outliers = sum(1 for v in svals if v < iqr_lo or v > iqr_hi)

            abs_devs = sorted(abs(v - q50) for v in svals)
            mad = percentile(abs_devs, 0.50)
            if mad > 0.0:
                mad_outliers = sum(
                    1 for v in svals if abs(0.6745 * (v - q50) / mad) > 3.5
                )
                mad_note = None
            else:
                mad_outliers = None
                mad_note = "MAD == 0 (at least 50% of values equal the median)"

            summary["numeric"] = {
                "count_valid": self.num_n,
                "zero_pct": round(100.0 * self.num_zero_count / self.num_n, 3),
                "negative_count": self.num_neg_count,
                "min": self.num_min,
                "max": self.num_max,
                "mean": round(self.num_mean, 6),
                "std": round(std, 6),
                "quantiles_sampled": self.num_n > len(self.num_reservoir),
                "quantile_sample_n": len(self.num_reservoir),
                "p01": round(q01, 6),
                "p05": round(q05, 6),
                "p25": round(q25, 6),
                "p50": round(q50, 6),
                "p75": round(q75, 6),
                "p95": round(q95, 6),
                "p99": round(q99, 6),
                "iqr": round(iqr, 6),
                "iqr_outlier_pct_in_sample": round(
                    100.0 * iqr_outliers / len(svals), 3
                ),
                "mad": round(mad, 6),
                "mad_outlier_pct_in_sample": (
                    round(100.0 * mad_outliers / len(svals), 3)
                    if mad_outliers is not None
                    else None
                ),
                "mad_note": mad_note,
            }
        else:
            summary["non_missing_count"] = non_missing

        return summary


def open_text_stream(path: Path) -> TextIO:
    """Open plain or .gz file as UTF-8 text with replacement on bad bytes."""
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", errors="replace", newline="")
    return path.open(mode="r", encoding="utf-8", errors="replace", newline="")


def detect_format(path: Path, explicit: str | None) -> str:
    if explicit and explicit != "auto":
        return explicit
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    ext = suffixes[-1] if suffixes else ""
    if ext == ".tsv":
        return "tsv"
    if ext in {".jsonl", ".ndjson"}:
        return "jsonl"
    return "csv"


def iter_records(
    stream: TextIO,
    fmt: str,
    delimiter: str | None = None,
) -> tuple[list[str], Iterable[dict[str, Any]]]:
    if fmt in {"csv", "tsv"}:
        delim = delimiter if delimiter is not None else ("\t" if fmt == "tsv" else ",")
        reader = csv.DictReader(stream, delimiter=delim)
        fieldnames = list(reader.fieldnames or [])
        return fieldnames, reader

    def _jsonl_gen() -> Iterable[dict[str, Any]]:
        for lineno, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {lineno}: expected JSON object, got {type(obj).__name__}")
            yield obj

    return [], _jsonl_gen()


def profile_file(
    path: Path,
    fmt: str = "auto",
    delimiter: str | None = None,
    key_cols: list[str] | None = None,
    max_rows: int | None = None,
    max_unique_hashes: int = 500_000,
    max_cardinality_track: int = 50_000,
    reservoir_size: int = 20_000,
    extra_string_sentinels: list[str] | None = None,
    extra_numeric_sentinels: list[float] | None = None,
    top_k: int = 5,
    redact: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream-profile a CSV, TSV, or JSONL dataset and return a structured report."""
    resolved_fmt = detect_format(path, fmt)
    str_sentinels = DEFAULT_STRING_SENTINELS | frozenset(
        s.strip().lower() for s in (extra_string_sentinels or [])
    )
    num_sentinels = DEFAULT_NUMERIC_SENTINELS | frozenset(extra_numeric_sentinels or [])
    keys = key_cols or []

    columns: dict[str, ColumnStats] = {}
    row_hashes: set[bytes] = set()
    row_hash_capped = False
    exact_duplicate_rows = 0

    # Key tracking: key_digest -> first full row_digest seen
    key_to_row_digest: dict[bytes, bytes] = {}
    key_hash_capped = False
    key_missing_rows = 0
    key_duplicate_identical = 0
    key_duplicate_conflicting = 0
    malformed_row_count = 0

    rows_inspected = 0
    truncated_by_max_rows = False

    with open_text_stream(path) as stream:
        initial_fields, records = iter_records(stream, resolved_fmt, delimiter=delimiter)
        for col_name in initial_fields:
            columns[col_name] = ColumnStats(
                name=col_name,
                max_cardinality_track=max_cardinality_track,
                reservoir_size=reservoir_size,
                string_sentinels=str_sentinels,
                numeric_sentinels=num_sentinels,
                rng=random.Random(seed),
            )

        for rec in records:
            if max_rows is not None and rows_inspected >= max_rows:
                truncated_by_max_rows = True
                break
            rows_inspected += 1

            # Handle extra columns in ragged CSV rows (DictReader puts extras under None)
            if None in rec:
                malformed_row_count += 1
                rec = {k: v for k, v in rec.items() if k is not None}

            for col_name in rec.keys():
                if col_name not in columns:
                    new_col = ColumnStats(
                        name=col_name,
                        max_cardinality_track=max_cardinality_track,
                        reservoir_size=reservoir_size,
                        string_sentinels=str_sentinels,
                        numeric_sentinels=num_sentinels,
                        rng=random.Random(seed),
                    )
                    # Backfill nulls for rows seen before this JSONL key appeared
                    new_col.total_count = rows_inspected - 1
                    new_col.null_count = rows_inspected - 1
                    columns[col_name] = new_col

            for col_name, stats in columns.items():
                stats.observe(rec.get(col_name))

            # Canonical row digest for exact duplicate detection
            ordered_items = tuple((k, rec.get(k)) for k in sorted(rec.keys()))
            row_digest = hashlib.blake2b(
                json.dumps(ordered_items, sort_keys=True, default=str).encode("utf-8"),
                digest_size=16,
            ).digest()

            if row_digest in row_hashes:
                exact_duplicate_rows += 1
            elif len(row_hashes) < max_unique_hashes:
                row_hashes.add(row_digest)
            else:
                row_hash_capped = True

            if keys:
                key_vals = [rec.get(k) for k in keys]
                if any(
                    v is None or (isinstance(v, str) and v.strip().lower() in str_sentinels)
                    for v in key_vals
                ):
                    key_missing_rows += 1
                else:
                    key_digest = hashlib.blake2b(
                        json.dumps(key_vals, default=str).encode("utf-8"),
                        digest_size=16,
                    ).digest()
                    first_row_digest = key_to_row_digest.get(key_digest)
                    if first_row_digest is None:
                        if len(key_to_row_digest) < max_unique_hashes:
                            key_to_row_digest[key_digest] = row_digest
                        else:
                            key_hash_capped = True
                    elif first_row_digest == row_digest:
                        key_duplicate_identical += 1
                    else:
                        key_duplicate_conflicting += 1

    missing_keys = [k for k in keys if k not in columns]
    report: dict[str, Any] = {
        "file": str(path),
        "format": resolved_fmt,
        "file_size_bytes": path.stat().st_size,
        "rows_inspected": rows_inspected,
        "truncated_by_max_rows": truncated_by_max_rows,
        "column_count": len(columns),
        "malformed_csv_rows": malformed_row_count,
        "duplicates": {
            "exact_duplicate_rows": exact_duplicate_rows,
            "exact_duplicate_pct": round(100.0 * exact_duplicate_rows / rows_inspected, 3)
            if rows_inspected
            else 0.0,
            "row_hash_tracking_capped": row_hash_capped,
        },
        "columns": {
            name: stats.summarize(top_k=top_k, redact=redact)
            for name, stats in columns.items()
        },
    }

    if keys:
        report["key_audit"] = {
            "key_cols": keys,
            "missing_key_columns": missing_keys,
            "rows_with_missing_or_sentinel_key": key_missing_rows,
            "unique_keys_tracked": len(key_to_row_digest),
            "key_duplicate_identical_rows": key_duplicate_identical,
            "key_duplicate_conflicting_rows": key_duplicate_conflicting,
            "key_hash_tracking_capped": key_hash_capped,
        }

    return report


def format_text_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable structural EDA summary."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"DATASET PROFILE: {report['file']}")
    lines.append("=" * 78)
    size_mb = report["file_size_bytes"] / (1024 * 1024)
    trunc = " (TRUNCATED by --max-rows)" if report["truncated_by_max_rows"] else " (full scan)"
    lines.append(
        f"Format: {report['format']} | Size: {size_mb:.2f} MB | "
        f"Rows: {report['rows_inspected']:,}{trunc} | Columns: {report['column_count']}"
    )
    dup = report["duplicates"]
    cap_note = " [hash table capped]" if dup["row_hash_tracking_capped"] else ""
    lines.append(
        f"Exact duplicate rows: {dup['exact_duplicate_rows']:,} "
        f"({dup['exact_duplicate_pct']:.2f}%){cap_note}"
    )
    if report["malformed_csv_rows"]:
        lines.append(f"WARNING: Malformed ragged CSV rows detected: {report['malformed_csv_rows']:,}")

    if "key_audit" in report:
        ka = report["key_audit"]
        lines.append(
            f"Key audit ({', '.join(ka['key_cols'])}): "
            f"unique={ka['unique_keys_tracked']:,}, "
            f"missing_key_rows={ka['rows_with_missing_or_sentinel_key']:,}, "
            f"identical_key_dupes={ka['key_duplicate_identical_rows']:,}, "
            f"CONFLICTING_key_dupes={ka['key_duplicate_conflicting_rows']:,}"
        )
        if ka["missing_key_columns"]:
            lines.append(f"WARNING: Requested key columns not found: {ka['missing_key_columns']}")

    lines.append("\nCOLUMNS:")
    header = (
        f"{'Column':<24} {'Type':<16} {'EffMiss%':>8} {'Sentinels':>9} "
        f"{'Unique':>9} {'PII':>5}  Summary"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for col, info in report["columns"].items():
        sentinels = info["sentinel_string_count"] + info["sentinel_numeric_count"]
        uniq_str = f"{info['unique_tracked']:,}" + ("+" if info["cardinality_capped"] else "")
        if "numeric" in info:
            num = info["numeric"]
            mad_str = (
                f"MAD_out={num['mad_outlier_pct_in_sample']:.1f}%"
                if num["mad_outlier_pct_in_sample"] is not None
                else "MAD=0"
            )
            detail = (
                f"min={num['min']}, p50={num['p50']}, p95={num['p95']}, max={num['max']} | "
                f"zero={num['zero_pct']:.1f}%, IQR_out={num['iqr_outlier_pct_in_sample']:.1f}%, {mad_str}"
            )
        else:
            tops = ", ".join(f"{t['value']}({t['count']})" for t in info["top_values"][:3])
            detail = f"top: {tops}" if tops else "(empty)"

        lines.append(
            f"{col[:24]:<24} {info['inferred_type'][:16]:<16} "
            f"{info['effective_missing_pct']:>7.2f}% {sentinels:>9,} "
            f"{uniq_str:>9} {info['pii_pattern_hits']:>5}  {detail}"
        )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-dependency streaming structural profiler for CSV, TSV, and JSONL files."
    )
    parser.add_argument("path", type=Path, help="Path to CSV, TSV, or JSONL (optionally .gz)")
    parser.add_argument(
        "--format",
        choices=("auto", "csv", "tsv", "jsonl"),
        default="auto",
        help="Input file format (default: auto-detect from extension)",
    )
    parser.add_argument("--delimiter", default=None, help="Explicit CSV delimiter override")
    parser.add_argument(
        "--key-cols",
        default=None,
        help="Comma-separated candidate primary key columns to audit for identical vs conflicting duplicates",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Stop after inspecting N rows (useful for fast triage on multi-GB files)",
    )
    parser.add_argument(
        "--max-unique-hashes",
        type=int,
        default=500_000,
        help="Memory cap on unique row/key hashes tracked (default: 500000)",
    )
    parser.add_argument(
        "--max-cardinality-track",
        type=int,
        default=50_000,
        help="Memory cap on distinct values tracked per column (default: 50000)",
    )
    parser.add_argument(
        "--reservoir-size",
        type=int,
        default=20_000,
        help="Reservoir sample size per numeric column for quantiles/IQR/MAD (default: 20000)",
    )
    parser.add_argument(
        "--extra-string-sentinels",
        default=None,
        help="Comma-separated additional case-insensitive string sentinels (e.g., 'unset,not_provided')",
    )
    parser.add_argument(
        "--extra-numeric-sentinels",
        default=None,
        help="Comma-separated additional numeric sentinels (e.g., '-1,0')",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top categorical values to include")
    parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable automatic masking of email/SSN patterns in top-value previews",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reservoir sampling")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON instead of text")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"Error: file not found: {args.path}", file=sys.stderr)
        return 2

    key_cols = [c.strip() for c in args.key_cols.split(",") if c.strip()] if args.key_cols else None
    extra_str = (
        [s.strip() for s in args.extra_string_sentinels.split(",") if s.strip()]
        if args.extra_string_sentinels
        else None
    )
    extra_num = (
        [float(x.strip()) for x in args.extra_numeric_sentinels.split(",") if x.strip()]
        if args.extra_numeric_sentinels
        else None
    )

    report = profile_file(
        path=args.path,
        fmt=args.format,
        delimiter=args.delimiter,
        key_cols=key_cols,
        max_rows=args.max_rows,
        max_unique_hashes=args.max_unique_hashes,
        max_cardinality_track=args.max_cardinality_track,
        reservoir_size=args.reservoir_size,
        extra_string_sentinels=extra_str,
        extra_numeric_sentinels=extra_num,
        top_k=args.top_k,
        redact=not args.no_redact,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_text_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
