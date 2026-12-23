#!/usr/bin/env python3
"""Audit materialized train and validation/test CSV splits for data leakage.

Standard-library-only CLI that checks:
1. Schema alignment and required-column null rates.
2. Exact row overlap across splits (via normalized row hashing).
3. Duplicate row rates within train and within eval splits.
4. Entity / group ID overlap across splits (reporting hashed prefixes to avoid PII leaks).
5. Temporal boundary violations and optional forward label-horizon purge/embargo gaps.
6. Target-rate or continuous target distribution drift and unseen eval classes.

Exit codes:
    0: Audit passed (or --strict not set and no runtime error).
    1: CLI argument, file I/O, or parsing error.
    2: One or more leakage/invariant violations detected with --strict enabled.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


@dataclass
class Finding:
    """Structured audit finding."""

    severity: str  # "FAIL", "WARN", "PASS"
    check: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def parse_timestamp(raw: str) -> datetime | float:
    """Parse an ISO-8601 date/datetime string or numeric epoch timestamp."""
    val = raw.strip()
    if not val:
        raise ValueError("empty timestamp")
    try:
        return float(val)
    except ValueError:
        pass
    normalized = val.replace("Z", "+00:00") if val.endswith("Z") else val
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(val, fmt)
            except ValueError:
                continue
    raise ValueError(f"Unsupported timestamp format: {raw!r}")


def format_timestamp(value: datetime | float | None) -> str | None:
    """Serialize datetime or numeric timestamp cleanly for reports."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def hash_value(value: str) -> str:
    """Return a short non-reversible digest prefix to avoid leaking raw PII in logs."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def hash_row(row: dict[str, str], cols: list[str]) -> bytes:
    """Compute a deterministic BLAKE2b digest over normalized cell values."""
    hasher = hashlib.blake2b(digest_size=16)
    for col in cols:
        cell = (row.get(col) or "").strip()
        hasher.update(col.encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(cell.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.digest()


def scan_csv(
    path: Path,
    hash_cols: list[str],
    entity_col: str | None,
    time_col: str | None,
    target_col: str | None,
) -> dict[str, Any]:
    """Stream a CSV file once and collect hashes, entity sets, timestamps, and target stats."""
    row_count = 0
    row_hashes: Counter[bytes] = Counter()
    entities: Counter[str] = Counter()
    entity_nulls = 0
    times: list[datetime | float] = []
    time_nulls = 0
    time_parse_errors = 0
    target_counts: Counter[str] = Counter()
    target_nulls = 0
    numeric_targets: list[float] = []
    all_targets_numeric = True

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header row: {path}")
        for row in reader:
            row_count += 1
            row_hashes[hash_row(row, hash_cols)] += 1

            if entity_col is not None:
                ent = (row.get(entity_col) or "").strip()
                if ent == "":
                    entity_nulls += 1
                else:
                    entities[ent] += 1

            if time_col is not None:
                raw_t = (row.get(time_col) or "").strip()
                if raw_t == "":
                    time_nulls += 1
                else:
                    try:
                        times.append(parse_timestamp(raw_t))
                    except ValueError:
                        time_parse_errors += 1

            if target_col is not None:
                raw_y = (row.get(target_col) or "").strip()
                if raw_y == "":
                    target_nulls += 1
                else:
                    target_counts[raw_y] += 1
                    if all_targets_numeric:
                        try:
                            numeric_targets.append(float(raw_y))
                        except ValueError:
                            all_targets_numeric = False
                            numeric_targets.clear()

    unique_rows = len(row_hashes)
    duplicate_rows = row_count - unique_rows
    duplicate_rate = (duplicate_rows / row_count) if row_count else 0.0

    return {
        "row_count": row_count,
        "unique_rows": unique_rows,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": duplicate_rate,
        "row_hashes": row_hashes,
        "entities": entities,
        "entity_nulls": entity_nulls,
        "times": times,
        "time_nulls": time_nulls,
        "time_parse_errors": time_parse_errors,
        "target_counts": target_counts,
        "target_nulls": target_nulls,
        "numeric_targets": numeric_targets if all_targets_numeric else [],
    }


def read_header(path: Path) -> list[str]:
    """Read header column names from a CSV file."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise ValueError(f"Empty CSV or missing header: {path}")
    return [col.strip() for col in header]


def summarize_numeric(values: list[float]) -> tuple[float, float]:
    """Return mean and sample std for a non-empty list of floats."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Execute all configured split leakage checks and return a structured report."""
    train_path = Path(args.train)
    eval_path = Path(args.eval)

    train_cols = read_header(train_path)
    eval_cols = read_header(eval_path)
    ignore_cols = set(args.ignore_cols or [])
    findings: list[Finding] = []

    # 1. Schema comparison
    train_set, eval_set = set(train_cols), set(eval_cols)
    only_train = sorted(train_set - eval_set)
    only_eval = sorted(eval_set - train_set)
    if only_train or only_eval:
        findings.append(
            Finding(
                severity="WARN",
                check="schema_alignment",
                message="Train and eval CSV headers differ.",
                details={"only_in_train": only_train, "only_in_eval": only_eval},
            )
        )
    else:
        findings.append(
            Finding(
                severity="PASS",
                check="schema_alignment",
                message=f"Train and eval headers match ({len(train_cols)} columns).",
            )
        )

    for label, col in (
        ("entity", args.entity_col),
        ("time", args.time_col),
        ("target", args.target_col),
    ):
        if col is not None and (col not in train_set or col not in eval_set):
            raise ValueError(
                f"Configured --{label}-col {col!r} must exist in both train and eval CSVs."
            )

    shared_cols = [c for c in train_cols if c in eval_set and c not in ignore_cols]
    if not shared_cols:
        raise ValueError("No shared columns remain for row overlap hashing after --ignore-cols.")

    train_stats = scan_csv(
        train_path, shared_cols, args.entity_col, args.time_col, args.target_col
    )
    eval_stats = scan_csv(
        eval_path, shared_cols, args.entity_col, args.time_col, args.target_col
    )

    if train_stats["row_count"] == 0 or eval_stats["row_count"] == 0:
        findings.append(
            Finding(
                severity="FAIL",
                check="non_empty_splits",
                message="One or both splits contain 0 rows.",
                details={
                    "train_rows": train_stats["row_count"],
                    "eval_rows": eval_stats["row_count"],
                },
            )
        )

    # 2. Exact row overlap across splits
    overlap_hashes = set(train_stats["row_hashes"]).intersection(eval_stats["row_hashes"])
    overlap_eval_rows = sum(eval_stats["row_hashes"][h] for h in overlap_hashes)
    overlap_eval_rate = (
        overlap_eval_rows / eval_stats["row_count"] if eval_stats["row_count"] else 0.0
    )
    findings.append(
        Finding(
            severity="FAIL" if overlap_hashes else "PASS",
            check="exact_row_overlap",
            message=(
                f"Found {len(overlap_hashes)} distinct overlapping rows "
                f"({overlap_eval_rows} eval rows, {overlap_eval_rate:.2%})."
                if overlap_hashes
                else "Zero exact overlapping rows between train and eval."
            ),
            details={
                "hashed_columns_count": len(shared_cols),
                "distinct_overlapping_rows": len(overlap_hashes),
                "overlapping_eval_rows": overlap_eval_rows,
                "overlapping_eval_rate": round(overlap_eval_rate, 6),
            },
        )
    )

    # 3. Within-split duplicate rates
    max_dup = args.max_dup_rate
    dup_failed = (
        train_stats["duplicate_rate"] > max_dup or eval_stats["duplicate_rate"] > max_dup
    )
    findings.append(
        Finding(
            severity="WARN" if dup_failed else "PASS",
            check="within_split_duplicates",
            message=(
                f"Within-split duplicate rate: train={train_stats['duplicate_rate']:.2%}, "
                f"eval={eval_stats['duplicate_rate']:.2%} (threshold={max_dup:.2%})."
            ),
            details={
                "train_duplicate_rows": train_stats["duplicate_rows"],
                "train_duplicate_rate": round(train_stats["duplicate_rate"], 6),
                "eval_duplicate_rows": eval_stats["duplicate_rows"],
                "eval_duplicate_rate": round(eval_stats["duplicate_rate"], 6),
            },
        )
    )

    # 4. Entity ID overlap
    if args.entity_col is not None:
        tr_ent = train_stats["entities"]
        ev_ent = eval_stats["entities"]
        overlap_ent = sorted(set(tr_ent).intersection(ev_ent))
        ev_rows_in_overlap = sum(ev_ent[e] for e in overlap_ent)
        ev_ent_leak_rate = (
            ev_rows_in_overlap / eval_stats["row_count"] if eval_stats["row_count"] else 0.0
        )
        findings.append(
            Finding(
                severity="FAIL" if overlap_ent else "PASS",
                check="entity_overlap",
                message=(
                    f"Entity leakage detected on '{args.entity_col}': "
                    f"{len(overlap_ent)} shared entities covering "
                    f"{ev_rows_in_overlap} eval rows ({ev_ent_leak_rate:.2%})."
                    if overlap_ent
                    else f"Zero shared entities on '{args.entity_col}' across splits."
                ),
                details={
                    "entity_col": args.entity_col,
                    "train_unique_entities": len(tr_ent),
                    "eval_unique_entities": len(ev_ent),
                    "overlapping_entities": len(overlap_ent),
                    "overlapping_eval_rows": ev_rows_in_overlap,
                    "overlapping_eval_row_rate": round(ev_ent_leak_rate, 6),
                    "train_entity_nulls": train_stats["entity_nulls"],
                    "eval_entity_nulls": eval_stats["entity_nulls"],
                    "sample_hashed_overlapping_ids": [hash_value(e) for e in overlap_ent[:5]],
                },
            )
        )

    # 5. Temporal boundary & horizon purge/embargo check
    if args.time_col is not None:
        tr_times = train_stats["times"]
        ev_times = eval_stats["times"]
        if (
            train_stats["time_parse_errors"] > 0
            or eval_stats["time_parse_errors"] > 0
            or not tr_times
            or not ev_times
        ):
            findings.append(
                Finding(
                    severity="FAIL",
                    check="temporal_boundary",
                    message="Timestamp parsing errors or missing timestamps prevented temporal audit.",
                    details={
                        "train_parse_errors": train_stats["time_parse_errors"],
                        "eval_parse_errors": eval_stats["time_parse_errors"],
                        "train_nulls": train_stats["time_nulls"],
                        "eval_nulls": eval_stats["time_nulls"],
                    },
                )
            )
        else:
            tr_types = {type(t) for t in tr_times}
            ev_types = {type(t) for t in ev_times}
            if tr_types != ev_types or len(tr_types) != 1:
                findings.append(
                    Finding(
                        severity="FAIL",
                        check="temporal_boundary",
                        message="Inconsistent timestamp types (mixed numeric and ISO datetime).",
                    )
                )
            else:
                tr_max = max(tr_times)
                tr_min = min(tr_times)
                ev_min = min(ev_times)
                ev_max = max(ev_times)
                horizon_days = args.label_horizon_days
                embargo_days = args.embargo_days
                total_gap_days = horizon_days + embargo_days

                if isinstance(tr_max, datetime):
                    gap_delta = timedelta(days=total_gap_days)
                    direct_violations = sum(1 for t in ev_times if t <= tr_max)
                    horizon_violations = sum(
                        1 for t in tr_times if (t + gap_delta) >= ev_min
                    )
                else:
                    gap_seconds = total_gap_days * 86400.0
                    direct_violations = sum(1 for t in ev_times if t <= tr_max)
                    horizon_violations = sum(
                        1 for t in tr_times if (t + gap_seconds) >= ev_min
                    )

                violated = direct_violations > 0 or (
                    total_gap_days > 0 and horizon_violations > 0
                )
                findings.append(
                    Finding(
                        severity="FAIL" if violated else "PASS",
                        check="temporal_boundary",
                        message=(
                            f"Temporal violation on '{args.time_col}': "
                            f"{direct_violations} eval rows <= max(train_time) and "
                            f"{horizon_violations} train rows violate "
                            f"{total_gap_days:.1f}-day purge+embargo gap."
                            if violated
                            else (
                                f"Temporal order clean on '{args.time_col}' "
                                f"(purge+embargo gap={total_gap_days:.1f}d satisfied)."
                            )
                        ),
                        details={
                            "time_col": args.time_col,
                            "train_min": format_timestamp(tr_min),
                            "train_max": format_timestamp(tr_max),
                            "eval_min": format_timestamp(ev_min),
                            "eval_max": format_timestamp(ev_max),
                            "eval_rows_on_or_before_train_max": direct_violations,
                            "train_rows_violating_horizon_gap": horizon_violations,
                            "label_horizon_days": horizon_days,
                            "embargo_days": embargo_days,
                        },
                    )
                )

    # 6. Target drift & unseen class check
    if args.target_col is not None:
        tr_y = train_stats["target_counts"]
        ev_y = eval_stats["target_counts"]
        unseen_eval_classes = sorted(set(ev_y) - set(tr_y))
        is_categorical = len(tr_y) <= 20 or not (
            train_stats["numeric_targets"] and eval_stats["numeric_targets"]
        )

        if is_categorical:
            tr_n = sum(tr_y.values())
            ev_n = sum(ev_y.values())
            all_classes = sorted(set(tr_y) | set(ev_y))
            rates: dict[str, dict[str, float]] = {}
            max_abs_diff = 0.0
            for cls in all_classes:
                tr_p = (tr_y[cls] / tr_n) if tr_n else 0.0
                ev_p = (ev_y[cls] / ev_n) if ev_n else 0.0
                diff = abs(tr_p - ev_p)
                max_abs_diff = max(max_abs_diff, diff)
                rates[cls] = {
                    "train_rate": round(tr_p, 6),
                    "eval_rate": round(ev_p, 6),
                    "abs_diff": round(diff, 6),
                }
            severity = "PASS"
            if unseen_eval_classes:
                severity = "FAIL"
            elif max_abs_diff > args.target_drift_threshold:
                severity = "WARN"
            findings.append(
                Finding(
                    severity=severity,
                    check="target_distribution",
                    message=(
                        f"Target '{args.target_col}' max class prevalence shift={max_abs_diff:.2%}, "
                        f"unseen eval classes={len(unseen_eval_classes)}."
                    ),
                    details={
                        "mode": "categorical",
                        "max_abs_prevalence_diff": round(max_abs_diff, 6),
                        "unseen_eval_classes": unseen_eval_classes,
                        "class_rates": rates,
                        "train_target_nulls": train_stats["target_nulls"],
                        "eval_target_nulls": eval_stats["target_nulls"],
                    },
                )
            )
        else:
            tr_mean, tr_std = summarize_numeric(train_stats["numeric_targets"])
            ev_mean, ev_std = summarize_numeric(eval_stats["numeric_targets"])
            pooled_std = math.sqrt((tr_std**2 + ev_std**2) / 2.0)
            smd = abs(tr_mean - ev_mean) / pooled_std if pooled_std > 0 else 0.0
            severity = "WARN" if smd > 0.25 else "PASS"
            findings.append(
                Finding(
                    severity=severity,
                    check="target_distribution",
                    message=(
                        f"Numeric target '{args.target_col}' SMD={smd:.3f} "
                        f"(train mean={tr_mean:.4f}, eval mean={ev_mean:.4f})."
                    ),
                    details={
                        "mode": "numeric",
                        "train_mean": round(tr_mean, 6),
                        "train_std": round(tr_std, 6),
                        "eval_mean": round(ev_mean, 6),
                        "eval_std": round(ev_std, 6),
                        "standardized_mean_diff": round(smd, 6),
                        "train_target_nulls": train_stats["target_nulls"],
                        "eval_target_nulls": eval_stats["target_nulls"],
                    },
                )
            )

    fail_count = sum(1 for f in findings if f.severity == "FAIL")
    warn_count = sum(1 for f in findings if f.severity == "WARN")
    overall_status = "FAIL" if fail_count > 0 else ("WARN" if warn_count > 0 else "PASS")

    return {
        "status": overall_status,
        "summary": {
            "train_path": str(train_path),
            "eval_path": str(eval_path),
            "train_rows": train_stats["row_count"],
            "eval_rows": eval_stats["row_count"],
            "fail_count": fail_count,
            "warn_count": warn_count,
        },
        "findings": [
            {
                "severity": f.severity,
                "check": f.check,
                "message": f.message,
                "details": f.details,
            }
            for f in findings
        ],
    }


def render_text(report: dict[str, Any]) -> str:
    """Format audit report as concise human-readable text."""
    s = report["summary"]
    lines = [
        f"Split Leakage Audit Status: {report['status']}",
        f"Train: {s['train_path']} ({s['train_rows']} rows)",
        f"Eval : {s['eval_path']} ({s['eval_rows']} rows)",
        f"Findings: {s['fail_count']} FAIL, {s['warn_count']} WARN",
        "-" * 72,
    ]
    for f in report["findings"]:
        lines.append(f"[{f['severity']:4s}] {f['check']}: {f['message']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Audit train and validation/test CSV splits for data leakage."
    )
    parser.add_argument("--train", required=True, help="Path to training split CSV.")
    parser.add_argument("--eval", required=True, help="Path to validation or test split CSV.")
    parser.add_argument("--entity-col", default=None, help="Group/entity ID column to check for overlap.")
    parser.add_argument("--time-col", default=None, help="Timestamp column (ISO-8601 or epoch float).")
    parser.add_argument("--target-col", default=None, help="Target column to audit for drift/unseen labels.")
    parser.add_argument(
        "--label-horizon-days",
        type=float,
        default=0.0,
        help="Forward label horizon in days required between max(train_time) and min(eval_time).",
    )
    parser.add_argument(
        "--embargo-days",
        type=float,
        default=0.0,
        help="Additional embargo buffer in days on top of --label-horizon-days.",
    )
    parser.add_argument(
        "--ignore-cols",
        nargs="*",
        default=[],
        help="Columns to exclude from exact row-overlap hashing (e.g., surrogate row_id).",
    )
    parser.add_argument(
        "--target-drift-threshold",
        type=float,
        default=0.05,
        help="Absolute class prevalence difference threshold for WARN (default: 0.05).",
    )
    parser.add_argument(
        "--max-dup-rate",
        type=float,
        default=0.01,
        help="Maximum within-split duplicate row rate before WARN (default: 0.01).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any FAIL finding is detected.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_audit(args)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))

    if args.strict and report["status"] == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
