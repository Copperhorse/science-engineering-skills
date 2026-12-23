#!/usr/bin/env python3
"""Zero-dependency Information Retrieval (IR) evaluation, RRF fusion, and paired bootstrap CLI.

Standard library only (Python 3.10+). Designed for retrieval-only benchmarking and
controlled ablation studies (BM25 vs Dense vs Hybrid+RRF vs Cross-Encoder reranking).

Input formats (JSONL, UTF-8):
  qrels.jsonl:
    {"query_id": "q1", "doc_id": "d10", "relevance": 2}
    {"query_id": "q_unans", "doc_id": null, "relevance": 0}  # optional explicit negative query

  run.jsonl (one row per retrieved candidate, or ranked list per query):
    {"query_id": "q1", "doc_id": "d10", "rank": 1, "score": 14.2, "latency_ms": 18.5}
    # OR compact per-query format:
    {"query_id": "q1", "results": [{"doc_id": "d10", "score": 14.2}, ...], "latency_ms": 18.5}

Subcommands:
  evaluate  Compute Recall@K, Precision@K, HitRate@K, MRR@K, MAP@K, NDCG@K, latency p50/p95.
  compare   Paired bootstrap delta, 95% CI, two-sided p-value, and win/tie/loss vs baseline.
  fuse      Combine 2+ retrieval runs with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RankedDoc:
    doc_id: str
    rank: int
    score: float


@dataclass
class RunData:
    rankings: dict[str, list[RankedDoc]]
    latencies_ms: dict[str, float]
    duplicate_entries_dropped: int = 0


def load_qrels(path: Path) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Load qrels JSONL into {query_id: {doc_id: relevance}} and set of all query_ids."""
    qrels: dict[str, dict[str, float]] = {}
    all_qids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            if "query_id" not in obj:
                raise ValueError(f"{path}:{line_no}: missing required 'query_id'")
            qid = str(obj["query_id"])
            all_qids.add(qid)
            qrels.setdefault(qid, {})

            # Optional compact form: {"query_id": "q1", "relevances": {"d1": 2, "d2": 1}}
            if "relevances" in obj and isinstance(obj["relevances"], dict):
                for did, rel in obj["relevances"].items():
                    qrels[qid][str(did)] = float(rel)
                continue

            doc_id = obj.get("doc_id")
            if doc_id is None or str(doc_id) == "":
                continue
            rel = float(obj.get("relevance", 1.0))
            if rel < 0:
                raise ValueError(f"{path}:{line_no}: negative relevance {rel} not supported")
            # Keep max relevance if duplicate (query_id, doc_id) appears
            did_str = str(doc_id)
            prev = qrels[qid].get(did_str)
            qrels[qid][did_str] = rel if prev is None else max(prev, rel)
    return qrels, all_qids


def load_run(path: Path) -> RunData:
    """Load a retrieval run JSONL with deterministic ordering and duplicate doc_id removal."""
    raw_by_q: dict[str, list[tuple[int | None, float, str, int]]] = defaultdict(list)
    latencies: dict[str, float] = {}
    seq = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            if "query_id" not in obj:
                raise ValueError(f"{path}:{line_no}: missing required 'query_id'")
            qid = str(obj["query_id"])
            if "latency_ms" in obj and obj["latency_ms"] is not None:
                latencies[qid] = float(obj["latency_ms"])

            if "results" in obj and isinstance(obj["results"], list):
                raw_by_q.setdefault(qid, [])
                for idx, item in enumerate(obj["results"], start=1):
                    seq += 1
                    did = str(item["doc_id"])
                    rank_val = int(item["rank"]) if item.get("rank") is not None else idx
                    score_val = float(item.get("score", -float(rank_val)))
                    raw_by_q[qid].append((rank_val, score_val, did, seq))
            else:
                doc_id = obj.get("doc_id")
                if doc_id is None:
                    raw_by_q.setdefault(qid, [])
                    continue
                seq += 1
                rank_val = int(obj["rank"]) if obj.get("rank") is not None else None
                score_val = float(obj["score"]) if obj.get("score") is not None else (
                    -float(rank_val) if rank_val is not None else 0.0
                )
                raw_by_q[qid].append((rank_val, score_val, str(doc_id), seq))

    rankings: dict[str, list[RankedDoc]] = {}
    dupes_dropped = 0
    for qid, items in raw_by_q.items():
        # Sort by explicit rank ascending if all present, else score descending, deterministic tie-break by doc_id
        has_all_ranks = all(it[0] is not None for it in items)
        if has_all_ranks:
            items.sort(key=lambda x: (x[0] if x[0] is not None else 10**9, -x[1], x[2], x[3]))
        else:
            items.sort(key=lambda x: (-x[1], x[2], x[3]))

        seen: set[str] = set()
        deduped: list[RankedDoc] = []
        for _rank_val, score_val, did, _seq in items:
            if did in seen:
                dupes_dropped += 1
                continue
            seen.add(did)
            deduped.append(RankedDoc(doc_id=did, rank=len(deduped) + 1, score=score_val))
        rankings[qid] = deduped

    return RunData(rankings=rankings, latencies_ms=latencies, duplicate_entries_dropped=dupes_dropped)


def _dcg(rels: list[float], linear_gain: bool = False) -> float:
    total = 0.0
    for idx, rel in enumerate(rels, start=1):
        if rel <= 0.0:
            continue
        gain = rel if linear_gain else (2.0**rel - 1.0)
        total += gain / math.log2(idx + 1.0)
    return total


def score_query(
    ranked_docs: list[RankedDoc],
    doc_rels: dict[str, float],
    ks: list[int],
    rel_threshold: float = 1.0,
    linear_gain: bool = False,
) -> dict[str, float]:
    """Compute per-query IR metrics at each cutoff k in ks (for answerable queries)."""
    relevant_docs = {d for d, r in doc_rels.items() if r >= rel_threshold}
    n_rel = len(relevant_docs)
    if n_rel == 0:
        raise ValueError("score_query called on query with 0 relevant documents")

    positive_rels_sorted = sorted((r for r in doc_rels.values() if r > 0.0), reverse=True)
    metrics: dict[str, float] = {}

    for k in ks:
        top_k = ranked_docs[:k]
        hits = 0
        first_rel_rank: int | None = None
        prec_sum = 0.0
        gains: list[float] = []

        for pos, item in enumerate(top_k, start=1):
            rel = doc_rels.get(item.doc_id, 0.0)
            gains.append(rel)
            if rel >= rel_threshold:
                hits += 1
                if first_rel_rank is None:
                    first_rel_rank = pos
                prec_sum += hits / pos

        metrics[f"recall@{k}"] = hits / n_rel
        metrics[f"precision@{k}"] = hits / k
        metrics[f"hit@{k}"] = 1.0 if hits > 0 else 0.0
        metrics[f"mrr@{k}"] = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
        denom_ap = min(n_rel, k)
        metrics[f"map@{k}"] = prec_sum / denom_ap if denom_ap > 0 else 0.0

        ideal_dcg = _dcg(positive_rels_sorted[:k], linear_gain=linear_gain)
        actual_dcg = _dcg(gains, linear_gain=linear_gain)
        metrics[f"ndcg@{k}"] = (actual_dcg / ideal_dcg) if ideal_dcg > 0.0 else 0.0

    return metrics


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def evaluate_run(
    qrels: dict[str, dict[str, float]],
    all_qids: set[str],
    run: RunData,
    ks: list[int],
    rel_threshold: float = 1.0,
    linear_gain: bool = False,
    score_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate a retrieval run against qrels, separating answerable vs unanswerable queries."""
    answerable_qids = sorted(
        qid for qid in all_qids if any(r >= rel_threshold for r in qrels.get(qid, {}).values())
    )
    unanswerable_qids = sorted(qid for qid in all_qids if qid not in set(answerable_qids))
    missing_from_run = sorted(qid for qid in all_qids if qid not in run.rankings)

    def _filtered(qid: str) -> list[RankedDoc]:
        docs = run.rankings.get(qid, [])
        if score_threshold is None:
            return docs
        kept = [d for d in docs if d.score >= score_threshold]
        return [RankedDoc(doc_id=d.doc_id, rank=i, score=d.score) for i, d in enumerate(kept, start=1)]

    per_query: dict[str, dict[str, float]] = {}
    metric_sums: dict[str, float] = defaultdict(float)

    for qid in answerable_qids:
        q_metrics = score_query(
            ranked_docs=_filtered(qid),
            doc_rels=qrels[qid],
            ks=ks,
            rel_threshold=rel_threshold,
            linear_gain=linear_gain,
        )
        per_query[qid] = q_metrics
        for name, val in q_metrics.items():
            metric_sums[name] += val

    n_ans = len(answerable_qids)
    macro_metrics = {name: (val / n_ans) for name, val in metric_sums.items()} if n_ans > 0 else {}

    # Unanswerable query diagnostics (empty retrieval rate & top-1 score distribution)
    unans_stats: dict[str, Any] = {"count": len(unanswerable_qids)}
    if unanswerable_qids:
        filtered_unans = {qid: _filtered(qid) for qid in unanswerable_qids}
        empty_count = sum(1 for docs in filtered_unans.values() if len(docs) == 0)
        top1_scores = [docs[0].score for docs in filtered_unans.values() if len(docs) > 0]
        unans_stats["empty_retrieval_rate"] = empty_count / len(unanswerable_qids)
        unans_stats["false_return_rate"] = 1.0 - unans_stats["empty_retrieval_rate"]
        unans_stats["top1_score_median"] = statistics.median(top1_scores) if top1_scores else None
        unans_stats["top1_score_p95"] = percentile(top1_scores, 95.0) if top1_scores else None

    lat_vals = [run.latencies_ms[qid] for qid in sorted(all_qids) if qid in run.latencies_ms]
    latency_summary: dict[str, float | int | None] = {
        "n_measured": len(lat_vals),
        "p50_ms": percentile(lat_vals, 50.0),
        "p95_ms": percentile(lat_vals, 95.0),
        "mean_ms": statistics.fmean(lat_vals) if lat_vals else None,
    }

    return {
        "n_queries_total": len(all_qids),
        "n_queries_answerable": n_ans,
        "n_queries_unanswerable": len(unanswerable_qids),
        "missing_queries_in_run": len(missing_from_run),
        "duplicate_entries_dropped": run.duplicate_entries_dropped,
        "rel_threshold": rel_threshold,
        "score_threshold": score_threshold,
        "ndcg_gain": "linear" if linear_gain else "exponential",
        "metrics": macro_metrics,
        "unanswerable_diagnostics": unans_stats,
        "latency": latency_summary,
        "per_query": per_query,
    }


def paired_bootstrap_compare(
    base_per_query: dict[str, dict[str, float]],
    cand_per_query: dict[str, dict[str, float]],
    metric_names: list[str],
    resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run paired bootstrap resampling over common answerable queries."""
    common_qids = sorted(set(base_per_query.keys()) & set(cand_per_query.keys()))
    if not common_qids:
        raise ValueError("No common answerable queries between baseline and candidate")

    n = len(common_qids)
    rng = random.Random(seed)
    # Pre-sample index lists once so metrics share bootstrap draws
    sample_indices = [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]

    results: dict[str, dict[str, Any]] = {}
    for metric in metric_names:
        base_vals = [base_per_query[q][metric] for q in common_qids]
        cand_vals = [cand_per_query[q][metric] for q in common_qids]
        diffs = [c - b for b, c in zip(base_vals, cand_vals)]

        base_mean = statistics.fmean(base_vals)
        cand_mean = statistics.fmean(cand_vals)
        obs_delta = cand_mean - base_mean

        boot_deltas: list[float] = []
        for idxs in sample_indices:
            boot_deltas.append(sum(diffs[i] for i in idxs) / n)
        boot_deltas.sort()

        lo_idx = max(0, int(math.floor((alpha / 2.0) * resamples)))
        hi_idx = min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1)
        ci_low = boot_deltas[lo_idx]
        ci_high = boot_deltas[hi_idx]

        # Two-sided paired bootstrap p-value via centered null distribution
        centered_abs = [abs(d - obs_delta) for d in boot_deltas]
        ge_count = sum(1 for d in centered_abs if d >= abs(obs_delta) - 1e-12)
        p_value = (ge_count + 1) / (resamples + 1)

        wins = sum(1 for d in diffs if d > 1e-12)
        losses = sum(1 for d in diffs if d < -1e-12)
        ties = n - wins - losses

        results[metric] = {
            "n_queries": n,
            "baseline_mean": base_mean,
            "candidate_mean": cand_mean,
            "delta": obs_delta,
            "ci_level": 1.0 - alpha,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value_two_sided": p_value,
            "wins": wins,
            "ties": ties,
            "losses": losses,
        }
    return results


def fuse_rrf(
    runs: list[RunData],
    rrf_k: float = 60.0,
    weights: list[float] | None = None,
    top_n: int = 100,
) -> list[dict[str, Any]]:
    """Fuse 2+ retrieval runs using Reciprocal Rank Fusion: sum_i w_i / (k + rank_i(d))."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if weights is None:
        weights = [1.0] * len(runs)
    if len(weights) != len(runs):
        raise ValueError(f"Expected {len(runs)} weights, got {len(weights)}")

    all_qids = sorted({qid for r in runs for qid in r.rankings.keys()})
    fused_rows: list[dict[str, Any]] = []

    for qid in all_qids:
        scores: dict[str, float] = defaultdict(float)
        best_rank: dict[str, int] = {}
        for run, w in zip(runs, weights):
            for item in run.rankings.get(qid, []):
                scores[item.doc_id] += w / (rrf_k + item.rank)
                prev_best = best_rank.get(item.doc_id)
                if prev_best is None or item.rank < prev_best:
                    best_rank[item.doc_id] = item.rank

        # Deterministic sort: highest RRF score, then best single-retriever rank, then doc_id
        ordered = sorted(
            scores.items(),
            key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]),
        )[:top_n]

        # Combined latency estimate: max of parallel retrievers if present
        q_lats = [r.latencies_ms[qid] for r in runs if qid in r.latencies_ms]
        est_lat = max(q_lats) if q_lats else None

        for rank_idx, (doc_id, score) in enumerate(ordered, start=1):
            row: dict[str, Any] = {
                "query_id": qid,
                "doc_id": doc_id,
                "rank": rank_idx,
                "score": round(score, 8),
            }
            if est_lat is not None and rank_idx == 1:
                row["latency_ms"] = round(est_lat, 3)
            fused_rows.append(row)
    return fused_rows


def _parse_ks(raw: str) -> list[int]:
    ks = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if not ks or any(k <= 0 for k in ks):
        raise ValueError(f"Invalid --ks specification: {raw!r}")
    return ks


def _print_eval_table(run_label: str, result: dict[str, Any], ks: list[int]) -> None:
    print(f"\n=== Retrieval Evaluation: {run_label} ===")
    print(
        f"Queries: total={result['n_queries_total']}, "
        f"answerable={result['n_queries_answerable']}, "
        f"unanswerable={result['n_queries_unanswerable']}, "
        f"missing_in_run={result['missing_queries_in_run']}, "
        f"dupes_dropped={result['duplicate_entries_dropped']}"
    )
    lat = result["latency"]
    if lat["n_measured"]:
        print(
            f"Latency (n={lat['n_measured']}): "
            f"p50={lat['p50_ms']:.2f} ms, p95={lat['p95_ms']:.2f} ms, mean={lat['mean_ms']:.2f} ms"
        )
    header = f"{'K':>4} | {'Recall@K':>9} | {'Prec@K':>8} | {'Hit@K':>8} | {'MRR@K':>8} | {'MAP@K':>8} | {'NDCG@K':>8}"
    print(header)
    print("-" * len(header))
    m = result["metrics"]
    for k in ks:
        print(
            f"{k:>4} | {m.get(f'recall@{k}', 0.0):>9.4f} | {m.get(f'precision@{k}', 0.0):>8.4f} | "
            f"{m.get(f'hit@{k}', 0.0):>8.4f} | {m.get(f'mrr@{k}', 0.0):>8.4f} | "
            f"{m.get(f'map@{k}', 0.0):>8.4f} | {m.get(f'ndcg@{k}', 0.0):>8.4f}"
        )
    unans = result["unanswerable_diagnostics"]
    if unans["count"] > 0:
        med = f"{unans['top1_score_median']:.4f}" if unans["top1_score_median"] is not None else "n/a"
        p95 = f"{unans['top1_score_p95']:.4f}" if unans["top1_score_p95"] is not None else "n/a"
        print(
            f"Unanswerable ({unans['count']} queries): "
            f"empty_rate={unans['empty_retrieval_rate']:.4f}, "
            f"false_return_rate={unans['false_return_rate']:.4f}, "
            f"top1_score_median={med}, top1_score_p95={p95}"
        )


def cmd_evaluate(args: argparse.Namespace) -> int:
    ks = _parse_ks(args.ks)
    qrels, all_qids = load_qrels(Path(args.qrels))
    outputs: dict[str, Any] = {}

    for run_str in args.runs:
        run_path = Path(run_str)
        run_data = load_run(run_path)
        res = evaluate_run(
            qrels=qrels,
            all_qids=all_qids,
            run=run_data,
            ks=ks,
            rel_threshold=args.rel_threshold,
            linear_gain=args.linear_gain,
            score_threshold=args.score_threshold,
        )
        if not args.per_query:
            res_out = {k: v for k, v in res.items() if k != "per_query"}
        else:
            res_out = res
        outputs[run_path.name] = res_out
        if not args.json:
            _print_eval_table(run_path.name, res, ks)

    if args.json:
        print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    ks = sorted({int(m.split("@", 1)[1]) for m in metric_list if "@" in m})
    if not ks:
        raise ValueError("Metrics must be of the form '<metric>@<k>', e.g. 'recall@10,ndcg@5'")

    qrels, all_qids = load_qrels(Path(args.qrels))
    base_res = evaluate_run(
        qrels, all_qids, load_run(Path(args.baseline)), ks, args.rel_threshold, args.linear_gain
    )
    cand_res = evaluate_run(
        qrels, all_qids, load_run(Path(args.candidate)), ks, args.rel_threshold, args.linear_gain
    )

    comp = paired_bootstrap_compare(
        base_per_query=base_res["per_query"],
        cand_per_query=cand_res["per_query"],
        metric_names=metric_list,
        resamples=args.resamples,
        alpha=args.alpha,
        seed=args.seed,
    )

    payload = {
        "baseline": Path(args.baseline).name,
        "candidate": Path(args.candidate).name,
        "resamples": args.resamples,
        "alpha": args.alpha,
        "seed": args.seed,
        "latency_baseline": base_res["latency"],
        "latency_candidate": cand_res["latency"],
        "comparisons": comp,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print(
        f"\n=== Paired Bootstrap Comparison: {payload['candidate']} vs {payload['baseline']} "
        f"(B={args.resamples}, seed={args.seed}) ==="
    )
    hdr = (
        f"{'Metric':<12} | {'Base':>7} | {'Cand':>7} | {'Delta':>8} | "
        f"{'95% CI':>19} | {'p-val':>7} | {'W/T/L':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for metric in metric_list:
        c = comp[metric]
        ci_str = f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]"
        wtl = f"{c['wins']}/{c['ties']}/{c['losses']}"
        print(
            f"{metric:<12} | {c['baseline_mean']:>7.4f} | {c['candidate_mean']:>7.4f} | "
            f"{c['delta']:>+8.4f} | {ci_str:>19} | {c['p_value_two_sided']:>7.4f} | {wtl:>11}"
        )
    bl, cl = base_res["latency"], cand_res["latency"]
    if bl["p95_ms"] is not None and cl["p95_ms"] is not None:
        print(
            f"Latency p95: baseline={bl['p95_ms']:.2f} ms -> candidate={cl['p95_ms']:.2f} ms "
            f"(delta={cl['p95_ms'] - bl['p95_ms']:+.2f} ms)"
        )
    return 0


def cmd_fuse(args: argparse.Namespace) -> int:
    if len(args.runs) < 2:
        raise ValueError("RRF fusion requires at least 2 run files")
    runs = [load_run(Path(p)) for p in args.runs]
    weights: list[float] | None = None
    if args.weights:
        weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]
    rows = fuse_rrf(runs=runs, rrf_k=args.k, weights=weights, top_n=args.top_n)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    n_q = len({r["query_id"] for r in rows})
    print(
        f"Wrote {len(rows)} RRF-fused rows across {n_q} queries "
        f"(k={args.k}, top_n={args.top_n}) -> {out_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stdlib IR evaluation, RRF fusion, and paired bootstrap significance CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate one or more retrieval runs against qrels.")
    p_eval.add_argument("--qrels", required=True, help="Path to qrels JSONL file.")
    p_eval.add_argument("--runs", required=True, nargs="+", help="One or more retrieval run JSONL files.")
    p_eval.add_argument("--ks", default="1,3,5,10", help="Comma-separated rank cutoffs (default: 1,3,5,10).")
    p_eval.add_argument(
        "--rel-threshold",
        type=float,
        default=1.0,
        help="Minimum grade counted as binary relevant for Recall/Precision/Hit/MRR/MAP (default: 1.0).",
    )
    p_eval.add_argument(
        "--linear-gain",
        action="store_true",
        help="Use linear DCG gain (rel) instead of standard exponential gain (2^rel - 1).",
    )
    p_eval.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Optional minimum score cutoff to test abstention / negative-query filtering.",
    )
    p_eval.add_argument("--per-query", action="store_true", help="Include per-query metrics in JSON output.")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output instead of text tables.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_cmp = sub.add_parser("compare", help="Paired bootstrap comparison between baseline and candidate runs.")
    p_cmp.add_argument("--qrels", required=True, help="Path to qrels JSONL file.")
    p_cmp.add_argument("--baseline", required=True, help="Path to baseline retrieval run JSONL.")
    p_cmp.add_argument("--candidate", required=True, help="Path to candidate retrieval run JSONL.")
    p_cmp.add_argument(
        "--metrics",
        default="recall@10,ndcg@5,mrr@10,hit@5",
        help="Comma-separated metrics to compare (default: recall@10,ndcg@5,mrr@10,hit@5).",
    )
    p_cmp.add_argument("--rel-threshold", type=float, default=1.0, help="Binary relevance threshold.")
    p_cmp.add_argument("--linear-gain", action="store_true", help="Use linear DCG gain.")
    p_cmp.add_argument("--resamples", type=int, default=5000, help="Bootstrap resamples (default: 5000).")
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Significance level for CI (default: 0.05).")
    p_cmp.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible bootstrap.")
    p_cmp.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_cmp.set_defaults(func=cmd_compare)

    p_fuse = sub.add_parser("fuse", help="Fuse 2+ retrieval runs using Reciprocal Rank Fusion (RRF).")
    p_fuse.add_argument("--runs", required=True, nargs="+", help="Two or more retrieval run JSONL files.")
    p_fuse.add_argument("--output", required=True, help="Output path for fused JSONL run.")
    p_fuse.add_argument("--k", type=float, default=60.0, help="RRF smoothing constant k (default: 60).")
    p_fuse.add_argument(
        "--weights",
        default=None,
        help="Optional comma-separated retriever weights matching --runs order (default: equal).",
    )
    p_fuse.add_argument("--top-n", type=int, default=100, help="Max fused candidates kept per query (default: 100).")
    p_fuse.set_defaults(func=cmd_fuse)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
