"""Intent-level uncertainty for the five methods in V3.5 Fig. 3(a)."""

import csv
import random

import numpy as np


METHODS = ("onto_hyperrag", "hyperrag", "direct_llm", "naive_rag", "graphrag")
STRATA = {"easy": (30, 75), "medium": (30, 149), "hard": (40, 277)}
SAMPLES = 10_000
SEED = 20261207
COUNT_KEYS = ("slot_true_positives", "slot_false_positives", "slot_false_negatives")


def _micro(counts):
    """Operate on pooled TP, FP, FN along the last axis, including repeated draws."""
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def _holm(p_values):
    """Step-down family-wise adjustment, in the original order."""
    order = np.argsort(p_values)
    ranked = np.asarray(p_values)[order] * np.arange(len(order), 0, -1)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(ranked))
    return adjusted.tolist()


def _draw_counts(counts, rng, swap_rng, samples):
    """counts has axes (intent, method, TP/FP/FN). Share each draw across methods."""
    n = len(counts)
    indices = np.fromiter((rng.randrange(n) for _ in range(samples * n)),
                          dtype=np.int64, count=samples * n).reshape(samples, n)
    # Multiplicities preserve duplicate intent draws without expanding the slots.
    weights = np.zeros((samples, n), dtype=np.int64)
    np.add.at(weights, (np.arange(samples)[:, None], indices), 1)
    boot = (weights @ counts.reshape(n, -1)).reshape(samples, *counts.shape[1:])

    # For every paired comparison swap entire intent records, never individual slots.
    swaps = swap_rng.integers(0, 2, (samples, n))
    shifts = counts[:, 1:] - counts[:, :1]
    offsets = (swaps @ shifts.reshape(n, -1)).reshape(samples, *shifts.shape[1:])
    return counts.sum(axis=0), boot, offsets


def _summarize(point, boot, offsets, n):
    estimates = _micro(point)
    scores = _micro(boot)
    limits = np.quantile(scores, [0.025, 0.975], axis=0)
    delta = estimates[0] - estimates[1:]
    delta_limits = np.quantile(scores[:, :1] - scores[:, 1:], [0.025, 0.975], axis=0)
    permuted = _micro(point[:1] + offsets) - _micro(point[1:] - offsets)
    extreme = (np.abs(permuted) >= np.abs(delta) - 1e-12).sum(axis=0)
    p_values = (1 + extreme) / (1 + len(permuted))
    return {
        "n_intents": n,
        "gold_slot_count": int(point[0, 0] + point[0, 2]),
        "systems": {
            name: {
                "estimate_percent": float(100 * estimates[i]),
                "ci_lower_percent": float(100 * limits[0, i]),
                "ci_upper_percent": float(100 * limits[1, i]),
            } for i, name in enumerate(METHODS)
        },
        "differences": {
            name: {
                "estimate_percentage_points": float(100 * delta[i]),
                "ci_lower_percentage_points": float(100 * delta_limits[0, i]),
                "ci_upper_percentage_points": float(100 * delta_limits[1, i]),
                "p_two_sided": float(p_values[i]),
            } for i, name in enumerate(METHODS[1:])
        },
    }


def analyze(metrics, refs, *, samples=SAMPLES, seed=SEED):
    """Use fresh five-slot scores keyed by method and intent ID, not rounded group scores."""
    if samples < 1 or set(metrics) != set(METHODS) or len(refs) != 100:
        raise ValueError("Expected all five V3.5 methods, 100 reference intents and positive draws.")
    for method, rows in metrics.items():
        if set(rows) != set(refs):
            raise ValueError(f"Incomplete or unexpected intent IDs for {method}")
    rng = random.Random(seed)
    swap_rng = np.random.default_rng(seed + 1)
    arrays = {}
    # Hard first preserves the existing standalone Hard bootstrap seed and draw order.
    for group in ("hard", "easy", "medium"):
        ids = sorted(i for i, q in refs.items() if q["complexity"] == group)
        n, slots = STRATA[group]
        if len(ids) != n:
            raise ValueError(f"Unexpected number of {group} intents")
        counts = np.array([[[metrics[m][i][k] for k in COUNT_KEYS] for m in METHODS] for i in ids])
        gold = counts[:, :, 0] + counts[:, :, 2]
        if (np.any(counts < 0) or np.any(gold != gold[:, :1]) or gold[:, 0].sum() != slots):
            raise ValueError(f"Inconsistent paired slot counts for {group}")
        arrays[group] = _draw_counts(counts, rng, swap_rng, samples)

    # Each overall draw contains 30/30/40 intents. Sum counts before taking the ratio.
    arrays["overall"] = tuple(sum(parts) for parts in zip(*arrays.values()))
    groups = {g: _summarize(*arrays[g], n) for g, (n, _) in STRATA.items()}
    groups["overall"] = _summarize(*arrays["overall"], len(refs))
    contrasts = [d for g in groups.values() for d in g["differences"].values()]
    for d, adjusted in zip(contrasts, _holm([d["p_two_sided"] for d in contrasts])):
        d["p_holm"] = adjusted
    return {
        "metric": "five-slot micro-F1",
        "bootstrap": {"unit": "intent", "paired": True, "stratified_by": "complexity",
                      "samples": samples, "seed": seed, "confidence_level": 0.95,
                      "interval": "pointwise percentile (2.5th, 97.5th)"},
        "difference": "Onto-HyperRAG minus each baseline in percentage points",
        "permutation": {"unit": "intent", "paired": True, "sides": 2, "samples": samples,
                        "seed": seed + 1, "adjustment": "Holm", "family_size": len(contrasts)},
        "scope": "Development intents at fixed group sizes. Model-run and annotation variability excluded.",
        "groups": groups,
    }


def write_csv(path, report):
    """One row per score. On baseline rows the contrast is always Onto minus that baseline."""
    rows = [
        {"group": group, "intents": stats["n_intents"], "gold_slots": stats["gold_slot_count"],
         "method": method, **score,
         **{"onto_minus_baseline_" + k: v for k, v in stats["differences"].get(method, {}).items()}}
        for group, stats in report["groups"].items()
        for method, score in stats["systems"].items()
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def write_supplement(path, report):
    """First table in a separate supplement, populated only after the full analysis."""
    names = {"direct_llm": "Direct LLM", "naive_rag": "Naive RAG", "graphrag": "GraphRAG",
             "hyperrag": "HyperRAG", "onto_hyperrag": "Onto-HyperRAG"}

    def interval(values, unit):
        score, lower, upper = (values[k + "_" + unit] for k in ("estimate", "ci_lower", "ci_upper"))
        return rf"$ {score:.2f}\,[{lower:.2f}, {upper:.2f}]$"

    lines = [
        r"\begin{table*}[t]",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\centering\footnotesize",
        r"\caption{Micro-averaged Slot F1 and paired differences by intent difficulty}",
        r"\label{tab:slot-uncertainty}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}\hline",
        r"Method & F1 [95\% CI] (\%) & Onto-HyperRAG minus baseline [95\% CI] (pp) & Holm-adjusted $p$ \\",
    ]
    for group, stats in report["groups"].items():
        heading = f"{group.title()} ({stats['n_intents']} intents, {stats['gold_slot_count']} reference slots)"
        lines.append(r"\hline\multicolumn{4}{@{}l}{\textit{" + heading + r"}}\\")
        for method, label in names.items():
            score = interval(stats["systems"][method], "percent")
            diff = stats["differences"].get(method)
            delta = interval(diff, "percentage_points") if diff else "---"
            p = f"{diff['p_holm']:.4f}" if diff else "---"
            lines.append(f"{label} & {score} & {delta} & {p} " + r"\\")
    lines.extend([
        r"\hline\end{tabular*}\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        r"Intervals are pointwise paired bootstrap percentile intervals from "
        + f"{report['bootstrap']['samples']:,} draws stratified by difficulty. "
        + r"Overall scores pool slot counts. Differences are in percentage points (pp) and use unrounded scores. "
        + f"Two-sided tests use {report['permutation']['samples']:,} within-intent permutations "
        + f"with Holm correction across {report['permutation']['family_size']} comparisons.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
