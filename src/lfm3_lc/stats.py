"""
Validated paired statistical inference for Phase 5–6 comparisons and preservation guards
(todo.md §2 & §10):
  - Paired, task-stratified (and cluster/semantic-group-aware) bootstrap CIs for fractional
    and macro-aggregate metrics.
  - Tango (1998) asymptotic score confidence interval for paired binary proportions (handles
    sparse and zero discordance with exact non-zero intervals, matching PubMed 33263202 / ratesci).
  - Exact two-sided McNemar test.
  - Holm-Bonferroni multiplicity correction.
  - Dev-discordance sample-size / precision planner.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, norm


def _tango_p21_hat_pos(b: int, c: int, n: int, delta: float) -> float:
    """Constrained MLE of p21 = P(base=1, cand=0) under p_cand - p_base = delta >= 0."""
    if delta == 0.0:
        return (b + c) / (2.0 * n)
    if delta >= 1.0:
        return 0.0
    a_coef = 2.0 * n
    b_coef = (2.0 * n - b + c) * delta - (b + c)
    c_coef = -c * delta * (1.0 - delta)
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    root = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    return min(max(root, 0.0), 0.5 * (1.0 - delta))


def tango_score_z(b: int, c: int, n: int, delta: float) -> float:
    """
    Tango (1998) score statistic Z(delta) for paired difference d = P(cand=1) - P(base=1),
    where `b` = improved (cand=1, base=0), `c` = regressed (cand=0, base=1), `n` = total pairs.
    Strictly decreasing in `delta` on (-1, 1).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if delta <= -1.0:
        return float("inf")
    if delta >= 1.0:
        return float("-inf")
    if delta >= 0.0:
        p21 = _tango_p21_hat_pos(b, c, n, delta)
    else:
        # Exact symmetry: swapping (cand, base) swaps (b, c) and negates delta
        p21 = _tango_p21_hat_pos(c, b, n, -delta) - delta
    var_term = max(2.0 * p21 + delta * (1.0 - delta), 0.0)
    num = (b - c) - n * delta
    if var_term <= 1e-15:
        if abs(num) <= 1e-15:
            return 0.0
        return float("inf") if num > 0 else float("-inf")
    return float(num / math.sqrt(n * var_term))


def tango_paired_score_ci(
    *,
    improved_b: int,
    regressed_c: int,
    n_pairs: int,
    alpha: float = 0.05,
    non_inferiority_margin: float | None = None,
    one_sided_ni: bool = True,
) -> dict[str, Any]:
    """
    Exact Tango (1998) paired-proportion score confidence interval for `d = (b - c) / n`.

    Handles zero discordance (`b == c == 0`) properly:
      - two-sided 95% CI: `[-z^2 / (n + z^2), +z^2 / (n + z^2)]`
      - one-sided 95% lower bound: `-z_{0.95}^2 / (n + z_{0.95}^2)`
    """
    b = int(improved_b)
    c = int(regressed_c)
    n = int(n_pairs)
    if n <= 0 or b < 0 or c < 0 or (b + c) > n:
        raise ValueError(f"Invalid paired counts: b={b}, c={c}, n={n}")

    d_hat = (b - c) / n
    q_hat = (b + c) / n

    def _solve_bound(target_z: float) -> float:
        # Find delta in (-1, 1) where tango_score_z(b, c, n, delta) == target_z.
        # Since Z(delta) is strictly decreasing from +inf (at -1) to -inf (at +1):
        eps = 1e-12
        lo, hi = -1.0 + eps, 1.0 - eps
        f_lo = tango_score_z(b, c, n, lo) - target_z
        f_hi = tango_score_z(b, c, n, hi) - target_z
        if f_lo <= 0.0:
            return -1.0
        if f_hi >= 0.0:
            return 1.0
        return float(brentq(lambda x: tango_score_z(b, c, n, x) - target_z, lo, hi, xtol=1e-10, rtol=1e-10))

    z_two = float(norm.ppf(1.0 - alpha / 2.0))
    z_one = float(norm.ppf(1.0 - alpha))

    # Lower bound has Z(delta_lo) = +z (since Z decreases in delta); upper bound has Z(delta_hi) = -z
    ci_low = _solve_bound(+z_two)
    ci_high = _solve_bound(-z_two)
    one_sided_low = _solve_bound(+z_one)

    ni_decision: dict[str, Any] | None = None
    if non_inferiority_margin is not None:
        m = abs(float(non_inferiority_margin))
        bound_used = one_sided_low if one_sided_ni else ci_low
        ni_decision = {
            "margin": round(m, 6),
            "bound_type": "one_sided_95_lower" if one_sided_ni else "two_sided_95_lower",
            "lower_bound": round(bound_used, 6),
            "passes_non_inferiority": bool(bound_used > -m),
        }

    return {
        "method": "tango_1998_paired_score",
        "n_pairs": n,
        "improved_b": b,
        "regressed_c": c,
        "discordance_rate": round(q_hat, 6),
        "diff": round(d_hat, 6),
        "diff_pp": round(100.0 * d_hat, 3),
        "alpha": alpha,
        "ci_two_sided": [round(ci_low, 6), round(ci_high, 6)],
        "ci_two_sided_pp": [round(100.0 * ci_low, 3), round(100.0 * ci_high, 3)],
        "one_sided_lower": round(one_sided_low, 6),
        "one_sided_lower_pp": round(100.0 * one_sided_low, 3),
        "exact_mcnemar_p": round(exact_mcnemar_pvalue(b, c), 6),
        "non_inferiority": ni_decision,
    }


def exact_mcnemar_pvalue(improved_b: int, regressed_c: int) -> float:
    """Exact two-sided McNemar p-value for paired binary outcomes."""
    b, c = int(improved_b), int(regressed_c)
    if b < 0 or c < 0:
        raise ValueError(f"Counts must be non-negative: b={b}, c={c}")
    total = b + c
    if total == 0:
        return 1.0
    return float(binomtest(min(b, c), total, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = round(running_max, 6)
    return adj


def paired_stratified_bootstrap_ci(
    pairs: Sequence[dict[str, Any]],
    *,
    baseline_key: str = "baseline",
    candidate_key: str = "candidate",
    stratum_key: str = "stratum",
    cluster_key: str | None = None,
    macro_over_strata: bool = True,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired, task-stratified (and optionally semantic-group clustered) bootstrap CI for
    candidate - baseline score difference (todo.md §10).

    When `cluster_key` is provided (e.g. `group_id` for custom probes where multiple variants
    share background content), resamples whole clusters with replacement within each stratum.
    When `macro_over_strata=True`, averages stratum means equally (matching RULER macro scoring).
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")

    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        st = str(row.get(stratum_key, "all"))
        by_stratum[st].append(row)

    strata = sorted(by_stratum.keys())
    stratum_arrays: list[np.ndarray] = []
    stratum_weights: list[float] = []
    stratum_point_diffs: dict[str, float] = {}
    stratum_n_clusters: dict[str, int] = {}

    for st in strata:
        rows = by_stratum[st]
        if cluster_key is not None:
            by_cl: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                cid = str(r[cluster_key])
                by_cl[cid].append(float(r[candidate_key]) - float(r[baseline_key]))
            # Cluster-level average paired diffs; weight by cluster size if unbalanced
            cl_keys = sorted(by_cl.keys())
            cl_means = np.array([sum(by_cl[k]) / len(by_cl[k]) for k in cl_keys], dtype=np.float64)
            arr = cl_means
            stratum_n_clusters[st] = len(cl_keys)
        else:
            arr = np.array([float(r[candidate_key]) - float(r[baseline_key]) for r in rows], dtype=np.float64)
            stratum_n_clusters[st] = len(rows)

        stratum_arrays.append(arr)
        stratum_weights.append(1.0 if macro_over_strata else float(len(rows)))
        stratum_point_diffs[st] = float(arr.mean())

    w = np.array(stratum_weights, dtype=np.float64)
    w = w / w.sum()

    point_diff = float(sum(wi * stratum_point_diffs[st] for wi, st in zip(w, strata)))
    base_macro = float(
        sum(
            wi * (sum(float(r[baseline_key]) for r in by_stratum[st]) / len(by_stratum[st]))
            for wi, st in zip(w, strata)
        )
    )
    cand_macro = float(
        sum(
            wi * (sum(float(r[candidate_key]) for r in by_stratum[st]) / len(by_stratum[st]))
            for wi, st in zip(w, strata)
        )
    )

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.zeros(int(n_boot), dtype=np.float64)
    for wi, arr in zip(w, stratum_arrays):
        k = len(arr)
        idx = rng.integers(0, k, size=(int(n_boot), k))
        boot_diffs += wi * arr[idx].mean(axis=1)

    lo = float(np.quantile(boot_diffs, alpha / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    one_sided_lo = float(np.quantile(boot_diffs, alpha))
    se = float(boot_diffs.std(ddof=1)) if len(boot_diffs) > 1 else 0.0

    return {
        "method": "paired_stratified_cluster_bootstrap" if cluster_key else "paired_stratified_bootstrap",
        "macro_over_strata": bool(macro_over_strata),
        "n_pairs": len(pairs),
        "n_strata": len(strata),
        "n_clusters_per_stratum": stratum_n_clusters,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "baseline_mean": round(base_macro, 6),
        "candidate_mean": round(cand_macro, 6),
        "diff": round(point_diff, 6),
        "diff_pp": round(100.0 * point_diff, 3),
        "se": round(se, 6),
        "ci_two_sided": [round(lo, 6), round(hi, 6)],
        "ci_two_sided_pp": [round(100.0 * lo, 3), round(100.0 * hi, 3)],
        "one_sided_lower": round(one_sided_lo, 6),
        "one_sided_lower_pp": round(100.0 * one_sided_lo, 3),
        "per_stratum_diff_pp": {st: round(100.0 * stratum_point_diffs[st], 3) for st in strata},
    }


def plan_paired_binary_sample_size(
    *,
    discordance_q: float,
    margin: float = 0.02,
    expected_diff: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.80,
    one_sided: bool = True,
) -> dict[str, Any]:
    """
    Plan paired sample size `n` for binary non-inferiority at substantive margin `margin`
    given estimated dev discordance `q = (b + c) / n` (todo.md §10).
    """
    q = float(discordance_q)
    m = abs(float(margin))
    d = float(expected_diff)
    if m <= 0.0:
        raise ValueError("margin must be positive")
    z_a = float(norm.ppf(1.0 - (alpha if one_sided else alpha / 2.0)))
    z_b = float(norm.ppf(power))
    var_est = max(q - d * d, 0.0)
    # Normal planning approximation + zero-discordance Tango floor (`z_a^2 / m`)
    tango_zero_floor = int(math.ceil((z_a * z_a) * (1.0 - m) / m))
    if var_est <= 1e-12:
        n_req = tango_zero_floor
    else:
        n_norm = int(math.ceil(((z_a + z_b) ** 2) * var_est / ((m + d) ** 2)))
        n_req = max(n_norm, tango_zero_floor)
    return {
        "discordance_q": round(q, 4),
        "margin": round(m, 4),
        "expected_diff": round(d, 4),
        "one_sided": bool(one_sided),
        "alpha": alpha,
        "power": power,
        "tango_zero_discordance_min_n": tango_zero_floor,
        "recommended_n": n_req,
        "projected_two_sided_95_half_width_pp": round(
            100.0 * 1.96 * math.sqrt(var_est / max(n_req, 1)), 3
        ),
    }
