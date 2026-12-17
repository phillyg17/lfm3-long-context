"""Independent scored-data check. Run with Python and NumPy, no model required."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "phase3_lora"
PINS = {
    "holdout_128k_items.csv": "012e036cb2e370f9b0dfadff56f01cb51e8862653db0785392d767dc4d2b70df",
    "holdout_128k_per_task.csv": "eae0718d8e4ab277858a5ac2a7a8b1f3a3d1dffda5c1ff2e805d384dc8465e00",
    "analysis_summary.json": "34f0f75be96755f0bb8536a206f3a69c4d94237cd0c1d3b0f0328a70693666be",
    "local_guard_pairs.csv": "a762bea5bd3fbea8b87903fc3141506f2a60450a6c561594f0ad61bff1e8d5fa",
}
HARD = {"niah_multikey_2", "niah_multikey_3", "cwe", "qa_1", "qa_2"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_stats(block):
    """Axes are sorted task, sorted item, then baseline and candidate."""
    delta = block[:, :, 1] - block[:, :, 0]
    n, m = delta.shape
    idx = np.random.default_rng(42).integers(m, size=(10_000, n, m))
    draws = delta[np.arange(n)[None, :, None], idx].mean(axis=(1, 2))
    return np.r_[block.mean(axis=(0, 1)), delta.mean(), np.quantile(draws, [.025, .975])] * 100


def exact_p(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def check_local(summary):
    with (ROOT / "local_guard_pairs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    sizes = {"gate16k": 48, "short_tool": 140, "ifeval": 541, "long_tool": 200}
    require(len(rows) == sum(sizes.values()), "Unexpected local response count")
    for name, n in sizes.items():
        subset = [r for r in rows if r["suite"] == name]
        require(len({r["item_id"] for r in subset}) == len(subset) == n, name)
        ref = summary["local_guards"][name]
        pairs = np.array([[int(r[a + "_pass"]) for a in ("base", "lora")] for r in subset])
        require(np.isin(pairs, (0, 1)).all(), "Non-binary local result")
        base, cand = pairs.sum(axis=0).tolist()
        delta = pairs[:, 1] - pairs[:, 0]
        wins, losses = int((delta == 1).sum()), int((delta == -1).sum())
        print(name, "base, LoRA, wins, losses", base, cand, wins, losses)
        if name == "gate16k":
            require((base, cand, wins, losses) == (23, 31, 13, 5), "Gate result changed")
            for t, stats in ref["by_task"].items():
                data = [r for r in subset if r["task"] == t]
                for a, label in [("base", "baseline"), ("lora", "lora")]:
                    require(sum(int(r[a + "_pass"]) for r in data) == stats[label + "_correct"], t)
                    require(sum(int(r[a + "_cap"]) for r in data) == stats[label + "_caps"], t)
            totals = [sum(int(r[a + "_tokens"]) for r in subset) for a in ("base", "lora")]
            require(totals == [46355, 968], "16K token totals changed")
            print("16K mean output tokens", np.array(totals) / n)
            continue
        require((n, wins, losses) == (ref["n_pairs"], ref["lora_wins_b"], ref["baseline_wins_c"]), name)
        require(math.isclose(exact_p(wins, losses), ref["exact_mcnemar_p"]), name)
        np.testing.assert_allclose([base * 100 / n, cand * 100 / n, (cand - base) * 100 / n],
                                   [ref["baseline_acc_pct"], ref["lora_acc_pct"], ref["diff_pp"]],
                                   atol=.000501, rtol=0)
        require(ref["passes_guard"] == (ref["tango"]["one_sided_lower_pp"] > -2), name)
        if name == "long_tool":
            require(ref["prefill_chunk_size"] == 4096 and len(ref["adapter_off_token_hashes"]) == 6,
                    "Missing matched guard metadata")
    checks = summary["verdict"]["checks"]
    require(checks["preservation_guards_passed"] == all(summary["local_guards"][name]["passes_guard"]
            for name in ("short_tool", "long_tool", "ifeval")), "Guard decision mismatch")


def main():
    for name, digest in PINS.items():
        data = (ROOT / name).read_bytes()
        # Git may convert line endings. Hash using the original export conventions.
        data = data.replace(b"\r\n", b"\n")
        if name.endswith(".csv"):
            data = data.replace(b"\n", b"\r\n")
        require(hashlib.sha256(data).hexdigest() == digest, f"Changed bytes in {name}")
    summary = json.loads((ROOT / "analysis_summary.json").read_text())
    with (ROOT / "holdout_128k_items.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    tasks = sorted({r["task"] for r in rows})
    expected = {f"ruler_v2_confirm_131072_{t}_{i:04d}" for t in tasks for i in range(15)}
    require(len(rows) == len(expected) == 195 and {r["item_id"] for r in rows} == expected,
            "Unexpected item IDs or sample size")
    rows.sort(key=lambda r: (r["task"], r["item_id"]))
    with (ROOT / "holdout_128k_per_task.csv").open() as stream:
        table = list(csv.DictReader(stream))
    require([r["task"] for r in table] == tasks, "Task mismatch")
    for r in table:
        for k, v in summary["per_task"][r["task"]].items():
            require(float(r[k]) == v, f"Summary mismatch for {k}")

    def matrix(field):
        return np.array([[float(r[a + "_" + field]) for a in ("base", "lora")]
                         for r in rows]).reshape(13, 15, 2)

    for metric in ("fac", "strict", "official"):
        scores = matrix(metric)
        for pair, t in zip(scores, table):
            means = pair.mean(axis=0) * 100
            reported = [float(t[k]) for k in
                        (f"base_{metric}_pct", f"lora_{metric}_pct", f"{metric}_diff_pp")]
            np.testing.assert_allclose(np.r_[means, means[1] - means[0]], reported, atol=.005)
        for group, selected in [("macro_13task", tasks), ("hard5_subgroup", HARD)]:
            if group == "hard5_subgroup" and metric == "official":
                continue
            stats = paired_stats(scores[[t in selected for t in tasks]])
            fields = ("baseline_pct", "lora_pct", "diff_pp", "ci95_low_pp", "ci95_high_pp")
            recorded = [summary[group][metric][k] for k in fields]
            np.testing.assert_allclose(stats, recorded, rtol=0, atol=.000501)
            print(group, metric, stats.round(3))

    diff = np.diff(matrix("fac"), axis=2).squeeze(2)
    for d, c, t in zip(diff, matrix("cap"), table):
        counts = [15, (d > 0).sum(), (d < 0).sum(), d.sum(), *c.sum(axis=0)]
        keys = ("n", "fac_wins", "fac_losses", "fac_net", "base_caps", "lora_caps")
        require(counts == [int(t[k]) for k in keys], f"Count mismatch for {t['task']}")
    w, l = int((diff > 0).sum()), int((diff < 0).sum())
    p = exact_p(w, l)
    require((w, l) == (21, 9) and math.isclose(p, summary["macro_13task"]["fac_exact_mcnemar_p"]),
            "Discordant pair mismatch")
    print("FAC wins, losses and exact two-sided p", w, l, p)
    print("Cap hits", matrix("cap").sum(axis=(0, 1)))
    for field, label in [("s", "elapsed_s"), ("out_tok", "out_tokens")]:
        pairs = matrix(field).reshape(-1, 2)
        reported = [summary["resources"][a + "_mean_" + label] for a in ("baseline", "lora")]
        np.testing.assert_allclose(pairs.mean(axis=0), reported, atol=.005)
        print(label, "means", pairs.mean(axis=0), "medians", np.median(pairs, axis=0))
    qa = tasks.index("qa_1")
    unchanged = np.diff(matrix("strict")[qa], axis=1).ravel() == 0
    ties = int(((diff[qa] > 0) & unchanged).sum())
    require(ties == 4, "QA sensitivity set changed")
    print("Post hoc, tying four qa_1 wins with unchanged strict scores",
          (w - ties - l) * 100 / len(rows), "pp, p", exact_p(w - ties, l))
    check_local(summary)
    print("Scored-data checks passed. Raw generations and model execution are outside this check.")


if __name__ == "__main__":
    main()
