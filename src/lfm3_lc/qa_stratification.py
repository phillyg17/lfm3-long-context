"""
Deterministic, source-stratified QA allocation for LFM3 Validation v2 (§2 & Mac-2a).

Guarantees:
  - Excludes all v1-touched SQuAD articles (`Normans`, `Computational_complexity_theory`,
    `Southern_California`) and all HotpotQA supporting-title connected components touched by
    v1 pilot [0..19], dev [100..119], and confirm [400..419].
  - Reserves `v2_confirm` sources FIRST (`>= 20` distinct SQuAD articles, `<= 25`/article;
    `>= 500` HotpotQA items from disjoint supporting-title connected components).
  - Allocates strictly disjoint SQuAD articles and HotpotQA title components for:
      * `v2_timing`   (4 items/task; 2 SQuAD articles, 4 HotpotQA components)
      * `v2_cap_dev`  (10 items/task; 5 SQuAD articles, 10 HotpotQA components)
      * `v2_screen`   (50 items/task; 5 SQuAD articles, 50 HotpotQA components)
      * `v2_transfer` (100 HotpotQA items across disjoint components; sealed)
  - Samples SQuAD questions via seeded round-robin across eligible articles AND across
    distinct paragraphs within each article before reusing any paragraph.
  - Leaves all remaining HotpotQA components untouched.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.provenance import sha256_file, sha256_text


def _load_squad_indexed(squad_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    data = json.loads(squad_path.read_text(encoding="utf-8"))
    total_docs = sorted({p["context"] for d in data["data"] for p in d["paragraphs"]})
    doc_to_idx = {c: i for i, c in enumerate(total_docs)}

    qas: list[dict[str, Any]] = []
    for d in data["data"]:
        title = str(d["title"])
        more_docs = [doc_to_idx[p["context"]] for p in d["paragraphs"]]
        for p_idx, p in enumerate(d["paragraphs"]):
            ctx_text = p["context"]
            ctx_idx = doc_to_idx[ctx_text]
            p_hash = sha256_text(ctx_text)
            for q in p["qas"]:
                if not q.get("is_impossible", False):
                    qas.append(
                        {
                            "ruler_index": len(qas),
                            "question_id": str(q["id"]),
                            "source_id": title,
                            "source_group": f"squad::{title}",
                            "paragraph_index": p_idx,
                            "paragraph_sha256": p_hash,
                            "query": str(q["question"]),
                            "outputs": [str(a["text"]) for a in q["answers"]],
                            "context": [ctx_idx],
                            "more_context": [idx for idx in more_docs if idx != ctx_idx],
                        }
                    )
    return qas, total_docs


def _load_hotpotqa_indexed(hotpot_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    data = json.loads(hotpot_path.read_text(encoding="utf-8"))
    total_docs = sorted({f"{t}\n{''.join(p)}" for d in data for t, p in d["context"]})
    doc_to_idx = {c: i for i, c in enumerate(total_docs)}

    # Union-Find over supporting_facts titles so questions sharing any supporting title stay in one group
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for d in data:
        supp_titles = sorted({str(t) for t, _ in d.get("supporting_facts", [])})
        if supp_titles:
            for t in supp_titles:
                parent.setdefault(t, t)
            for t in supp_titles[1:]:
                union(supp_titles[0], t)

    qas: list[dict[str, Any]] = []
    for i, d in enumerate(data):
        supp_titles = sorted({str(t) for t, _ in d.get("supporting_facts", [])})
        root_title = find(supp_titles[0]) if supp_titles else f"nosupp_{d['_id']}"
        comp_id = f"hotpot_comp::{sha256_text(root_title)[:12]}"
        supp_doc_texts = [f"{t}\n{''.join(p)}" for t, p in d["context"] if t in set(supp_titles)]
        p_hash = sha256_text("\n\n".join(sorted(supp_doc_texts)))
        qas.append(
            {
                "ruler_index": i,
                "question_id": str(d["_id"]),
                "source_id": comp_id,
                "source_group": comp_id,
                "supporting_titles": supp_titles,
                "paragraph_sha256": p_hash,
                "query": str(d["question"]),
                "outputs": [str(d["answer"])],
                "context": [doc_to_idx[f"{t}\n{''.join(p)}"] for t, p in d["context"]],
            }
        )
    return qas, total_docs


def _sample_squad_round_robin(
    qas: list[dict[str, Any]],
    eligible_articles: list[str],
    n_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Round-robin across articles AND across distinct paragraphs within each article."""
    rng = random.Random(seed)
    by_art_para: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for q in qas:
        if q["source_id"] in eligible_articles:
            by_art_para[q["source_id"]][q["paragraph_index"]].append(q)

    art_order = list(eligible_articles)
    rng.shuffle(art_order)

    # For each article, create a round-robin queue cycling through distinct paragraphs first
    art_queues: dict[str, list[dict[str, Any]]] = {}
    for art in art_order:
        p_map = by_art_para[art]
        p_ids = sorted(p_map.keys())
        rng.shuffle(p_ids)
        for pid in p_ids:
            rng.shuffle(p_map[pid])
        queue: list[dict[str, Any]] = []
        round_idx = 0
        while True:
            added = False
            for pid in p_ids:
                if round_idx < len(p_map[pid]):
                    queue.append(p_map[pid][round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        art_queues[art] = queue

    selected: list[dict[str, Any]] = []
    pos_in_art: dict[str, int] = {a: 0 for a in art_order}
    while len(selected) < n_samples:
        progress = False
        for art in art_order:
            if len(selected) >= n_samples:
                break
            idx = pos_in_art[art]
            if idx < len(art_queues[art]):
                selected.append(art_queues[art][idx])
                pos_in_art[art] = idx + 1
                progress = True
        if not progress:
            raise ValueError(f"Insufficient SQuAD questions ({len(selected)} < {n_samples}) across {len(eligible_articles)} articles")
    return selected


def _sample_hotpot_from_components(
    qas: list[dict[str, Any]],
    eligible_components: list[str],
    n_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample one question per distinct supporting-title component first (round-robin if needed)."""
    rng = random.Random(seed)
    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in qas:
        if q["source_group"] in eligible_components:
            by_comp[q["source_group"]].append(q)

    comp_order = list(eligible_components)
    rng.shuffle(comp_order)
    for c in comp_order:
        rng.shuffle(by_comp[c])

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < n_samples:
        progress = False
        for c in comp_order:
            if len(selected) >= n_samples:
                break
            if round_idx < len(by_comp[c]):
                selected.append(by_comp[c][round_idx])
                progress = True
        if not progress:
            raise ValueError(f"Insufficient HotpotQA questions ({len(selected)} < {n_samples})")
        round_idx += 1
    return selected


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(r["source_group"] for r in rows)
    para_counts = Counter(r["paragraph_sha256"] for r in rows)
    n = len(rows)
    max_src = max(counts.values()) if counts else 0
    return {
        "n_questions": n,
        "n_distinct_source_groups": len(counts),
        "n_distinct_paragraphs": len(para_counts),
        "largest_source_group_count": max_src,
        "largest_source_group_share_pct": round(100.0 * max_src / n, 2) if n else 0.0,
        "group_sizes": dict(sorted(counts.items())),
    }


def build_v2_qa_allocation(
    *,
    repo_root: Path,
    out_path: Path,
    seed: int = 20261214,
) -> dict[str, Any]:
    """
    Create and persist deterministic, zero-overlap QA source allocations for all v2 splits,
    reserving `v2_confirm` sources FIRST and excluding all v1-touched articles/components.
    """
    json_dir = repo_root / "third_party/RULER/scripts/data/synthetic/json"
    squad_path = json_dir / "squad.json"
    hotpot_path = json_dir / "hotpotqa.json"

    sq_qas, _ = _load_squad_indexed(squad_path)
    hp_qas, _ = _load_hotpotqa_indexed(hotpot_path)

    # Identify ALL v1-touched SQuAD articles and HotpotQA supporting-title components
    # v1 pilot [0..19], v1 dev [100..119], v1 confirm [400..419]
    v1_ranges = list(range(0, 20)) + list(range(100, 120)) + list(range(400, 420))
    v1_squad_articles = sorted({sq_qas[i]["source_id"] for i in v1_ranges if i < len(sq_qas)})
    v1_hotpot_comps = sorted({hp_qas[i]["source_group"] for i in v1_ranges if i < len(hp_qas)})

    # Remaining untouched SQuAD articles (32 total)
    all_sq_articles = sorted({q["source_id"] for q in sq_qas})
    untouched_sq_articles = [a for a in all_sq_articles if a not in set(v1_squad_articles)]
    rng_sq = random.Random(seed + 1)
    rng_sq.shuffle(untouched_sq_articles)

    if len(untouched_sq_articles) < 32:
        raise ValueError(f"Expected >= 32 untouched SQuAD articles, got {len(untouched_sq_articles)}")

    # Reserve v2_confirm FIRST (20 articles), then cap_dev (5), screen (5), timing (2)
    sq_alloc_articles = {
        "v2_confirm": sorted(untouched_sq_articles[0:20]),
        "v2_cap_dev": sorted(untouched_sq_articles[20:25]),
        "v2_screen": sorted(untouched_sq_articles[25:30]),
        "v2_timing": sorted(untouched_sq_articles[30:32]),
    }

    sq_counts = {"v2_confirm": 500, "v2_cap_dev": 10, "v2_screen": 50, "v2_timing": 4}
    sq_splits: dict[str, list[dict[str, Any]]] = {}
    for split_i, (sname, n_req) in enumerate(sq_counts.items()):
        chosen = _sample_squad_round_robin(sq_qas, sq_alloc_articles[sname], n_req, seed=seed + 100 + split_i)
        sq_splits[sname] = [
            {
                "ruler_index": r["ruler_index"],
                "question_id": r["question_id"],
                "source_id": r["source_id"],
                "source_group": r["source_group"],
                "paragraph_index": r["paragraph_index"],
                "paragraph_sha256": r["paragraph_sha256"],
            }
            for r in chosen
        ]

    # Remaining untouched HotpotQA supporting-title components
    all_hp_comps = sorted({q["source_group"] for q in hp_qas})
    untouched_hp_comps = [c for c in all_hp_comps if c not in set(v1_hotpot_comps)]
    rng_hp = random.Random(seed + 2)
    rng_hp.shuffle(untouched_hp_comps)

    # Reserve v2_confirm FIRST (600 distinct components for 500 Qs), then disjoint pools for cap_dev, screen, timing, transfer
    hp_alloc_comps = {
        "v2_confirm": untouched_hp_comps[0:600],
        "v2_cap_dev": untouched_hp_comps[600:650],
        "v2_screen": untouched_hp_comps[650:800],
        "v2_timing": untouched_hp_comps[800:830],
        "v2_transfer": untouched_hp_comps[830:1030],
    }
    hp_unused_count = len(untouched_hp_comps) - 1030

    hp_counts = {"v2_confirm": 500, "v2_cap_dev": 10, "v2_screen": 50, "v2_timing": 4, "v2_transfer": 100}
    hp_splits: dict[str, list[dict[str, Any]]] = {}
    for split_i, (sname, n_req) in enumerate(hp_counts.items()):
        chosen = _sample_hotpot_from_components(hp_qas, hp_alloc_comps[sname], n_req, seed=seed + 200 + split_i)
        hp_splits[sname] = [
            {
                "ruler_index": r["ruler_index"],
                "question_id": r["question_id"],
                "source_id": r["source_id"],
                "source_group": r["source_group"],
                "supporting_titles": r["supporting_titles"],
                "paragraph_sha256": r["paragraph_sha256"],
            }
            for r in chosen
        ]

    # Assert strict zero overlap across ALL splits and against v1
    def _assert_disjoint(splits_map: dict[str, list[dict[str, Any]]], v1_excluded_groups: set[str], label: str) -> dict[str, Any]:
        seen_qids: set[str] = set()
        seen_groups: set[str] = set()
        for sname, rows in splits_map.items():
            s_qids = {r["question_id"] for r in rows}
            s_groups = {r["source_group"] for r in rows}
            if s_groups & v1_excluded_groups:
                raise AssertionError(f"{label} split {sname} overlaps v1 excluded source groups!")
            if s_qids & seen_qids:
                raise AssertionError(f"{label} split {sname} overlaps question_ids with another split!")
            if s_groups & seen_groups:
                raise AssertionError(f"{label} split {sname} overlaps source_groups with another split!")
            seen_qids |= s_qids
            seen_groups |= s_groups
        return {
            "cross_split_question_id_overlap": 0,
            "cross_split_source_group_overlap": 0,
            "v1_source_group_overlap": 0,
        }

    sq_overlap = _assert_disjoint(sq_splits, {f"squad::{a}" for a in v1_squad_articles}, "squad")
    hp_overlap = _assert_disjoint(hp_splits, set(v1_hotpot_comps), "hotpotqa")

    payload = {
        "schema_version": "v2_qa_source_allocation_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "allocation_seed": seed,
        "source_files": {
            "squad_json_sha256": sha256_file(squad_path),
            "hotpotqa_json_sha256": sha256_file(hotpot_path),
        },
        "v1_excluded": {
            "v1_index_ranges": "pilot [0..19], dev [100..119], confirm [400..419]",
            "squad_articles_excluded": v1_squad_articles,
            "hotpotqa_components_excluded_count": len(v1_hotpot_comps),
        },
        "shared_background_corpora_disclosure": (
            "Distractor passages padding QA prompts to 131072 tokens draw from the shared SQuAD/HotpotQA "
            "document pool (matching official NVIDIA RULER qa.py); supporting evidence paragraphs, "
            "question IDs, SQuAD articles, and HotpotQA supporting-title connected components are "
            "strictly disjoint across v1 and all v2 splits."
        ),
        "qa_1_squad": {
            "total_articles": len(all_sq_articles),
            "untouched_articles_allocated": sum(len(v) for v in sq_alloc_articles.values()),
            "allocated_articles_by_split": sq_alloc_articles,
            "summaries": {k: _summarize_split(v) for k, v in sq_splits.items()},
            "overlap_checks": sq_overlap,
            "splits": sq_splits,
        },
        "qa_2_hotpotqa": {
            "total_components": len(all_hp_comps),
            "unused_untouched_components_remaining": hp_unused_count,
            "summaries": {k: _summarize_split(v) for k, v in hp_splits.items()},
            "overlap_checks": hp_overlap,
            "splits": hp_splits,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
