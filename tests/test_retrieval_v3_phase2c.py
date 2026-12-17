"""
Comprehensive hermetic unit tests for Phase 2C-1 (`phase2c_plan.md` lines 166-176):
  1. Line coverage across ALL 12 dev + 3 timing = 15 paired masks, full-line coverage through '\n',
     zero protected overlap, q1/q2 mask_sha256 equality, exact 558 partial diff, and rejection of
     mask_558_keep_560 on mid_structured.
  2. Mixed chunk & empty restriction across absent, boolean, and additive masks (including pre-existing
     blocked positions & bias preservation), zero in-place mutation, multi-global-layer GQA tiny LFM3
     empty-mask parity (`<= 1e-4`) over mixed chunk, cached multi-token candidates, and decode, plus
     position-alignment rejection.
  3. Cache integrity: separate prefix-only (bit-for-bit global KV, sliding KV, rolling conv, logits)
     and full mixed-chunk checks (unchanged body hidden outputs, retained body global & in-window
     sliding KV, exact single cache update per affected layer).
  4. Candidate & generation behavior: independent cache copies on reversed candidate orders,
     identical-prefix multi-step decode repeatability, standalone eager causal+oracle reference
     attention matrix verification (`0.0` probability on masked keys + output parity), and
     future-token perturbation causality check.
  5. Six-layer replay: synthetic prose/header nonzero denominator test, per-head sigmoid gate capture,
     non-hex competitor inclusion, live historical Phase 2B.1 Layer-14 cross-run join verification,
     multi-layer hook counts, parity, and restoration after both normal completion and exceptions.
  6. Runner & decisions: all 5 decision labels (including both discordant directions), missing/duplicate
     cells, stale bindings, scoring blindness, resume safety, budget cutoffs, and the explicit
     128-token output-forecast regression test.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import score_candidates_from_preserved_cache  # noqa: E402
from lfm3_lc.phase2b import load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import measure_phase2b1_layer14_row, phase2b1_layer14_probe_context  # noqa: E402
from lfm3_lc.phase2c import (  # noqa: E402
    PHASE2C1_STAGE2_CELLS,
    build_phase2c1_schedule,
    build_phase2c_line_mask_spec,
    compare_phase2c_with_phase2b1_layer14,
    compose_sdpa_oracle_mask,
    evaluate_phase2c1_decision,
    load_phase2b1_saved_output_lengths,
    phase2c_query_kv_mask_context,
    phase2c_six_layer_probe_context,
    project_phase2c1_budget,
    summarize_phase2c_layer_heads,
    verify_phase2c_cache_integrity,
    verify_phase2c_empty_mask_parity,
    verify_phase2c_six_layer_probe_parity,
)
from lfm3_lc.v3_budget import MODAL_A10_USD_PER_SEC, check_v3_modal_job_gate, load_v3_ledger, reconcile_v3_billing  # noqa: E402
from run_retrieval_v3_phase2c1_eval import (  # noqa: E402
    assemble_and_verify_phase2c1_shards,
    run_phase2c1_eval,
    verify_phase2c1_eval_rows,
    verify_phase2c1_probe_rows,
)


def _make_tiny_lfm3(*, dtype: torch.dtype = torch.bfloat16):
    """
    Real tiny Lfm3ForCausalLM with:
      - 2 conv layers ([0, 4])
      - 2 global full_attention layers ([1, 3]) to catch wrapper-binding & shared-mask bugs
      - 1 sliding_attention layer ([2], W=16)
      - partial RoPE 0.5, GQA (4 query heads / 2 KV heads), QK RMSNorm, and per-head sigmoid gate_proj.
    """
    cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True, trust_remote_code=True)
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.bos_token_id = 1
    cfg.eos_token_id = 2
    cfg.max_position_embeddings = 512
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_hidden_layers = 5
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.sliding_window = 16
    cfg.layer_types = ["conv", "full_attention", "sliding_attention", "full_attention", "conv"]
    cfg.tie_word_embeddings = True
    torch.manual_seed(13)
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).to(dtype=dtype).eval()
    return m


class TestPhase2C1(unittest.TestCase):
    def test_1_line_coverage_12_dev_and_3_timing_pairs(self) -> None:
        dev_dir = ROOT / "data/retrieval_v3/phase2b1/dev_64k"
        timing_dir = ROOT / "data/retrieval_v3/phase2b1/timing_64k"
        self.assertTrue(dev_dir.is_dir(), f"Missing {dev_dir}")
        self.assertTrue(timing_dir.is_dir(), f"Missing {timing_dir}")

        tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True, trust_remote_code=True)
        items, prompts, _ = load_phase2b_dataset(dev_dir)
        s1, s2 = build_phase2c1_schedule(items)
        self.assertEqual(sum(len(g) for _, g in s1), 32)
        self.assertEqual(sum(len(g) for _, g in s2), 40)

        # Verify arm rotation across tables & reversal on each table's second query
        first_arms = [g[0]["arm"] for _, g in s2]
        self.assertEqual(len(set(first_arms)), 3)
        for _, g in s2:
            q_first_seq = [(c["condition"], c["arm"]) for c in g[:5]]
            q_second_seq = [(c["condition"], c["arm"]) for c in g[5:]]
            self.assertEqual(q_second_seq, list(reversed(q_first_seq)))

        # Check ALL 12 dev masked pairs (4 tables x 3 masked arms) + baselines
        by_tcq = {(it["table_id"], it["condition"], it["query_tag"]): it for it in items}
        dev_pair_count = 0
        for tid, grp in s2:
            mid560_p = prompts[by_tcq[(tid, "mid_560", "q1")]["item_id"]]
            hashes: dict[tuple[str, str, str], str] = {}
            for cell in grp:
                it = cell["item_meta"]
                rend = tok.apply_chat_template(
                    [{"role": "user", "content": prompts[it["item_id"]]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                spec = build_phase2c_line_mask_spec(
                    tokenizer=tok,
                    rendered_prompt=rend,
                    item_meta=it,
                    arm=cell["arm"],
                    mid560_prompt_text=mid560_p if cell["arm"] == "mask_558_keep_560" else None,
                )
                self.assertFalse(spec["recreates_prose_condition"])
                self.assertEqual(spec["n_total_lines"], 1120)
                if cell["arm"] == "mask_all_1118":
                    self.assertEqual(spec["n_masked_lines"], 1118)
                    self.assertEqual(spec["n_kept_lines"], 2)
                elif cell["arm"] == "mask_558_keep_560":
                    self.assertEqual(spec["n_masked_lines"], 558)
                    self.assertEqual(spec["n_kept_lines"], 562)
                else:
                    self.assertEqual(spec["n_masked_lines"], 0)
                hashes[(cell["condition"], cell["arm"], cell["query_tag"])] = spec["mask_sha256"]

                # Spot-check terminating newline coverage on first masked cell per table
                if cell["arm"] == "mask_all_1118" and cell["query_tag"] == "q1" and cell["condition"] == "mid_1118":
                    ids = tok.encode(rend, add_special_tokens=False)
                    # Final body token immediately before question_start must end with '\n'
                    self.assertTrue(tok.decode([ids[spec["question_start"] - 1]]).endswith("\n"))

            for cond, arm in PHASE2C1_STAGE2_CELLS:
                self.assertEqual(hashes[(cond, arm, "q1")], hashes[(cond, arm, "q2")])
                if arm != "baseline_unhooked":
                    dev_pair_count += 1
        self.assertEqual(dev_pair_count, 12)

        # Check ALL 3 timing masked pairs (`q1` vs `q2`)
        t_items, t_prompts, _ = load_phase2b_dataset(timing_dir)
        t_by_cq = {(it["condition"], it["query_tag"]): it for it in t_items}
        t_mid560_p = t_prompts[t_by_cq[("mid_560", "q1")]["item_id"]]
        timing_pair_count = 0
        for cond, arm in (
            ("mid_1118", "mask_all_1118"),
            ("mid_1118", "mask_558_keep_560"),
            ("mid_structured", "mask_all_1118"),
        ):
            hs = {}
            for q in ("q1", "q2"):
                it_t = t_by_cq[(cond, q)]
                rend_t = tok.apply_chat_template(
                    [{"role": "user", "content": t_prompts[it_t["item_id"]]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                sp_t = build_phase2c_line_mask_spec(
                    tokenizer=tok,
                    rendered_prompt=rend_t,
                    item_meta=it_t,
                    arm=arm,
                    mid560_prompt_text=t_mid560_p if arm == "mask_558_keep_560" else None,
                )
                self.assertEqual(sp_t["n_masked_lines"], 1118 if arm == "mask_all_1118" else 558)
                hs[q] = sp_t["mask_sha256"]
            self.assertEqual(hs["q1"], hs["q2"])
            timing_pair_count += 1
        self.assertEqual(timing_pair_count, 3)

        # Reject partial-mask request on mid_structured
        it_ms = t_by_cq[("mid_structured", "q1")]
        rend_ms = tok.apply_chat_template(
            [{"role": "user", "content": t_prompts[it_ms["item_id"]]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        with self.assertRaises(ValueError):
            build_phase2c_line_mask_spec(
                tokenizer=tok,
                rendered_prompt=rend_ms,
                item_meta=it_ms,
                arm="mask_558_keep_560",
                mid560_prompt_text=t_mid560_p,
            )

    def test_2_mixed_chunk_masks_and_empty_restriction_parity(self) -> None:
        # 2a. Directly test compose_sdpa_oracle_mask for absent, boolean, and additive masks
        abs_pos = [4, 5, 6, 7]  # mixed chunk: 4,5 body (<6); 6,7 query (>=6)
        k_len = 8
        start_q = 6
        blocked = torch.tensor([False, False, True, True, False, False, False, False], dtype=torch.bool)

        # Absent mask -> boolean [1, 1, 4, 8]
        m_none = compose_sdpa_oracle_mask(
            attention_mask=None, abs_positions=abs_pos, k_len=k_len,
            start_query_pos=start_q, blocked_key_vec=blocked, batch_size=1, device=torch.device("cpu"),
        )
        self.assertEqual(m_none.dtype, torch.bool)
        self.assertEqual(tuple(m_none.shape), (1, 1, 4, 8))
        # Body row pos=5 sees keys 0..5 including blocked keys 2,3; cannot see 6,7
        self.assertTrue(bool(m_none[0, 0, 1, 2].item()))
        self.assertTrue(bool(m_none[0, 0, 1, 3].item()))
        self.assertFalse(bool(m_none[0, 0, 1, 6].item()))
        # Query row pos=6 sees 0,1,4,5,6; blocked at 2,3 and future 7
        self.assertFalse(bool(m_none[0, 0, 2, 2].item()))
        self.assertFalse(bool(m_none[0, 0, 2, 3].item()))
        self.assertTrue(bool(m_none[0, 0, 2, 4].item()))
        self.assertFalse(bool(m_none[0, 0, 2, 7].item()))

        # Boolean incoming mask with pre-existing blocked key 0 (padding) -> never re-enabled, input unmutated
        orig_bool = torch.ones((1, 1, 4, 8), dtype=torch.bool)
        orig_bool[:, :, :, 0] = False  # pre-existing padding mask on key 0
        orig_bool_snap = orig_bool.clone()
        m_bool = compose_sdpa_oracle_mask(
            attention_mask=orig_bool, abs_positions=abs_pos, k_len=k_len,
            start_query_pos=start_q, blocked_key_vec=blocked, batch_size=1, device=torch.device("cpu"),
        )
        self.assertTrue(torch.equal(orig_bool, orig_bool_snap))  # zero in-place mutation
        self.assertFalse(bool(m_bool[0, 0, :, 0].any().item()))  # pre-existing False preserved
        self.assertTrue(bool(m_bool[0, 0, 1, 2].item()))  # body row unblocked
        self.assertFalse(bool(m_bool[0, 0, 2, 2].item()))  # query row oracle-blocked

        # Additive float incoming mask with pre-existing -inf AND non-zero permitted bias +0.25 -> preserved, unmutated
        orig_add = torch.zeros((1, 1, 4, 8), dtype=torch.float32)
        orig_add[:, :, :, 0] = float("-inf")
        orig_add[:, :, 2, 4] = 0.25
        orig_add_snap = orig_add.clone()
        m_add = compose_sdpa_oracle_mask(
            attention_mask=orig_add, abs_positions=abs_pos, k_len=k_len,
            start_query_pos=start_q, blocked_key_vec=blocked, batch_size=1, device=torch.device("cpu"),
        )
        self.assertTrue(torch.equal(orig_add, orig_add_snap))  # zero in-place mutation
        self.assertTrue(torch.isneginf(m_add[0, 0, :, 0]).all())  # pre-existing -inf preserved
        self.assertAlmostEqual(float(m_add[0, 0, 2, 4].item()), 0.25, places=6)  # permitted bias preserved
        self.assertTrue(torch.isneginf(m_add[0, 0, 2, 2]))  # oracle blocked -> -inf
        self.assertTrue(torch.isneginf(m_add[0, 0, 2, 7]))  # future -> -inf
        self.assertEqual(float(m_add[0, 0, 1, 2].item()), 0.0)  # body row unblocked

        # 2b. Multi-global-layer ([1, 3]) tiny LFM3 empty-mask parity (mixed multi-chunk & single-chunk + candidates + decode)
        model = _make_tiny_lfm3(dtype=torch.bfloat16)
        self.assertEqual(model.config.rope_parameters["full_attention"]["partial_rotary_factor"], 0.5)
        self.assertTrue(hasattr(model.model.layers[1].self_attn, "gate_proj"))
        self.assertTrue(hasattr(model.model.layers[3].self_attn, "gate_proj"))

        ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        cands = [("v1", [12, 34, 56, 78, 90]), ("v2", [23, 45, 67, 89, 101])]

        for chunk_sz in (16, 64):
            par = verify_phase2c_empty_mask_parity(
                model=model,
                input_ids=ids,
                start_query_pos=35,
                candidate_seqs=cands,
                decode_steps=6,
                prefill_chunk_size=chunk_sz,
                max_abs_tol=1e-4,
                target_layers=[1, 3],
            )
            self.assertTrue(par["passed"], f"chunk={chunk_sz}: {par}")
            self.assertLessEqual(par["max_prefill_logit_diff"], 1e-4)
            self.assertLessEqual(par["max_decode_step_logit_diff"], 1e-4)
            self.assertTrue(par["all_decode_top1_agree"])
            self.assertLessEqual(par["max_cand_logp_diff_vs_sdpa"], 1e-4)
            self.assertEqual(par["max_cand_order_reversal_diff_baseline"], 0.0)
            self.assertEqual(par["max_cand_order_reversal_diff_empty_mask"], 0.0)
            self.assertTrue(par["hooks_restored"])
            self.assertTrue(par["active_path_fired_all_stages"])
            self.assertEqual(par["decode_mode"], "option_a_index_select_attn_mask_none")
            self.assertEqual(par["decode_key_select_calls"], {1: 6, 3: 6})
            self.assertEqual(par["mixed_chunk_calls"], {1: 1, 3: 1})

        # 2c. Reject unsupported non-contiguous position_ids layout
        with self.assertRaises(ValueError):
            with phase2c_query_kv_mask_context(model, masked_key_indices=[6, 7], start_query_pos=35, target_layers=[1, 3]):
                bad_pos = torch.tensor([[0, 2, 4, 6]], dtype=torch.long)
                model(input_ids=ids[:, :4], position_ids=bad_pos, use_cache=True)

    def test_3_cache_integrity_prefix_only_and_mixed_chunk(self) -> None:
        model = _make_tiny_lfm3(dtype=torch.bfloat16)
        ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        mask_idx = list(range(6, 28))

        for masked, force_empty in ((mask_idx, False), ([], True)):
            chk = verify_phase2c_cache_integrity(
                model=model,
                input_ids=ids,
                start_query_pos=35,
                masked_key_indices=masked,
                prefill_chunk_size=16,
                target_layers=[1, 3],
                force_active_masked_path=force_empty,
            )
            self.assertTrue(chk["passed"], chk)
            self.assertEqual(chk["n_conv_layers_checked"], 2)
            self.assertEqual(chk["n_sliding_layers_checked"], 1)
            self.assertEqual(chk["n_mixed_body_rows_checked"], 3)  # positions 32, 33, 34 in chunk [32..39]
            self.assertEqual(chk["prefix_only_max_kv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_sliding_kv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_conv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_logit_diff"], 0.0)
            self.assertEqual(chk["prefix_only_composed_calls"], {1: 0, 3: 0})
            self.assertEqual(chk["mixed_chunk_max_pre_kv_diff"], 0.0)
            self.assertEqual(chk["mixed_chunk_max_pre_sliding_kv_diff"], 0.0)
            self.assertEqual(chk["mixed_chunk_max_body_hidden_diff"], 0.0)
            self.assertTrue(chk["single_update_per_layer_ok"])
            self.assertEqual(chk["full_call_counts"], {1: 3, 3: 3})
            self.assertEqual(chk["full_last_seq_lengths"], {1: 40, 3: 40})

    def test_4_candidate_decode_independent_reference_matrix_and_causality(self) -> None:
        model = _make_tiny_lfm3(dtype=torch.bfloat16)
        ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        mask_idx = list(range(6, 28))
        v1 = [15, 25, 35, 45, 55]
        v2 = [16, 26, 36, 46, 56]

        pkv_u, log_u = chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)
        del pkv_u

        # 4a. Active mask: reversed candidate order (0.0 diff), unmutated source cache, repeatable identical-prefix decode
        with phase2c_query_kv_mask_context(model, masked_key_indices=mask_idx, start_query_pos=35, target_layers=[1, 3]):
            pkv_m, log_m = chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)
            sc12 = score_candidates_from_preserved_cache(
                model=model, past_kv=pkv_m, last_logits=log_m, prompt_len=40,
                candidate_token_seqs=[("v1", v1), ("v2", v2)], device="cpu",
            )
            sc21 = score_candidates_from_preserved_cache(
                model=model, past_kv=pkv_m, last_logits=log_m, prompt_len=40,
                candidate_token_seqs=[("v2", v2), ("v1", v1)], device="cpu",
            )
            # Preserved source cache remains completely unmutated
            self.assertEqual(int(pkv_m.get_seq_length(1)), 40)
            self.assertEqual(int(pkv_m.get_seq_length(3)), 40)
            for k in ("v1", "v2"):
                self.assertEqual(sc12[k]["token_logps"], sc21[k]["token_logps"])

            # Identical-prefix 5-step decode repeated twice -> bit-identical full-vocab logits
            fixed_toks = [17, 29, 41, 53, 67]
            trajs = []
            for _ in range(2):
                cur_kv = copy.deepcopy(pkv_m)
                step_lgs = []
                for step, tok_id in enumerate(fixed_toks):
                    out = model(
                        input_ids=torch.tensor([[tok_id]], dtype=torch.long),
                        position_ids=torch.tensor([[40 + step]], dtype=torch.long),
                        past_key_values=cur_kv,
                        use_cache=True,
                    )
                    cur_kv = out.past_key_values
                    step_lgs.append(out.logits[0, -1].float().clone())
                self.assertEqual(int(cur_kv.get_seq_length(1)), 45)
                self.assertEqual(int(cur_kv.get_seq_length(3)), 45)
                trajs.append(step_lgs)
            for a, b in zip(trajs[0], trajs[1]):
                self.assertEqual(float((a - b).abs().max().item()), 0.0)

        self.assertGreater(float((log_u[0].float() - log_m[0].float()).abs().max().item()), 1e-3)

        # 4b. Independent eager causal+oracle visibility matrix reference (float32 exact <= 1e-4)
        #     Verifies BOTH mixed-chunk prefill (40 tok) AND 5 Option-A single-token decode steps (45 tok)!
        model_f32 = _make_tiny_lfm3(dtype=torch.float32)
        decode_toks_t = torch.tensor([[17, 29, 41, 53, 67]], dtype=torch.long)
        full_ids_45 = torch.cat([ids, decode_toks_t], dim=1)
        with phase2c_query_kv_mask_context(model_f32, masked_key_indices=mask_idx, start_query_pos=35, target_layers=[1, 3]) as st_opt_a:
            pkv_a, log_pre_a = chunked_prefill_with_cache(model_f32, ids, prefill_chunk_size=16)
            opt_a_step_logits = [log_pre_a[0].clone()]
            cur_kv_a = pkv_a
            for step in range(5):
                o_a = model_f32(
                    input_ids=decode_toks_t[:, step : step + 1],
                    position_ids=torch.tensor([[40 + step]], dtype=torch.long),
                    past_key_values=cur_kv_a,
                    use_cache=True,
                )
                cur_kv_a = o_a.past_key_values
                opt_a_step_logits.append(o_a.logits[0, -1].clone())
            self.assertEqual(int(cur_kv_a.get_seq_length(1)), 45)
            self.assertEqual(int(cur_kv_a.get_seq_length(3)), 45)
        self.assertEqual(st_opt_a["decode_key_select_calls"], {1: 5, 3: 5})

        # Build independent visibility matrix V[q, k] over all 45 positions and run explicit eager reference
        T = int(full_ids_45.shape[1])
        q_idx = torch.arange(T).unsqueeze(1)
        k_idx = torch.arange(T).unsqueeze(0)
        masked_k = torch.zeros(T, dtype=torch.bool)
        masked_k[mask_idx] = True
        ref_visible = (k_idx <= q_idx) & (~((q_idx >= 35) & masked_k.unsqueeze(0)))
        ref_add_mask = torch.where(ref_visible, 0.0, float("-inf")).unsqueeze(0).unsqueeze(0)

        max_masked_prob = {1: 0.0, 3: 0.0}
        for l_idx in (1, 3):
            mod = model_f32.model.layers[l_idx].self_attn
            apply_rotary = mod.forward.__globals__["apply_rotary_pos_emb"]
            repeat_kv = mod.forward.__globals__["repeat_kv"]

            def _make_ref(li, m, ar, rkv):
                def _ref_fwd(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    in_sh = hidden_states.shape[:-1]
                    hid_sh = (*in_sh, -1, m.head_dim)
                    q = m.q_norm(m.q_proj(hidden_states).view(*hid_sh)).transpose(1, 2)
                    k = m.k_norm(m.k_proj(hidden_states).view(*hid_sh)).transpose(1, 2)
                    v = m.v_proj(hidden_states).view(*hid_sh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = ar(q, k, cos, sin)
                    kr = rkv(k, m.num_key_value_groups)
                    vr = rkv(v, m.num_key_value_groups)
                    scores = torch.matmul(q, kr.transpose(2, 3)) * m.scaling + ref_add_mask
                    probs = F.softmax(scores, dim=-1)
                    # Record max attention probability on masked keys for all query & decode rows >= 35
                    max_masked_prob[li] = max(max_masked_prob[li], float(probs[:, :, 35:, mask_idx].max().item()))
                    attn_out = torch.matmul(probs, vr).transpose(1, 2).contiguous()
                    gate = torch.sigmoid(m.gate_proj(hidden_states)).unsqueeze(-1)
                    return m.o_proj((attn_out * gate).reshape(*in_sh, -1).contiguous()), probs
                return _ref_fwd

            mod.forward = _make_ref(l_idx, mod, apply_rotary, repeat_kv)
        try:
            out_ref_45 = model_f32(input_ids=full_ids_45, use_cache=False).logits[0].clone()
        finally:
            for l_idx in (1, 3):
                model_f32.model.layers[l_idx].self_attn.__dict__.pop("forward", None)

        self.assertEqual(max_masked_prob[1], 0.0)
        self.assertEqual(max_masked_prob[3], 0.0)
        # Verify final prefill logit (pos 39) AND every single Option-A decode step (pos 40..44) <= 1e-4!
        for step_idx, lg_opt in enumerate(opt_a_step_logits):
            ref_pos = 39 + step_idx
            self.assertLessEqual(
                float((lg_opt - out_ref_45[ref_pos]).abs().max().item()),
                1e-4,
                f"Option-A mismatch at pos {ref_pos}",
            )

        # 4c. Strict future-token perturbation causality check at t=37 (mutate tokens 38, 39)
        ids_mut = ids.clone()
        ids_mut[0, 38] = (int(ids[0, 38]) + 7) % 200 + 10
        ids_mut[0, 39] = (int(ids[0, 39]) + 13) % 200 + 10
        with phase2c_query_kv_mask_context(model, masked_key_indices=mask_idx, start_query_pos=35, target_layers=[1, 3]):
            out_a = model(input_ids=ids, use_cache=False).logits[0, 37].float()
            out_b = model(input_ids=ids_mut, use_cache=False).logits[0, 37].float()
        self.assertLessEqual(float((out_a - out_b).abs().max().item()), 1e-5)

    def test_5_six_layer_replay_denominator_gates_historical_join_and_teardown(self) -> None:
        # 5a. Synthetic prose/header nonzero denominator test + non-hex competitor winner test
        layout_syn = {
            "item_id": "syn",
            "input_tokens": 40,
            "bos_header_span": [0, 4],
            "final_question_span": [32, 38],
            "query_key_span": [34, 36],
            "question_start": 32,
            "last_question_pos": 37,
            "last_prompt_pos": 39,
            "requested_record_index": 1,
            "alternate_record_index": 2,
            "n_records": 3,
            "n_competitor_records": 2,
            "records": [
                {"record_index_1based": 1, "is_valid_hex_uuid": True, "key_span": [4, 7], "value_span": [8, 11]},
                {"record_index_1based": 2, "is_valid_hex_uuid": True, "key_span": [12, 15], "value_span": [16, 19]},
                {"record_index_1based": 3, "is_valid_hex_uuid": False, "key_span": [20, 23], "value_span": [24, 27]},
            ],
        }
        lt = torch.zeros((2, 40), dtype=torch.float32)
        # Put HUGE logits on BOS/header [0..3] and prose [27..31] so records-only normalization would be caught immediately!
        lt[:, 0:4] = 8.0
        lt[:, 27:32] = 8.0
        # Non-hex record 3 value token 25 beats requested value token 9 and alternate value token 17
        lt[:, 9] = 2.0
        lt[:, 17] = 1.0
        lt[:, 25] = 4.0
        lr = 0.6 * lt
        ln = 0.4 * lt
        rows = measure_phase2b1_layer14_row(logits_total=lt, logits_rot=lr, logits_nope=ln, layout=layout_syn)
        # Full causal denominator includes header + prose -> bos_header_mass > 0.4 and record masses sum << 0.1
        self.assertGreater(rows[0]["regions"]["bos_header_mass"], 0.40)
        self.assertLess(rows[0]["req_val_mass"] + rows[0]["comp_val_pool_mass"], 0.05)
        # Non-hex record 3 must win as strongest competitor
        self.assertFalse(rows[0]["req_minus_max_comp_val"]["competitor_is_valid_hex"])
        self.assertEqual(rows[0]["req_minus_max_comp_val"]["competitor_record_index"], 3)
        self.assertAlmostEqual(rows[0]["req_minus_max_comp_val"]["total"], -2.0, places=5)

        # 5b. Multi-global-layer ([1, 3]) probe parity, gate capture, hook counts, and normal + exception teardown
        model = _make_tiny_lfm3(dtype=torch.bfloat16)
        ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        par = verify_phase2c_six_layer_probe_parity(
            model=model, input_ids=ids, layout=layout_syn, capture_positions=[37, 39],
            prefill_chunk_size=16, max_abs_tol=1e-4, target_layers=[1, 3],
        )
        self.assertTrue(par["passed"], par)

        with phase2c_six_layer_probe_context(model, capture_positions=[37, 39], layout=layout_syn, target_layers=[1, 3]) as st:
            chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)
        self.assertEqual(st["call_counts"], {1: 3, 3: 3})
        for l_idx in (1, 3):
            rows39 = st["telemetry"][l_idx][39]
            self.assertEqual(len(rows39), 4)
            for h_row in rows39:
                self.assertGreater(h_row["gate_val"], 0.0)
                self.assertLess(h_row["gate_val"], 1.0)
                self.assertGreaterEqual(h_row["pre_gate_norm"], 0.0)
                self.assertGreaterEqual(h_row["post_gate_norm"], 0.0)
            s = summarize_phase2c_layer_heads(rows39, include_historical_l14_heads=False)
            self.assertEqual(s["n_heads"], 4)
            self.assertIn("gate_val_median", s)

        # Teardown after exceptions for BOTH context managers on BOTH global layers [1, 3]
        for l_idx in (1, 3):
            self.assertNotIn("forward", model.model.layers[l_idx].self_attn.__dict__)
        with self.assertRaises(RuntimeError):
            with phase2c_query_kv_mask_context(model, masked_key_indices=[6, 7], start_query_pos=35, target_layers=[1, 3]):
                raise RuntimeError("boom_mask")
        for l_idx in (1, 3):
            self.assertNotIn("forward", model.model.layers[l_idx].self_attn.__dict__)
        with self.assertRaises(RuntimeError):
            with phase2c_six_layer_probe_context(model, capture_positions=[39], layout=layout_syn, target_layers=[1, 3]):
                raise RuntimeError("boom_probe")
        for l_idx in (1, 3):
            self.assertNotIn("forward", model.model.layers[l_idx].self_attn.__dict__)

        # 5b2. Same-hardware equivalence: phase2b1_layer14_probe_context vs phase2c_six_layer_probe_context (0.0 diff)
        cfg_l14 = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True, trust_remote_code=True)
        cfg_l14.vocab_size = 256; cfg_l14.pad_token_id = 0; cfg_l14.bos_token_id = 1; cfg_l14.eos_token_id = 2
        cfg_l14.hidden_size = 64; cfg_l14.intermediate_size = 128; cfg_l14.num_hidden_layers = 16
        cfg_l14.num_attention_heads = 4; cfg_l14.num_key_value_heads = 2; cfg_l14.head_dim = 16
        cfg_l14.layer_types = ["conv"] * 2 + ["full_attention"] + ["conv"] * 11 + ["full_attention", "conv"]
        torch.manual_seed(17)
        m_l14 = AutoModelForCausalLM.from_config(cfg_l14, trust_remote_code=True).to(dtype=torch.bfloat16).eval()
        with phase2b1_layer14_probe_context(m_l14, capture_positions=[37, 39], layout=layout_syn) as st_2b1:
            chunked_prefill_with_cache(m_l14, ids, prefill_chunk_size=16)
        with phase2c_six_layer_probe_context(m_l14, capture_positions=[37, 39], layout=layout_syn, target_layers=[2, 14]) as st_2c1:
            chunked_prefill_with_cache(m_l14, ids, prefill_chunk_size=16)
        for pos in (37, 39):
            for oh, nh in zip(st_2b1["telemetry"][pos], st_2c1["telemetry"][14][pos]):
                for f in ("req_val_mass", "alt_val_mass", "comp_val_pool_mass"):
                    self.assertEqual(oh[f], nh[f])
                for mf in ("req_minus_alt_val", "req_minus_max_comp_val"):
                    for c in ("total", "rot", "nope"):
                        self.assertEqual(oh[mf][c], nh[mf][c])

        # 5c. Historical Phase 2B.1 Layer-14 cross-run join check on ALL 32 Stage-1 prompts
        hist_p = ROOT / "results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl"
        self.assertTrue(hist_p.is_file(), f"Missing historical Layer-14 probe file: {hist_p}")
        hist_rows = [json.loads(ln) for ln in hist_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        stage1_hist = [r for r in hist_rows if r["condition"] in ("mid_0", "mid_560", "mid_1118", "mid_structured")]
        self.assertEqual(len(stage1_hist), 32)
        mock_p2c = [
            {
                "item_id": r["item_id"],
                "prompt_sha256": r["prompt_sha256"],
                "last_question_pos": r["last_question_pos"],
                "last_prompt_pos": r["last_prompt_pos"],
                "by_layer_all_heads": {
                    "14": {
                        "last_question": copy.deepcopy(r["all_heads_last_question"]),
                        "last_prompt": copy.deepcopy(r["all_heads_last_prompt"]),
                    }
                },
            }
            for r in stage1_hist
        ]
        ok_join = compare_phase2c_with_phase2b1_layer14(phase2c_probe_rows=mock_p2c, phase2b1_probe_rows=hist_rows)
        self.assertTrue(ok_join["passed"], ok_join)
        self.assertEqual(ok_join["n_matched"], 32)
        self.assertEqual(ok_join["max_per_head_mass_diff"], 0.0)
        self.assertEqual(ok_join["max_per_head_margin_diff"], 0.0)

        # Perturb one head mass -> must fail
        bad_mass = copy.deepcopy(mock_p2c)
        bad_mass[0]["by_layer_all_heads"]["14"]["last_prompt"][0]["req_val_mass"] += 0.05
        res_bad_m = compare_phase2c_with_phase2b1_layer14(phase2c_probe_rows=bad_mass, phase2b1_probe_rows=hist_rows)
        self.assertFalse(res_bad_m["passed"])

        # Missing item_id or wrong last_prompt_pos -> must fail
        bad_pos = copy.deepcopy(mock_p2c)
        bad_pos[1]["last_prompt_pos"] += 1
        res_bad_p = compare_phase2c_with_phase2b1_layer14(phase2c_probe_rows=bad_pos, phase2b1_probe_rows=hist_rows)
        self.assertFalse(res_bad_p["passed"])
        self.assertEqual(len(res_bad_p["meta_mismatches"]), 1)

    def test_6_runner_decisions_blindness_resume_and_128tok_budget_regression(self) -> None:
        # 6a. All 5 decision labels + both discordant directions
        self.assertEqual(
            evaluate_phase2c1_decision(
                valid_and_complete=False, invalid_reasons=["empty_mask_parity_fail"],
                mid1118_net_gain=8, mid1118_tables_improved=4, mid1118_mask_k1_switches=4,
                structured_net_gain=8, structured_tables_improved=4, structured_mask_k1_switches=4,
            )["decision"],
            "INVALID_OR_INCOMPLETE",
        )
        d_both = evaluate_phase2c1_decision(
            valid_and_complete=True, invalid_reasons=[],
            mid1118_net_gain=6, mid1118_tables_improved=3, mid1118_mask_k1_switches=3,
            structured_net_gain=5, structured_tables_improved=3, structured_mask_k1_switches=4,
        )
        self.assertEqual(d_both["decision"], "ORACLE_RESCUE_ON_DEV_TABLES")
        self.assertFalse(d_both["authorizes_training_or_deployment"])
        self.assertTrue(d_both["stop_for_owner_review"])

        d_disc1 = evaluate_phase2c1_decision(
            valid_and_complete=True, invalid_reasons=[],
            mid1118_net_gain=6, mid1118_tables_improved=4, mid1118_mask_k1_switches=4,
            structured_net_gain=2, structured_tables_improved=2, structured_mask_k1_switches=1,
        )
        self.assertEqual(d_disc1["decision"], "CONDITION_SPECIFIC_ORACLE_RESCUE")
        self.assertTrue(d_disc1["primary_mid_1118"]["passed_all"])
        self.assertFalse(d_disc1["secondary_mid_structured"]["passed_all"])

        d_disc2 = evaluate_phase2c1_decision(
            valid_and_complete=True, invalid_reasons=[],
            mid1118_net_gain=1, mid1118_tables_improved=1, mid1118_mask_k1_switches=0,
            structured_net_gain=6, structured_tables_improved=3, structured_mask_k1_switches=3,
        )
        self.assertEqual(d_disc2["decision"], "CONDITION_SPECIFIC_ORACLE_RESCUE")
        self.assertFalse(d_disc2["primary_mid_1118"]["passed_all"])
        self.assertTrue(d_disc2["secondary_mid_structured"]["passed_all"])

        self.assertEqual(
            evaluate_phase2c1_decision(
                valid_and_complete=True, invalid_reasons=[],
                mid1118_net_gain=4, mid1118_tables_improved=2, mid1118_mask_k1_switches=2,
                structured_net_gain=2, structured_tables_improved=2, structured_mask_k1_switches=1,
            )["decision"],
            "MIXED_ORACLE_RESULT",
        )
        self.assertEqual(
            evaluate_phase2c1_decision(
                valid_and_complete=True, invalid_reasons=[],
                mid1118_net_gain=0, mid1118_tables_improved=0, mid1118_mask_k1_switches=0,
                structured_net_gain=0, structured_tables_improved=0, structured_mask_k1_switches=0,
            )["decision"],
            "NO_DEMONSTRATED_RESCUE",
        )

        # 6b. Row verifiers: missing, duplicate, stale binding, baseline hooks, mask SHA mismatch
        items = {"i1": {"item_id": "i1", "prompt_sha256": "h1"}}
        good_p = [{
            "item_id": "i1", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1",
            "by_layer_summary": {str(l): {} for l in (2, 6, 10, 14, 18, 22)},
        }]
        verify_phase2c1_probe_rows(
            probe_rows=good_p, items_by_id=items, expected_schedule_ids=["i1"],
            expected_binding_sha="b", expected_device="cuda",
        )
        for bad_p in (
            [],  # missing
            [good_p[0], good_p[0]],  # duplicate
            [{**good_p[0], "provenance_binding_sha256": "stale"}],  # stale binding
            [{**good_p[0], "by_layer_summary": {"14": {}}}],  # incomplete layers
        ):
            with self.assertRaises(ValueError):
                verify_phase2c1_probe_rows(
                    probe_rows=bad_p, items_by_id=items, expected_schedule_ids=["i1"],
                    expected_binding_sha="b", expected_device="cuda",
                )

        cells = {
            "c1": {"cell_id": "c1", "arm": "baseline_unhooked", "prompt_sha256": "h1", "sampling_seed": 7, "candidate_score_order": ["v1", "v2"]},
            "c2": {"cell_id": "c2", "arm": "mask_all_1118", "prompt_sha256": "h1", "sampling_seed": 7, "candidate_score_order": ["v1", "v2"]},
        }
        good_g = [
            {"cell_id": "c1", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "max_new_tokens": 4096, "seed_used": 7, "mask_sha256": None, "hook_call_counts": {}},
            {"cell_id": "c2", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "max_new_tokens": 4096, "seed_used": 7, "mask_sha256": "m1", "hook_call_counts": {str(l): 16 for l in (2, 6, 10, 14, 18, 22)}},
        ]
        good_c = [
            {"cell_id": "c1", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "candidate_score_order": ["v1", "v2"], "mask_sha256": None, "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}}},
            {"cell_id": "c2", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "candidate_score_order": ["v1", "v2"], "mask_sha256": "m1", "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}}},
        ]
        verify_phase2c1_eval_rows(
            gen_rows=good_g, cand_rows=good_c, cells_by_id=cells, expected_cell_ids=["c1", "c2"],
            expected_mask_sha_by_cell={"c1": None, "c2": "m1"}, expected_binding_sha="b", expected_device="cuda",
        )
        for bad_g in (
            [good_g[0]],  # missing cell
            [good_g[0], good_g[0]],  # duplicate cell
            [{**good_g[0], "provenance_binding_sha256": "stale"}, good_g[1]],  # stale binding
            [{**good_g[0], "hook_call_counts": {"14": 1}}, good_g[1]],  # unexpected baseline hooks
            [good_g[0], {**good_g[1], "mask_sha256": "wrong"}],  # mask hash mismatch
        ):
            with self.assertRaises(ValueError):
                verify_phase2c1_eval_rows(
                    gen_rows=bad_g, cand_rows=good_c, cells_by_id=cells, expected_cell_ids=["c1", "c2"],
                    expected_mask_sha_by_cell={"c1": None, "c2": "m1"}, expected_binding_sha="b", expected_device="cuda",
                )

        # 6c. Score-blind operational summary check & resume binding guard
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            clean_sum = td_p / "clean_summary.json"
            clean_sum.write_text(json.dumps({"n_stage2_cells": 40, "operational_by_cell": {"mid_1118__mask_all_1118": {"cap_hits": 1}}}), encoding="utf-8")
            p1_an.check_operational_summary_no_scores(clean_sum)

            leaky_sum = td_p / "leaky_summary.json"
            leaky_sum.write_text(json.dumps({"n_stage2_cells": 40, "accuracy": 0.75}), encoding="utf-8")
            with self.assertRaises(ValueError):
                p1_an.check_operational_summary_no_scores(leaky_sum)

            # Resume guard: refuse overwrite without --resume AND reject stale binding with --resume
            proto_p = td_p / "dummy_proto.md"
            proto_p.write_text("dummy protocol\n", encoding="utf-8")
            run_dir = td_p / "run"
            (run_dir / "raw").mkdir(parents=True)
            (run_dir / "run_manifest.json").write_text(json.dumps({"binding_sha256": "stale_hash"}), encoding="utf-8")
            (run_dir / "raw/responses.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_phase2c1_eval(
                    data_root=ROOT / "data/retrieval_v3/phase2b1",
                    model_dir=ROOT / "models/LFM3-1.7B",
                    protocol_path=proto_p,
                    out_dir=run_dir,
                    device="cpu",
                    resume=False,
                    dry_run=False,
                )
            with self.assertRaises(ValueError):
                run_phase2c1_eval(
                    data_root=ROOT / "data/retrieval_v3/phase2b1",
                    model_dir=ROOT / "models/LFM3-1.7B",
                    protocol_path=proto_p,
                    out_dir=run_dir,
                    device="cpu",
                    resume=True,
                    dry_run=False,
                )

            # Live pre-table budget cutoff inside runner -> writes incomplete_budget_stop.json & raises SystemExit(2)
            budget_dir = td_p / "budget_stop_run"
            with mock.patch("run_retrieval_v3_phase2c1_eval.Lfm3LocalRunner", return_value=object()), mock.patch(
                "run_retrieval_v3_phase2c1_eval.query_live_pod_uptime_seconds", return_value=5000.0
            ):
                with self.assertRaises(SystemExit) as cm:
                    run_phase2c1_eval(
                        data_root=ROOT / "data/retrieval_v3/phase2b1",
                        model_dir=ROOT / "models/LFM3-1.7B",
                        protocol_path=proto_p,
                        out_dir=budget_dir,
                        device="cpu",
                        authorized_limit_usd=0.90,
                        rate_per_hr=0.73,
                        dry_run=False,
                    )
                self.assertEqual(cm.exception.code, 2)
            stop_doc = json.loads((budget_dir / "incomplete_budget_stop.json").read_text(encoding="utf-8"))
            self.assertEqual(stop_doc["status"], "incomplete_budget_cutoff")
            self.assertFalse(stop_doc["budget_log"][0]["allowed"])
            self.assertFalse((budget_dir / "summary.json").exists())

            # Successful verified --resume from existing complete manifest/raw files -> writes score-blind summary.json
            man_doc = json.loads((budget_dir / "run_manifest.json").read_text(encoding="utf-8"))
            b_sha = man_doc["binding_sha256"]
            dev_items_r, _, _ = load_phase2b_dataset(ROOT / "data/retrieval_v3/phase2b1/dev_64k")
            dev_by_id = {it["item_id"]: it for it in dev_items_r}
            s1_sched_r, s2_sched_r = build_phase2c1_schedule(dev_items_r)
            s1_ids_r = [it["item_id"] for _, grp in s1_sched_r for it in grp]
            s2_cells_r = [c for _, grp in s2_sched_r for c in grp]
            res_dir = td_p / "resume_ok_run"
            (res_dir / "raw").mkdir(parents=True)
            (res_dir / "run_manifest.json").write_text(json.dumps(man_doc), encoding="utf-8")
            with (res_dir / "raw/six_layer_probe.jsonl").open("w", encoding="utf-8") as pf:
                for iid in s1_ids_r:
                    pf.write(json.dumps({
                        "item_id": iid, "provenance_binding_sha256": b_sha, "device": "cpu",
                        "prompt_sha256": dev_by_id[iid]["prompt_sha256"], "probe_seconds": 1.0,
                        "by_layer_summary": {str(l): {} for l in (2, 6, 10, 14, 18, 22)},
                    }) + "\n")
            with (res_dir / "raw/responses.jsonl").open("w", encoding="utf-8") as rf, (res_dir / "raw/candidate_scores.jsonl").open("w", encoding="utf-8") as cf:
                for c in s2_cells_r:
                    cid = c["cell_id"]
                    msha = man_doc["mask_summary"][cid]["mask_sha256"]
                    rf.write(json.dumps({
                        "cell_id": cid, "condition": c["condition"], "arm": c["arm"],
                        "provenance_binding_sha256": b_sha, "device": "cpu",
                        "prompt_sha256": c["prompt_sha256"], "max_new_tokens": 4096,
                        "seed_used": c["sampling_seed"], "mask_sha256": msha,
                        "hook_call_counts": {} if c["arm"] == "baseline_unhooked" else {str(l): 16 for l in (2, 6, 10, 14, 18, 22)},
                        "output_tokens": 100, "hit_cap": False, "total_seconds": 5.0, "memory_measurements": {},
                    }) + "\n")
                    cf.write(json.dumps({
                        "cell_id": cid, "condition": c["condition"], "arm": c["arm"],
                        "provenance_binding_sha256": b_sha, "device": "cpu",
                        "prompt_sha256": c["prompt_sha256"], "candidate_score_order": c["candidate_score_order"],
                        "mask_sha256": msha, "total_cand_seconds": 2.0,
                        "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}},
                    }) + "\n")
            res_sum = run_phase2c1_eval(
                data_root=ROOT / "data/retrieval_v3/phase2b1",
                model_dir=ROOT / "models/LFM3-1.7B",
                protocol_path=proto_p,
                out_dir=res_dir,
                device="cpu",
                resume=True,
                dry_run=False,
            )
            self.assertEqual(res_sum["n_stage1_probes"], 32)
            self.assertEqual(res_sum["n_stage2_cells"], 40)
            p1_an.check_operational_summary_no_scores(res_dir / "summary.json")

            # Multi-host sharded assembly & Modal A10 budget gate test
            sh_root = td_p / "shards"
            s1_sh = sh_root / "stage1_probes"
            (s1_sh / "raw").mkdir(parents=True)
            (s1_sh / "run_manifest.json").write_text(json.dumps({**man_doc, "worker_host": "modal-host-s1"}), encoding="utf-8")
            (s1_sh / "raw/six_layer_probe.jsonl").write_text((res_dir / "raw/six_layer_probe.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
            g_all = [json.loads(l) for l in (res_dir / "raw/responses.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            c_all = [json.loads(l) for l in (res_dir / "raw/candidate_scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            t_dirs = []
            for idx_t in range(4):
                tid = f"phase2b1_dev_64k_t00{idx_t}"
                td_sh = sh_root / tid
                (td_sh / "raw").mkdir(parents=True)
                (td_sh / "run_manifest.json").write_text(json.dumps({**man_doc, "worker_host": f"modal-host-t{idx_t}"}), encoding="utf-8")
                (td_sh / "raw/responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in g_all if r["cell_id"].startswith(tid)), encoding="utf-8")
                (td_sh / "raw/candidate_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in c_all if r["cell_id"].startswith(tid)), encoding="utf-8")
                t_dirs.append(td_sh)
            asm_dir = td_p / "assembled"
            asm_sum = assemble_and_verify_phase2c1_shards(
                data_root=ROOT / "data/retrieval_v3/phase2b1",
                stage1_shard_dir=s1_sh,
                stage2_table_shard_dirs=t_dirs,
                dest_dir=asm_dir,
                expected_protocol_sha256=man_doc["binding"]["protocol_sha256"],
                expected_device="cpu",
            )
            self.assertEqual(asm_sum["n_stage1_probes"], 32)
            self.assertEqual(asm_sum["n_stage2_cells"], 40)
            self.assertEqual(len(asm_sum["worker_hosts"]), 5)
            p1_an.check_operational_summary_no_scores(asm_dir / "summary.json")

            # Addendum-bound Stage-2 assembly preserves distinct stage1_binding_sha256 vs stage2_binding_sha256
            add_p = td_p / "addendum.md"
            add_p.write_text("retrospective cross-GPU addendum\n", encoding="utf-8")
            from lfm3_lc.provenance import sha256_file as _sha_f, sha256_json as _sha_j
            add_sha = _sha_f(add_p)
            s2_bind_doc = {**man_doc["binding"], "addendum_path": add_p.name, "addendum_sha256": add_sha}
            s2_bsha = _sha_j(s2_bind_doc)
            self.assertNotEqual(s2_bsha, b_sha)
            t_dirs_add = []
            for idx_t in range(4):
                tid = f"phase2b1_dev_64k_t00{idx_t}"
                td_sh = td_p / "shards_add" / tid
                (td_sh / "raw").mkdir(parents=True)
                (td_sh / "run_manifest.json").write_text(json.dumps({**man_doc, "binding": s2_bind_doc, "binding_sha256": s2_bsha, "worker_host": f"modal-a10-t{idx_t}"}), encoding="utf-8")
                (td_sh / "raw/responses.jsonl").write_text("".join(json.dumps({**r, "provenance_binding_sha256": s2_bsha}) + "\n" for r in g_all if r["cell_id"].startswith(tid)), encoding="utf-8")
                (td_sh / "raw/candidate_scores.jsonl").write_text("".join(json.dumps({**r, "provenance_binding_sha256": s2_bsha}) + "\n" for r in c_all if r["cell_id"].startswith(tid)), encoding="utf-8")
                t_dirs_add.append(td_sh)
            asm_add_dir = td_p / "assembled_add"
            asm_add = assemble_and_verify_phase2c1_shards(
                data_root=ROOT / "data/retrieval_v3/phase2b1",
                stage1_shard_dir=s1_sh,
                stage2_table_shard_dirs=t_dirs_add,
                dest_dir=asm_add_dir,
                expected_protocol_sha256=man_doc["binding"]["protocol_sha256"],
                expected_addendum_sha256=add_sha,
                expected_device="cpu",
            )
            self.assertEqual(asm_add["stage1_binding_sha256"], b_sha)
            self.assertEqual(asm_add["stage2_binding_sha256"], s2_bsha)
            self.assertEqual(asm_add["binding"]["addendum_sha256"], add_sha)
            p1_an.check_operational_summary_no_scores(asm_add_dir / "summary.json")

            # Modal A10 rate gate check in temp ledger
            tmp_led = td_p / "v3_ledger.json"
            load_v3_ledger(tmp_led)
            reconcile_v3_billing(tmp_led, stage="test", monthly_total_billed_usd=11.81, verified_remaining_promo_usd=18.19)
            g_a10 = check_v3_modal_job_gate(
                tmp_led, phase="phase2", timeout_seconds=1500, projected_remaining_phase_raw_usd=1.20,
                rate_usd_per_sec=MODAL_A10_USD_PER_SEC,
            )
            self.assertTrue(g_a10["allowed"], g_a10)
            self.assertAlmostEqual(g_a10["full_timeout_cost_plus_overhead_usd"], round(1500 * MODAL_A10_USD_PER_SEC + 0.02, 4), places=4)

        # 6d. Budget cutoff & explicit 128-token output-forecast regression test (`phase2c_plan.md` line 175)
        dev_items, _, _ = load_phase2b_dataset(ROOT / "data/retrieval_v3/phase2b1/dev_64k")
        _, s2_sched = build_phase2c1_schedule(dev_items)
        all_40_cells = [c for _, grp in s2_sched for c in grp]
        saved_lens = load_phase2b1_saved_output_lengths(ROOT / "reports/retrieval_v3/phase2b1/phase2b1_items.csv")
        self.assertEqual(sum(saved_lens[c["item_id"]] for c in all_40_cells), 47410)

        # Scenario where pilot speed = 15 tok/s (~0.0667 s/tok), elapsed = 600s, rate = $0.73/hr, limit = $0.90:
        #   - Wrong 128-tok forecast (5,120 tok) -> ~1,140s remaining -> ~$0.46 total -> WRONGLY ALLOWED!
        #   - Realistic Phase 2B.1 full-output forecast (47,410 tok) -> ~3,960s remaining -> ~$1.17 total -> BLOCKED!
        naive_128_lens = {c["item_id"]: 128 for c in all_40_cells}
        kw_common = dict(
            remaining_probe_count=32,
            remaining_cells=all_40_cells,
            probe_seconds_per_prompt=6.5,
            baseline_prefill_s=4.8,
            baseline_decode_s_per_tok=1.0 / 15.0,
            baseline_cand_s=5.0,
            masked_prefill_s=5.2,
            masked_decode_s_per_tok=1.0 / 15.0,
            masked_cand_s=5.3,
            elapsed_pod_seconds=600.0,
            rate_per_hr=0.73,
            authorized_limit_usd=0.90,
        )
        wrong_128 = project_phase2c1_budget(saved_output_tokens_by_item=naive_128_lens, **kw_common)
        real_full = project_phase2c1_budget(saved_output_tokens_by_item=saved_lens, **kw_common)
        self.assertTrue(wrong_128["allowed"], wrong_128)
        self.assertEqual(wrong_128["projected_output_tokens"], 5120)
        self.assertFalse(real_full["allowed"], real_full)
        self.assertEqual(real_full["projected_output_tokens"], 47410)
        self.assertGreater(real_full["projected_total_usd"], 0.90)

        # Fast RTX PRO 4500 speed (~36 tok/s) fits comfortably under $0.90, and extra 4,096 cap hit increases cost
        fast_kw = {**kw_common, "baseline_decode_s_per_tok": 1.0 / 36.0, "masked_decode_s_per_tok": 1.0 / 34.0, "elapsed_pod_seconds": 360.0}
        fast_base = project_phase2c1_budget(saved_output_tokens_by_item=saved_lens, extra_cap_hit_tokens=0, **fast_kw)
        fast_sens = project_phase2c1_budget(saved_output_tokens_by_item=saved_lens, extra_cap_hit_tokens=4096, **fast_kw)
        self.assertTrue(fast_base["allowed"], fast_base)
        self.assertGreater(fast_sens["projected_total_usd"], fast_base["projected_total_usd"])
        self.assertEqual(fast_sens["projected_output_tokens"], 47410 + 4096)

        # Unverified / invalid rate stops safely
        with self.assertRaises(ValueError):
            project_phase2c1_budget(saved_output_tokens_by_item=saved_lens, **{**fast_kw, "rate_per_hr": 0.0})


if __name__ == "__main__":
    unittest.main()
