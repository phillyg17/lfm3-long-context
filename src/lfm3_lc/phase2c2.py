"""A query-conditioned, token-only context selection screen. No model hooks."""
from collections import Counter
import math
import re

ARMS = ("baseline", "window")
TASKS = ("numeric", "first", "tracking", "frequency")
FP = "877972c76376710f377f06b5"
REV = "f382538cba9c99c6706a608e91c567c7b530b751"


def choose_blocks(lines):
    """Input is only sequences of token IDs, split at newlines, final line the query.

    Count distinct query six-grams unique to one body block. A weak or
    ambiguous match preserves the original prompt. No line syntax is assumed.
    """
    if len(lines) < 3 or sum(map(len, lines)) < 8192 or len(lines[-1]) > 128:
        return None
    query = lines[-1]
    grams = {tuple(query[j:j+6]) for j in range(len(query)-5)}
    if len(grams) < 3:
        return None
    hits, starts = [], []
    sizes = 0
    for idx, line in enumerate(lines[:-1]):
        if not idx or sizes + len(line) > 1024:
            starts.append(idx)
            hits.append(set())
            sizes = 0
        sizes += len(line)
        hits[-1].update(grams.intersection(tuple(line[j:j+6]) for j in range(len(line)-5)))
    df = Counter(g for group in hits for g in group)
    scores = [sum(df[g] == 1 for g in group) for group in hits]
    if len(scores) <= 5 or max(scores) < 3 or scores.count(max(scores)) != 1:
        return None
    win = scores.index(max(scores))
    keep = {0, win-1, win, win+1, len(scores)-1}
    edges = starts + [len(lines)-1]
    return [i for b in range(len(scores)) if b in keep for i in range(edges[b], edges[b+1])] + [len(lines)-1]


def select(prompt, tokenizer):
    parts = prompt.splitlines(keepends=True)
    lines = tokenizer(parts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    keep = choose_blocks(lines)
    if keep is None:
        return prompt, None
    return "".join(parts[i] for i in keep), keep


def grade_control(text, answer, capped):
    # Permit markdown wrappers, a single answer label and terminal punctuation.
    clean = re.sub(r"[*\x60_]", "", text.strip().lower()).strip()
    match = re.fullmatch(r"(?:(?:the )?(?:final )?answer(?: is)?\s*[:=]?\s*)?([a-z]+|[0-9]+)[.!]?", clean)
    return int(not capped and match is not None and match[1] == answer.lower())


def decide(gain, improved, dense_caps_delta, ctrl_base, losses, first_losses, latency, memory):
    if not all(math.isfinite(v) and v > 0 for v in (latency, memory)):
        raise ValueError("invalid resource ratio")
    if ctrl_base < 6:
        return "CONTROLS_INCONCLUSIVE"
    if (gain >= 4 and improved >= 3 and dense_caps_delta <= 0 and losses <= 1
            and first_losses == 0 and latency <= 1.15 and memory <= 1.10):
        return "ADVANCE_TO_CONFIRMATION_REVIEW"
    return "NO_QUALIFYING_REMEDY"


def schedule(items):
    out = []
    for x in items:
        i = x["order"]
        arms = ARMS if i % 2 == 0 else ARMS[::-1]
        for arm in arms:
            out.append(dict(item_id=x["item_id"], seed=x["seed"], arm=arm,
                            cell_id=x["item_id"]+"__"+arm, shard=x["shard"]))
    if len(set(c["cell_id"] for c in out)) != len(out):
        raise ValueError("duplicate schedule")
    return out


def verify_rows(rows, expected, binding, device, cap=4096):
    if len(rows) != len(expected):
        raise ValueError("incomplete schedule")
    for r, c in zip(rows, expected):
        if (any(r[k] != v for k, v in c.items()) or r["binding"] != binding or
                r["device"] != device or r["output_tokens"] != len(r["generated_token_ids"])
                or r["stop_reason"] not in ("length","eos") or
                r["hit_cap"] != (r["stop_reason"] == "length") or
                not 0 <= r["output_tokens"] <= cap or r["hit_cap"] != (r["output_tokens"] == cap)):
            raise ValueError("cell identity or output mismatch")
        for key in ("elapsed_s","prefill_seconds","total_seconds"):
            if not 0 < float(r[key]) < 1800:
                raise ValueError("invalid timings")


RATE = 0.0003368334
TIMEOUTS = (210,820,820)
OVERHEAD = 0.02


def forecast(completed, tasks):
    """One full shard, balanced prefill lengths and trigger paths."""
    from statistics import mean
    costs = {}
    for arm in ARMS:
        for kind in ("dense", "other"):
            rows = [r for r in completed if r["arm"] == arm and
                    (tasks[r["item_id"]] == "dense") == (kind == "dense")]
            obs = [r["output_tokens"] for r in rows if r["shard"] >= 0]
            length = max(1250 if kind == "dense" else 192, mean(obs) if obs else 0)
            overhead = max(11 if kind == "dense" and arm == "baseline" else 3,
                           mean(r["elapsed_s"] - r["decode_seconds"] for r in rows) if rows else 0)
            rates = [r["decode_seconds"]/r["output_tokens"] for r in rows if r["output_tokens"] >= 8]
            decode = max(0.031,mean(rates) if rates else 0)
            costs[arm+"_"+kind] = dict(output=length, setup_prefill=overhead,
                                        decode=decode, seconds=4*(overhead+length*decode))
    return dict(cells=costs, shard_seconds=1.25*(60+math.fsum(x["seconds"] for x in costs.values())))


def gate(index, forecast_s, elapsed, pending, promo, phase2, overall):
    vals = (forecast_s, elapsed, pending, promo, phase2, overall)
    if not all(math.isfinite(v) and v >= 0 for v in vals) or forecast_s <= 0:
        raise ValueError("invalid budget inputs")
    exposure = sum(t*RATE+OVERHEAD for t in TIMEOUTS[index:])
    projected = (min(2,3-index)*forecast_s+(170 if index==0 else 0))*RATE+(3-index)*OVERHEAD
    total = elapsed + pending + max(exposure,projected)
    if (index not in range(3) or forecast_s > 820 or total > 0.75 or
            promo - total < 4 or phase2 + total > 2.75 or overall + total > 8.25):
        raise ValueError("HARD STOP: insufficient time or credits")
    return dict(exposure=exposure, projected=projected, total=total)
