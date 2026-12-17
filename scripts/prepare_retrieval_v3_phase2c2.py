"""Generate a fresh paired screen and disjoint timing prompts offline."""
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from prepare_retrieval_v3_phase2b1 import prior_ids, matched_targets, schedule as crossing
from lfm3_lc.phase1b import _draw_unique_uuid
from lfm3_lc.phase2b import build_phase2b_span_layout
from lfm3_lc.phase2c2 import TASKS, FP, select, schedule
from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_text, sha256_json, sha256_file
from lfm3_lc.retrieval_v3 import HEADER_TEXT, _question_text, _row_text, derive_group_seed, UUID_RE

DEST = ROOT/"data/retrieval_v3/phase2c2"


def dense(tk, idx, seed, used, pilot=False):
    rng = random.Random(seed)
    targets = matched_targets(tk, rng, used)
    rows = [(_draw_unique_uuid(rng, used), _draw_unique_uuid(rng, used)) for _ in range(1118)]
    first, order = crossing(idx)
    slots = [556,564] if first else [564,556]
    for slot, pair in sorted(zip(slots, targets)):
        rows.insert(slot, pair)
    body = HEADER_TEXT + "".join(_row_text(*row) for row in rows)
    if len(set(UUID_RE.findall(body))) != 2240:
        raise ValueError("duplicate")
    group = "phase2c2_" + ("timing" if pilot else f"t{idx:03d}")
    for rank, query in enumerate(order):
        n = int(query[1])-1
        k, v = targets[n]
        ak, av = targets[1-n]
        prompt = body + _question_text(k, variant="A")
        if prompt.count(k) != 2 or prompt.count(v) != 1:
            raise ValueError("invalid binding")
        yield dict(item_id=group+"_"+query, task="dense", group=group, generator_seed=seed,
                   order=idx+rank, shard=-1 if pilot else idx//2, prompt=prompt, condition="mid_1118",
                   target_key=k, references=[v], alternate_key=ak, alternate_value=av,
                   current_first_key=rows[0][0], current_first_value=rows[0][1],
                   requested_row_1based=slots[n]+1, alternate_row_1based=slots[1-n]+1)
        if pilot:
            break


def control(task, rep, seed, pilot=False):
    rng = random.Random(seed)
    group = f"phase2c2_{task}_{seed}"
    if task in ("numeric","first"):
        # Include non-UUID queries with enough overlap to exercise the active path.
        keys = [rng.randrange(10**32,10**33) for _ in range(660)]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate numeric key")
        vals = rng.sample(range(100000,1000000), len(keys))
        pos = 0 if task == "first" else (180 if not rep else 480)
        key, ans = str(keys[pos]), str(vals[pos])
        header = "The following ledger associates each account with one six-digit code.\n"
        body = "".join(f"Account {k} has code {v}.\n" for k,v in zip(keys,vals))
        question = f"What is the code for account {key}? Output only the six digits."
    elif task == "tracking":
        key = rng.choice(["amber","jade","silver","saffron"])
        ans = str(rng.randrange(100000,999999))
        header = "Track assignments in order. A copied value stays unchanged until reassigned.\n"
        lines = [f"Register p{n} holds {rng.randrange(10000,99999)}.\n" for n in range(1050)]
        lines[200] = f"Register start holds {ans}.\n"
        lines[610] = "Register relay copies register start.\n"
        lines[960] = f"Register {key} copies register relay.\n"
        body = "".join(lines)
        question = f"Which number does register {key} hold at the end? Output only its digits."
    else:
        words = rng.sample("apple orange melon cherry peach grape banana lemon plum mango pear lime".split(), 10)
        ans = words[0]
        bag = [ans]*3500 + [w for w in words[1:] for _ in range(650)]
        rng.shuffle(bag)
        header = "Identify the most frequent word in the list below.\n"
        body = "".join(" ".join(bag[i:i+25])+"\n" for i in range(0,len(bag),25))
        question = "Which word occurs most often in the list? Output that word alone."
    return dict(item_id=group, group=group, task=task, generator_seed=seed, order=rep,
                shard=-1 if pilot else rep, prompt=header+body+question, references=[ans])


def render(tk, prompt):
    return tk.apply_chat_template([{"role":"user","content":prompt}], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)


def prepare():
    from transformers import AutoTokenizer
    model = ROOT/"models/LFM3-1.7B"
    if checkpoint_manifest_hashes(model)["checkpoint_fingerprint"] != FP:
        raise ValueError("model mismatch")
    tk = AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=True)
    hashes, used, prior = prior_ids()
    for split in ("timing_64k","dev_64k"):
        p = ROOT/"data/retrieval_v3/phase2b1"/split/"prompts.jsonl.gz"
        with gzip.open(p, "rt") as f:
            prev = list(map(json.loads, f))
        for r in prev:
            used.update(u.lower() for u in UUID_RE.findall(r["prompt"]))
            hashes.add(r["prompt_sha256"])
        prior[str(p.relative_to(ROOT))] = len(prev)
    rows = list(dense(tk,0,323000,used,True)) + [control("tracking",0,323001,True)]
    for i in range(4):
        rows.extend(dense(tk,i,323100+i,used))
    for j,task in enumerate(TASKS):
        rows.extend(control(task,rep,323200+2*j+rep) for rep in range(2))
    requests, labels = {}, []
    for r in rows:
        text = r.pop("prompt")
        digest = sha256_text(text)
        if digest in hashes:
            raise ValueError("prompt collision")
        hashes.add(digest)
        r.update(seed=derive_group_seed(r["group"],42), prompt_sha256=digest)
        rendered = render(tk,text)
        if r["task"]=="dense":
            r["spans"] = build_phase2b_span_layout(tokenizer=tk, rendered_prompt=rendered,
                requested_key=r["target_key"],requested_value=r["references"][0],
                alternate_key=r["alternate_key"],alternate_value=r["alternate_value"],
                first_key=r["current_first_key"], first_value=r["current_first_value"])
        selected,keep=select(text,tk)
        r.update(rendered_sha256=sha256_text(rendered), selected_sha256=sha256_text(render(tk,selected)),
                 input_tokens=len(tk.encode(rendered,add_special_tokens=False)),kept_lines=keep,
                 selected_tokens=len(tk.encode(render(tk,selected),add_special_tokens=False)))
        if r["task"]=="dense" and not 62000 <= r["input_tokens"] <= 65536:
            raise ValueError("unexpected dense length")
        requests[r["item_id"]] = text
        labels.append(r)
        print(r["item_id"],r["input_tokens"],r["selected_tokens"])
    manifest = dict(items=labels,schedule=schedule(rows),prior=prior)
    if len(manifest["schedule"])!=36:
        raise ValueError("coverage")
    DEST.mkdir(parents=True,exist_ok=False)
    for name,doc in [("requests",requests),("manifest",manifest)]:
        with (DEST/(name+".json")).open("x") as f:
            json.dump(doc,f,sort_keys=True,indent=1)
    print(sha256_file(DEST/"requests.json"),sha256_file(DEST/"manifest.json"))


if __name__=="__main__":
    prepare()
