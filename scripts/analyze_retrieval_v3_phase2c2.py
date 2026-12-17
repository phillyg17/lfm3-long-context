"""Strict offline analysis of the original, complete Phase 2C-2 exports."""
import csv
import json
import sys
from statistics import mean
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lfm3_lc.phase2c2 import (ARMS, TASKS, FP, schedule, verify_rows, select, grade_control, decide,
                               forecast, TIMEOUTS)
from lfm3_lc.provenance import sha256_file,sha256_text,sha256_json,checkpoint_manifest_hashes
from lfm3_lc.phase2b1 import grade_phase2b1_item_offline
from lfm3_lc.retrieval_v3 import derive_group_seed

DATA = ROOT/"data/retrieval_v3/phase2c2"
OUT = ROOT/"results/retrieval_v3/phase2c2"
REPORT = ROOT/"reports/retrieval_v3/phase2c2"
PLAN = ROOT/"protocols/retrieval_v3_phase2c2.md"


def check(ok):
    if not ok:
        raise ValueError("INVALID_OR_INCOMPLETE")


def read(p):
    return json.loads(p.read_text())


def validated():
    from transformers import AutoTokenizer
    check(not (OUT/"halt.json").exists())
    pins=json.loads(PLAN.read_text().split("~~~json\n")[1].split("\n~~~")[0])
    check(all(sha256_file(ROOT/k)==v for k,v in pins.items()))
    complete=read(OUT/"complete.json")
    check(len(complete)==10 and all(sha256_file(OUT/k)==v for k,v in complete.items()))
    model=ROOT/"models/LFM3-1.7B"
    check(checkpoint_manifest_hashes(model)["checkpoint_fingerprint"]==FP)
    tk=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=True)
    manifest=read(DATA/"manifest.json")
    prompts=read(DATA/"requests.json")
    items={r["item_id"]:r for r in manifest["items"]}
    tasks={k:x["task"] for k,x in items.items()}
    cells=schedule(manifest["items"])
    run=read(OUT/"run.json")
    check(run["protocol"]==sha256_file(PLAN) and run["preflight"]==sha256_file(OUT/"preflight.json"))
    check(run["schedule"]==cells==manifest["schedule"] and len(cells)==36)
    binding=sha256_json(dict(protocol=run["protocol"],preflight=run["preflight"],schedule=cells))
    check(run["binding"]==binding)
    ledger=read(OUT.parent/"ledger.json")
    jobs=[e for e in ledger["entries"] if e["stage"]=="phase2c2"]
    check(len(jobs)==3)
    records=[]
    for idx,name in enumerate(("pilot","shard_0","shard_1")):
        p=OUT/(name+".jsonl")
        receipt=read(OUT/(name+"_receipt.json"))
        worker=read(OUT/(name+"_worker.json"))
        g=read(OUT/(name+"_gate.json"))
        check(receipt["binding"]==binding==worker["binding"] and worker["checkpoint"]==FP)
        check("A10" in worker["gpu"] and all(pins[k]==v for k,v in worker["sources"].items()))
        check(sha256_file(p)==receipt["sha256"] and sha256_file(OUT/(name+"_worker.json"))==receipt["worker_sha256"])
        check(g["v3"]["allowed"] and g["gate"]["total"]<=.75 and g["forecast"]==forecast(records,tasks))
        if idx:
            check(g["pilot_sha"]==sha256_file(OUT/"pilot.jsonl"))
        check(jobs[idx]["status"]=="completed" and receipt["job_id"]==jobs[idx]["job_id"]
              and jobs[idx]["timeout_seconds"]==TIMEOUTS[idx] and receipt["wall"]<=TIMEOUTS[idx])
        rows=list(map(json.loads,p.read_text().splitlines()))
        verify_rows(rows,[c for c in cells if c["shard"]==idx-1],binding,"cuda",cap=4096 if idx else 128)
        if not idx:
            check([r["triggered"] for r in rows]==[False,True,False,False])
            check(rows[2]["generated_token_ids"]==rows[3]["generated_token_ids"])
        for r in rows:
            meta=items[r["item_id"]]
            orig=prompts[r["item_id"]]
            check(derive_group_seed(meta["group"],42)==r["seed"])
            check(sha256_text(orig)==r["prompt_sha256"]==meta["prompt_sha256"])
            active=r["arm"]=="window"
            text,kept=select(orig,tk) if active else (orig,None)
            check(kept==(meta["kept_lines"] if active else None))
            check(sha256_json(kept)==r["keep_sha256"] and r["triggered"]==(kept is not None))
            rendered=tk.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                            add_generation_prompt=True,enable_thinking=False)
            check(sha256_text(rendered)==r["rendered_sha256"]==meta["selected_sha256" if active else "rendered_sha256"])
            check(len(tk.encode(rendered,add_special_tokens=False))==r["input_tokens"])
            check(tk.decode(r["generated_token_ids"],skip_special_tokens=False)==r["raw_generation"])
        records.extend(rows)
    return [r for r in records if r["shard"]>=0],items,prompts


def performance(rows):
    m=[r["memory_measurements"] for r in rows]
    return dict(n=len(rows), mean_input=mean(r["input_tokens"] for r in rows),
                mean_output=mean(r["output_tokens"] for r in rows),
                elapsed_s=mean(r["elapsed_s"] for r in rows),
                selector_s=mean(r["selector_s"] for r in rows),
                prefill_s=mean(r["prefill_seconds"] for r in rows),
                decode_ms_token=1000*sum(r["decode_seconds"] for r in rows)/max(1,sum(r["output_tokens"] for r in rows)),
                peak_allocated=max(x["cuda_peak_allocated_mb"] for x in m),
                peak_reserved=max(x["cuda_peak_reserved_mb"] for x in m),
                caps=sum(r["hit_cap"] for r in rows))


def analyze():
    rows,items,prompts=validated()
    pairs={}
    diagnostics={}
    for r in rows:
        iid,arm=r["item_id"],r["arm"]
        x=items[iid]
        if x["task"]=="dense":
            g=grade_phase2b1_item_offline(raw_generation=r["raw_generation"],hit_cap=r["hit_cap"],
                         stop_reason=r["stop_reason"],item_meta=x,prompt_text=prompts[iid])
            diagnostics[r["cell_id"]]=g
            score=int(g["final_answer_correct"] and not r["hit_cap"])
        else:
            score=grade_control(r["raw_generation"],x["references"][0],r["hit_cap"])
        pair=pairs.setdefault(iid,dict(item_id=iid,group=x["group"],task=x["task"]))
        pair[arm]=score
        pair[arm+"_tokens"]=r["input_tokens"]
        pair[arm+"_caps"]=int(r["hit_cap"])
        pair[arm+"_seconds"]=r["elapsed_s"]
        pair[arm+"_out"]=r["output_tokens"]
    dense=[]
    ctrl=[]
    for v in pairs.values():
        v["delta"]=v["window"]-v["baseline"]
        (dense if v["task"]=="dense" else ctrl).append(v)
    check(len(dense)==len(ctrl)==8)
    groups=sorted({v["group"] for v in dense})
    table={k:sum(x["delta"] for x in dense if x["group"]==k) for k in groups}
    check(len(table)==4)
    perf={}
    for label in ("all","dense","controls"):
        perf[label]={a:performance([r for r in rows if r["arm"]==a and
             (label=="all" or (items[r["item_id"]]["task"]=="dense")== (label=="dense"))]) for a in ARMS}
    latency=perf["all"]["window"]["elapsed_s"]/perf["all"]["baseline"]["elapsed_s"]
    memory=perf["all"]["window"]["peak_allocated"]/perf["all"]["baseline"]["peak_allocated"]
    result=decide(sum(table.values()),sum(v>0 for v in table.values()),
                  sum(v["window_caps"]-v["baseline_caps"] for v in dense),sum(v["baseline"] for v in ctrl),
                  sum(v["delta"]<0 for v in ctrl),sum(v["delta"]<0 and v["task"]=="first" for v in ctrl),latency,memory)
    def contrast(values,strata):
        rng=np.random.default_rng(42)
        draws=sum(rng.choice(s,(10000,len(s))).sum(axis=1) for s in strata)
        return dict(baseline=sum(x["baseline"] for x in values),window=sum(x["window"] for x in values),
                    wins=sum(x["delta"]>0 for x in values),losses=sum(x["delta"]<0 for x in values),
                    ties=sum(x["delta"]==0 for x in values),delta_pp=100*mean(x["delta"] for x in values),
                    ci95_pp=np.percentile(draws*100/len(values),[2.5,97.5]).tolist())
    doc=dict(decision=result,protocol_sha256=sha256_file(PLAN),complete_sha256=sha256_file(OUT/"complete.json"),
             dense=contrast(dense,[list(table.values())]),by_table=table,
             controls=contrast(ctrl,[[x["delta"] for x in ctrl if x["task"]==t] for t in TASKS]),
             performance=perf,latency_ratio=latency,peak_ratio=memory,diagnostics=diagnostics)
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/"pairs.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=dense[0].keys())
        writer.writeheader()
        writer.writerows(dense+ctrl)
    with (OUT/"analysis_summary.json").open("x") as f:
        json.dump(doc,f,indent=2)
    print(result,doc["dense"],doc["controls"])


if __name__=="__main__":
    analyze()
