"""Combined development screen, leaving the stopped original study unchanged."""
import csv
import json
import math
import sys
from statistics import mean
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lfm3_lc.phase2c2 import ARMS,TASKS,FP,select,grade_control,decide
from lfm3_lc.phase2c2_followup import (gate,split,read,check,verify_pins,prior_rows,match_worker,
        check_selection,OLD,STAGE,JOBS,LIMITS,verify_rows,PLAN,DATA,OUT,LEDGER,RATE)
from lfm3_lc.provenance import sha256_file,sha256_text,sha256_json,checkpoint_manifest_hashes
from lfm3_lc.retrieval_v3 import derive_group_seed
from lfm3_lc.phase2b1 import grade_phase2b1_item_offline
from analyze_retrieval_v3_phase2c2 import performance
REPORT=ROOT/"reports/retrieval_v3/phase2c2_followup"


def validated():
    from transformers import AutoTokenizer
    check(not (OUT/"halt.json").exists())
    verify_pins(PLAN)
    complete=read(OUT/"complete.json")
    check(set(complete)=={"run.json"}|{n+"_"+k+".json" for k in ("worker","receipt","gate") for n in JOBS})
    check(all(sha256_file(OUT/k)==v for k,v in complete.items()))
    manifest=read(DATA/"manifest.json")
    prompts=read(DATA/"requests.json")
    items={r["item_id"]:r for r in manifest["items"]}
    ledger=read(LEDGER)
    rows=prior_rows(manifest,ledger)
    batches=split(manifest)
    run=read(OUT/"run.json")
    binding=run.pop("binding")
    check(sha256_json(run)==binding and run["jobs"]==dict(zip(JOBS,batches)))
    check(run["protocol"]==sha256_file(PLAN) and run["old_export"]==sha256_file(OLD/"shard_0.jsonl"))
    check(run["preflight"]==sha256_file(OUT/"preflight.json"))
    a=read(OUT/"preflight.json")
    check(a["verified"] and a["rate"]==RATE and sha256_file(OUT/a["account_file"])==a["account_sha256"])
    entries=[j for j in ledger["entries"] if j["stage"]==STAGE]
    check(len(entries)==2)
    cost=0
    for i,name in enumerate(JOBS):
        wp=OUT/(name+"_worker.json")
        match_worker(read(wp),binding)
        r=read(OUT/(name+"_receipt.json"))
        path=OUT/(name+".jsonl")
        check(sha256_file(wp)==r["worker_sha256"] and sha256_file(path)==r["sha256"] and r["binding"]==binding)
        e=entries[i]
        check(e["job_id"]==r["job_id"] and e["status"]=="completed" and
              e["shard_id"]==name and e["timeout_seconds"]==LIMITS[i] and e["n_requests"]==len(batches[i]))
        g=read(OUT/(name+"_gate.json"))
        check(g["v3"]["allowed"] and g["elapsed"]==max(g["billing"]["monthly"]-a["monthly"],cost))
        check(g["gate"]==gate(i,a["holdback"],g["elapsed"],a["remaining"],
                     a["prior_ledger"]["by_phase_usd"]["phase2"],a["prior_ledger"]["total_usd"]))
        check(r["estimated_usd"]==r["wall"]*RATE and 0<r["wall"]<=LIMITS[i])
        cost+=r["estimated_usd"]
        check(max(cost,r["billing"]["monthly"]-a["monthly"])+a["holdback"]<=.75)
        batch=list(map(json.loads,path.read_text().splitlines()))
        verify_rows(batch,batches[i],binding,"cuda")
        rows.extend(batch)
    expected=[c for shard in (0,1) for c in manifest["schedule"] if c["shard"]==shard]
    check([r["cell_id"] for r in rows]==[c["cell_id"] for c in expected] and len(rows)==32)
    model=ROOT/"models/LFM3-1.7B"
    check(checkpoint_manifest_hashes(model)["checkpoint_fingerprint"]==FP)
    tk=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=True)
    for r in rows:
        iid=r["item_id"]
        x=items[iid]
        check_selection(r,x)
        orig=prompts[iid]
        check(sha256_text(orig)==r["prompt_sha256"] and derive_group_seed(x["group"],42)==r["seed"])
        text,keep=select(orig,tk) if r["arm"]=="window" else (orig,None)
        check(sha256_json(keep)==r["keep_sha256"])
        rendered=tk.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                           add_generation_prompt=True,enable_thinking=False)
        check(sha256_text(rendered)==r["rendered_sha256"])
        check(len(tk.encode(rendered,add_special_tokens=False))==r["input_tokens"])
        check(tk.decode(r["generated_token_ids"],skip_special_tokens=False)==r["raw_generation"])
    return rows,items,prompts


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
    n=doc["controls"]["wins"]+doc["controls"]["losses"]
    k=min(doc["controls"]["wins"],doc["controls"]["losses"])
    doc["controls"]["exact_mcnemar_p"]=min(1,2*sum(math.comb(n,j) for j in range(k+1))/2**n)
    doc.update(original_decision="INVALID_OR_INCOMPLETE",design="paired development follow-up",
               original_export_sha256=sha256_file(OLD/"shard_0.jsonl"),n_verified=32,
               new_exports={n:sha256_file(OUT/(n+".jsonl")) for n in JOBS})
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
