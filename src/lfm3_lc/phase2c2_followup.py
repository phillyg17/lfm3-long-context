"""Frozen timing model and cross-run checks. No answer scoring or network calls."""
import json
import math
from pathlib import Path

from .phase2c2 import RATE, OVERHEAD, schedule, verify_rows
from .provenance import sha256_file, sha256_json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"data/retrieval_v3/phase2c2"
OLD = ROOT/"results/retrieval_v3/phase2c2"
OUT = OLD.parent/"phase2c2_followup"
PLAN = ROOT/"protocols/retrieval_v3_phase2c2_followup.md"
PARENT = ROOT/"protocols/retrieval_v3_phase2c2.md"
LEDGER = OLD.parent/"ledger.json"
STAGE = "phase2c2_followup"
JOBS = ("lookup", "long")
LIMITS = (650, 760)
PARENT_SHA = "20f5cc325cb1b7cad7b93cf6b5cd1c26f33388c1bbd5c12ac374f7f44371e6c7"


def read(path):
    return json.loads(path.read_text())


def check(ok, reason="invalid evidence"):
    if not ok:
        raise ValueError(reason)


def verify_pins(plan):
    pins = json.loads(plan.read_text().split("~~~json\n")[1].split("\n~~~")[0])
    for k,v in pins.items():
        check(sha256_file(ROOT/k)==v, "pin mismatch: "+k)
    return pins


def split(manifest):
    items = manifest["items"]
    cells = schedule(items)
    check(cells==manifest["schedule"] and len(cells)==36,"schedule")
    task = {x["item_id"]:x["task"] for x in items}
    new = [c for c in cells if c["shard"]==1]
    long_tasks = ("tracking","frequency")
    lookup = [c for c in new if task[c["item_id"]] not in long_tasks]
    long = [c for c in new if task[c["item_id"]] in long_tasks]
    check(new==lookup+long and len(lookup)==12 and len(long)==4,"order")
    check([task[c["item_id"]] for c in new]==["dense"]*8+["numeric"]*2+["first"]*2+
          ["tracking"]*2+["frequency"]*2)
    return lookup, long


def forecast(long):
    # Frozen floors are conservative against the original timing-only observations.
    if long:
        return 1.25*(60 + 4*(3 + 4096*.031))
    return 1.25*(60 + 4*(11 + 1250*.031) + 4*(3 + 1250*.031) + 4*(3 + 192*.031))


def gate(index, prior, elapsed, remaining, phase, overall):
    check(index in (0,1) and all(math.isfinite(v) and v>=0 for v in
          (prior,elapsed,remaining,phase,overall)) and prior>=.2116, "billing inputs")
    times = [forecast(i) for i in range(index,2)]
    check(all(s<t for s,t in zip(times,LIMITS[index:])), "duration")
    exposure = sum(v*RATE+OVERHEAD for v in LIMITS[index:])
    projected = sum(v*RATE+OVERHEAD for v in times)
    bound = prior+elapsed+max(exposure,projected)
    check(bound<=.75 and bound+phase<=2.75 and bound+overall<=8.25 and
          remaining-bound>=4, "budget stop")
    return dict(timeout_exposure=exposure,forecast_usd=projected,combined_usd=bound,
                planned_seconds=times[0],timeout=LIMITS[index])


def prior_rows(manifest, ledger):
    check(sha256_file(PARENT)==PARENT_SHA)
    verify_pins(PARENT)
    original=read(OLD/"run.json")
    check(original["protocol"]==PARENT_SHA and original["schedule"]==manifest["schedule"])
    check(original["preflight"]==sha256_file(OLD/"preflight.json"))
    binding=sha256_json({k:original[k] for k in ("protocol","preflight","schedule")})
    check(binding==original["binding"])
    old_summary=read(OLD/"analysis_summary.json")
    check(old_summary["decision"]=="INVALID_OR_INCOMPLETE" and old_summary["graded"]==0 and
          old_summary["stop"]==read(OLD/"halt.json") and not (OLD/"shard_1.jsonl").exists())
    jobs=[j for j in ledger["entries"] if j["stage"]=="phase2c2"]
    check(len(jobs)==2)
    for i,name in enumerate(("pilot","shard_0")):
        path=OLD/(name+".jsonl")
        rec=read(OLD/(name+"_receipt.json"))
        check(sha256_file(path)==rec["sha256"]==old_summary["receipts"][i]["sha256"])
        check(rec["worker_sha256"]==sha256_file(OLD/(name+"_worker.json")))
        check(rec["binding"]==binding and rec["job_id"]==jobs[i]["job_id"] and jobs[i]["status"]=="completed")
        batch=list(map(json.loads,path.read_text().splitlines()))
        verify_rows(batch,[c for c in original["schedule"] if c["shard"]==i-1],binding,"cuda",128 if i==0 else 4096)
        if i==0:
            check([r["triggered"] for r in batch]==[False,True,False,False])
            check(batch[2]["generated_token_ids"]==batch[3]["generated_token_ids"])
    check(len(batch)==16)
    return batch


def match_worker(worker, binding):
    expected=read(OLD/"shard_0_worker.json")
    expected["binding"]=binding
    check(worker==expected,"worker identity")


def check_selection(row,item):
    window=row["arm"]=="window"
    lines=item["kept_lines"] if window else None
    check(row["prompt_sha256"]==item["prompt_sha256"] and row["seed"]==item["seed"]
          and row["keep_sha256"]==sha256_json(lines) and row["triggered"]==(lines is not None)
          and row["rendered_sha256"]==item["selected_sha256" if window else "rendered_sha256"]
          and row["input_tokens"]==item["selected_tokens" if window else "input_tokens"],"selection")
