"""One separately approved supplemental run. Stream exclusive, score-blind exports. Never deploy."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/lfm3")
DATA = ROOT/"data/retrieval_v3/phase2c2"
OUT = ROOT/"results/retrieval_v3/phase2c2_followup"
LEDGER = OUT.parent/"ledger.json"
PLAN = ROOT/"protocols/retrieval_v3_phase2c2_followup.md"
CLI = str(Path.home()/".venvs/lfm3-modal/bin/modal")
APP = "lfm3-retrieval-v3-phase2c2-followup"
app = modal.App(APP)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.15.0", "transformers==5.27.1")
         .run_commands("hf download LiquidAI/LFM3-1.7B --revision f382538cba9c99c6706a608e91c567c7b530b751 --local-dir /opt/LFM3-1.7B")
         .env({"HF_HUB_OFFLINE": "1"}))
for name in ("__init__", "phase2c2", "runner", "provenance"):
    rel = "src/lfm3_lc/"+name+".py"
    image = image.add_local_file(ROOT/rel, str(REMOTE/rel))
# Modal rejects any retries argument on generators, including zero.
CONFIG = dict(image=image, gpu="A10", cpu=2, memory=16384, max_containers=1,
              min_containers=0, scaledown_window=10)


def worker(batch, binding, sources, pilot):
    sys.path.insert(0,str(REMOTE/"src"))
    import torch
    import transformers
    from lfm3_lc.runner import Lfm3LocalRunner
    from lfm3_lc.phase2c2 import FP, select
    from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_file, sha256_text, sha256_json
    model = "/opt/LFM3-1.7B"
    for path, digest in sources.items():
        if sha256_file(REMOTE/path) != digest:
            raise ValueError("remote code drift")
    if checkpoint_manifest_hashes(model)["checkpoint_fingerprint"] != FP:
        raise ValueError("wrong checkpoint")
    gpu = torch.cuda.get_device_name(0)
    if ("A10" not in gpu or torch.__version__.split("+")[0]!="2.15.0"
            or transformers.__version__!="5.27.1"):
        raise ValueError("wrong backend")
    runner = Lfm3LocalRunner(model,device="cuda",dtype=torch.bfloat16,attn_implementation="sdpa")
    yield dict(gpu=gpu, checkpoint=FP, torch=str(torch.__version__),transformers=transformers.__version__,
               cuda=torch.version.cuda,python=sys.version,binding=binding,sources=sources)
    for c, prompt in batch:
        start = time.perf_counter()
        text, keep = select(prompt,runner.tokenizer) if c["arm"]=="window" else (prompt,None)
        t_select = time.perf_counter()-start
        rendered,_ = runner.render_prompt(text,enable_thinking=False)
        if any(m._forward_hooks or m._forward_pre_hooks for m in runner.model.modules()):
            raise RuntimeError("unexpected hooks")
        g = runner.generate_one(rendered, max_new_tokens=128 if pilot else 4096, do_sample=True,
                                temperature=.6, top_p=.95, seed=c["seed"],prefill_chunk_size=4096)
        wall = time.perf_counter()-start
        yield dict(**c, **g, binding=binding, device="cuda",elapsed_s=wall,selector_s=t_select,
                   rendered_sha256=sha256_text(rendered), prompt_sha256=sha256_text(prompt),
                   keep_sha256=sha256_json(keep), triggered=keep is not None)


@app.function(**CONFIG, timeout=650)
def lookup_job(batch,binding,sources):
    yield from worker(batch,binding,sources,False)


@app.function(**CONFIG, timeout=760)
def long_job(batch,binding,sources):
    yield from worker(batch,binding,sources,False)


def cli(*args):
    return json.loads(subprocess.check_output([CLI,*args,"--json"],timeout=40))


def snapshot():
    items = cli("billing","report","--for","this month")
    if not items:
        raise ValueError("no billing data")
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                monthly=round(sum(float(x["cost"]) for x in items),8),
                apps={f"{x['description']}_{x['object_id']}_{x['interval_start'][:10]}":
                      float(x["cost"]) for x in items})


def save(name,x):
    with (OUT/name).open("x") as f:
        json.dump(x,f,indent=2)


@app.local_entrypoint()
def main(preflight_sha: str, protocol_sha: str):
    if (OUT/"run.json").exists() or (OUT/"halt.json").exists():
        raise RuntimeError("already attempted")
    try:
        launch(preflight_sha, protocol_sha)
    except BaseException as exc:
        if not (OUT/"halt.json").exists():
            save("halt.json",dict(reason=type(exc).__name__,message=str(exc)[:200]))
        raise


def launch(preflight_sha,protocol_sha):
    sys.path.insert(0,str(ROOT/"src"))
    from lfm3_lc.phase2c2_followup import (gate,split,read,check,verify_pins,prior_rows,
        match_worker,check_selection,OLD,STAGE,JOBS,LIMITS,RATE,OVERHEAD,verify_rows)
    from lfm3_lc.provenance import sha256_file,sha256_json
    from lfm3_lc.v3_budget import (compute_v3_spend_summary,reconcile_v3_billing,
        check_v3_modal_job_gate,record_v3_job_start,finalize_v3_job)
    pre=OUT/"preflight.json"
    check(sha256_file(pre)==preflight_sha and sha256_file(PLAN)==protocol_sha)
    a=read(pre)
    check(0<=time.time()-a["timestamp"]<=1800 and a["rate"]==RATE and a["verified"])
    check(sha256_file(LEDGER)==a["ledger_sha256"] and sha256_file(OUT/a["account_file"])==a["account_sha256"])
    pins=verify_pins(PLAN)
    manifest=read(DATA/"manifest.json")
    prompts=read(DATA/"requests.json")
    items={x["item_id"]:x for x in manifest["items"]}
    batches=split(manifest)
    ledger=read(LEDGER)
    prior_rows(manifest,ledger)
    before=compute_v3_spend_summary(ledger)
    check(not before["counts"]["in_progress"] and not any(j["stage"]==STAGE for j in ledger["entries"]))
    sources=read(OLD/"shard_0_worker.json")["sources"]
    check(all(pins[k]==v for k,v in sources.items()))
    run=dict(protocol=protocol_sha,preflight=preflight_sha,old_export=sha256_file(OLD/"shard_0.jsonl"),
             jobs=dict(zip(JOBS,batches)))
    binding=sha256_json(run)
    save("run.json",dict(**run,binding=binding))
    wall_cost=0
    for i,name in enumerate(JOBS):
        check(sha256_file(PLAN)==protocol_sha)
        verify_pins(PLAN)
        if i:
            rec=read(OUT/"lookup_receipt.json")
            check(rec["sha256"]==sha256_file(OUT/"lookup.jsonl") and rec["binding"]==binding)
        for repeat in range(7):
            if not cli("container","list"):
                break
            check(i and repeat<6,"other containers")
            time.sleep(5)
        rates=cli("billing","rates")
        check(tuple(float(rates[k]) for k in ("gpu_hour_cost_a10g","cpu_hour_cost","mem_gib_hour_cost"))==(.99,.0473,.008))
        snap=snapshot()
        delta=snap["monthly"]-a["monthly"]
        check(delta>=-1e-6 and (i or delta<=1e-6),"billing changed")
        elapsed=max(delta,wall_cost)
        def sync(s,stage):
            reconcile_v3_billing(LEDGER,stage=STAGE+"_"+name+"_"+stage,
                 monthly_total_billed_usd=s["monthly"],apps=s["apps"],
                 verified_remaining_promo_usd=a["remaining"]-max(wall_cost,s["monthly"]-a["monthly"]),
                 pending_charges_usd=a["pending"])
        sync(snap,"pre")
        g=gate(i,a["holdback"],elapsed,a["remaining"],before["by_phase_usd"]["phase2"],before["total_usd"])
        vg=check_v3_modal_job_gate(LEDGER,phase="phase2",timeout_seconds=LIMITS[i],
             projected_remaining_phase_raw_usd=g["forecast_usd"]/1.25,rate_usd_per_sec=RATE,
             verified_remaining_promo_usd=a["remaining"]-elapsed,pending_charges_usd=a["pending"])
        check(vg["allowed"],"ledger stop")
        save(name+"_gate.json",dict(gate=g,v3=vg,billing=snap,elapsed=elapsed))
        expected=batches[i]
        batch=[(c,prompts[c["item_id"]]) for c in expected]
        reserve=LIMITS[i]*RATE+OVERHEAD
        jid,_=record_v3_job_start(LEDGER,phase="phase2",stage=STAGE,shard_id=name,timeout_seconds=LIMITS[i],
                                   full_timeout_cost_usd=reserve,n_requests=len(batch))
        start=time.monotonic()
        path=OUT/(name+".jsonl")
        try:
            stream=(lookup_job,long_job)[i].remote_gen(batch,binding,sources)
            job=[]
            with path.open("x") as fp:
                for n,r in enumerate(stream):
                    if not n:
                        save(name+"_worker.json",r)
                        match_worker(r,binding)
                        continue
                    fp.write(json.dumps(r)+"\n")
                    fp.flush()
                    job.append(r)
                    check_selection(r,items[r["item_id"]])
                    verify_rows([r],[expected[n-1]],binding,"cuda")
                    print(name,n,len(batch),"out",r["output_tokens"],"sec",round(r["elapsed_s"],1),flush=True)
            verify_rows(job,expected,binding,"cuda")
        except BaseException as exc:
            finalize_v3_job(LEDGER,job_id=jid,status="failed",wall_seconds=time.monotonic()-start,
                            est_wall_usd=reserve,error=type(exc).__name__)
            raise
        wall=time.monotonic()-start
        wall_cost+=wall*RATE
        finalize_v3_job(LEDGER,job_id=jid,status="completed",wall_seconds=wall,est_wall_usd=wall*RATE,dest_dir=str(OUT))
        if not i:
            time.sleep(15)
        after=snapshot()
        sync(after,"post")
        save(name+"_receipt.json",dict(job_id=jid,wall=wall,estimated_usd=wall*RATE,billing=after,
             sha256=sha256_file(path),worker_sha256=sha256_file(OUT/(name+"_worker.json")),binding=binding))
        check(max(wall_cost,after["monthly"]-a["monthly"])+a["holdback"]<=.75,"cost limit")
        print(name,"exported",round(wall,2),flush=True)
    save("complete.json",{k:sha256_file(OUT/k) for k in
         [f"{n}_{s}.json" for n in JOBS for s in ("gate","receipt","worker")]+["run.json"]})
