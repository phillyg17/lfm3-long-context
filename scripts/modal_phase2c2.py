"""One original run only. Stream exclusive, score-blind exports. Never deploy."""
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
OUT = ROOT/"results/retrieval_v3/phase2c2"
LEDGER = OUT.parent/"ledger.json"
PLAN = ROOT/"protocols/retrieval_v3_phase2c2.md"
CLI = str(Path.home()/".venvs/lfm3-modal/bin/modal")
APP = "lfm3-retrieval-v3-phase2c2"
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


@app.function(**CONFIG, timeout=210)
def timing(batch, binding, sources):
    yield from worker(batch,binding,sources,True)


@app.function(**CONFIG, timeout=820)
def screen(batch,binding,sources):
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
    from lfm3_lc.phase2c2 import forecast,gate,verify_rows,schedule,TIMEOUTS,RATE,OVERHEAD
    from lfm3_lc.provenance import sha256_file,sha256_json
    from lfm3_lc.v3_budget import (load_v3_ledger,compute_v3_spend_summary,reconcile_v3_billing,
        check_v3_modal_job_gate,record_v3_job_start,finalize_v3_job)
    pre = OUT/"preflight.json"
    if sha256_file(pre)!=preflight_sha or sha256_file(PLAN)!=protocol_sha:
        raise ValueError("approval evidence changed")
    a=json.loads(pre.read_text())
    if not 0 <= time.time()-a["timestamp"] <= 1200 or a["rate"]!=RATE or not a["verified"]:
        raise ValueError("stale preflight")
    pins=json.loads(PLAN.read_text().split("~~~json\n")[1].split("\n~~~")[0])
    sources={k:v for k,v in pins.items() if k.startswith("src/lfm3_lc/") and
             Path(k).stem in ("__init__","runner","provenance","phase2c2")}
    if len(sources)!=4 or sha256_file(LEDGER)!=a["ledger_sha256"]:
        raise ValueError("source list or ledger changed")
    manifest=json.loads((DATA/"manifest.json").read_text())
    req=json.loads((DATA/"requests.json").read_text())
    items={x["item_id"]:x for x in manifest["items"]}
    tasks={k:x["task"] for k,x in items.items()}
    cells=schedule(manifest["items"])
    if cells!=manifest["schedule"] or len(cells)!=36:
        raise ValueError("schedule")
    before=compute_v3_spend_summary(load_v3_ledger(LEDGER))
    if before["counts"]["in_progress"] or any(e["stage"]=="phase2c2" for e in load_v3_ledger(LEDGER)["entries"]):
        raise ValueError("open or prior attempt")
    promo,pending=a["remaining"],a["pending"]
    binding=sha256_json(dict(protocol=protocol_sha,preflight=preflight_sha,schedule=cells))
    save("run.json",dict(protocol=protocol_sha,preflight=preflight_sha,binding=binding,schedule=cells))
    rows=[]
    wall_cost=0
    pilot_sha=None
    for idx,name in enumerate(("pilot","shard_0","shard_1")):
        if any(sha256_file(ROOT/path)!=digest for path,digest in pins.items()) or sha256_file(PLAN)!=protocol_sha:
            raise ValueError("pinned file changed")
        for check in range(7 if idx else 1):
            if not cli("container","list"):
                break
            if not idx or check==6:
                raise RuntimeError("active container at boundary")
            time.sleep(5)
        rates=cli("billing","rates")
        if tuple(float(rates[k]) for k in ("gpu_hour_cost_a10g","cpu_hour_cost","mem_gib_hour_cost"))!=(.99,.0473,.008):
            raise RuntimeError("rate changed")
        snap=snapshot()
        delta=snap["monthly"]-a["monthly"]
        if delta < -1e-6 or (idx==0 and delta>1e-6):
            raise RuntimeError("billing baseline changed")
        balance=max(0,promo-max(delta,wall_cost))
        def sync(s,when,remaining):
            reconcile_v3_billing(LEDGER,stage="phase2c2_"+name+"_"+when,monthly_total_billed_usd=s["monthly"],
               verified_remaining_promo_usd=remaining,pending_charges_usd=pending,apps=s["apps"])
        sync(snap,"pre",balance)
        f=forecast(rows,tasks)
        expected=[c for c in cells if c["shard"]==idx-1]
        timeout=TIMEOUTS[idx]
        if len(expected)!=(4 if idx==0 else 16):
            raise ValueError("partial schedule")
        g=gate(idx,f["shard_seconds"],max(delta,wall_cost),pending,promo,
               before["by_phase_usd"].get("phase2",0),before["total_usd"])
        vg=check_v3_modal_job_gate(LEDGER,phase="phase2",timeout_seconds=timeout,
                 projected_remaining_phase_raw_usd=g["projected"]/1.25,rate_usd_per_sec=RATE,
                 verified_remaining_promo_usd=balance,pending_charges_usd=pending)
        if not vg["allowed"]:
            raise RuntimeError(vg["refusal_reasons"])
        if idx and (not pilot_sha or sha256_file(OUT/"pilot.jsonl")!=pilot_sha):
            raise ValueError("pilot mismatch")
        save(name+"_gate.json",dict(billing=snap,forecast=f,gate=g,v3=vg,pilot_sha=pilot_sha))
        jid,_=record_v3_job_start(LEDGER,phase="phase2",stage="phase2c2",shard_id=name,timeout_seconds=timeout,
                 full_timeout_cost_usd=timeout*RATE+OVERHEAD,n_requests=len(expected))
        batch=[(c,req[c["item_id"]]) for c in expected]
        start=time.monotonic()
        path=OUT/(name+".jsonl")
        try:
            stream=(timing if not idx else screen).remote_gen(batch,binding,sources)
            job=[]
            with path.open("x") as fp:
                for n,r in enumerate(stream):
                    if n==0:
                        save(name+"_worker.json",r)
                        continue
                    fp.write(json.dumps(r)+"\n")
                    fp.flush()
                    job.append(r)
                    m=items[r["item_id"]]
                    active=r["arm"]=="window"
                    if (r["rendered_sha256"]!=m["selected_sha256" if active else "rendered_sha256"]
                        or r["prompt_sha256"]!=m["prompt_sha256"]
                        or r["input_tokens"]!=m["selected_tokens" if active else "input_tokens"]
                        or r["keep_sha256"]!=sha256_json(m["kept_lines"] if active else None)):
                        raise ValueError("selection drift")
                    print(name,n,len(expected),"out",r["output_tokens"],"sec",round(r["elapsed_s"],1),flush=True)
            verify_rows(job,expected,binding,"cuda",cap=4096 if idx else 128)
            if not idx:
                if [r["triggered"] for r in job]!=[False,True,False,False] or job[2]["generated_token_ids"]!=job[3]["generated_token_ids"]:
                    raise ValueError("pilot trigger or bypass parity failed")
                pilot_sha=sha256_file(path)
            rows.extend(job)
        except BaseException as exc:
            finalize_v3_job(LEDGER,job_id=jid,status="failed",wall_seconds=time.monotonic()-start,
                            est_wall_usd=timeout*RATE+OVERHEAD,error=type(exc).__name__)
            save("halt.json",dict(stage=name,reason=type(exc).__name__))
            raise
        wall=time.monotonic()-start
        wall_cost+=wall*RATE
        finalize_v3_job(LEDGER,job_id=jid,status="completed",wall_seconds=wall,est_wall_usd=wall*RATE,dest_dir=str(OUT))
        if idx<2:
            time.sleep(15)
        after=snapshot()
        sync(after,"post",max(0,promo-max(wall_cost,after["monthly"]-a["monthly"])))
        save(name+"_receipt.json",dict(job_id=jid,wall=wall,estimated_usd=wall*RATE,billing=after,
             sha256=sha256_file(path),worker_sha256=sha256_file(OUT/(name+"_worker.json")),binding=binding))
        print(name,"exported",round(wall,2),flush=True)
        if max(wall_cost,after["monthly"]-a["monthly"])+pending>.75:
            raise RuntimeError("budget stop")
    save("complete.json",{k:sha256_file(OUT/k) for k in
         [f"{n}_{s}.json" for n in ("pilot","shard_0","shard_1") for s in ("gate","receipt","worker")]+["run.json"]})
