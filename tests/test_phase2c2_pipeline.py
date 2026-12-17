"""Offline simulation using only local input, clean temporary state and a fake transport."""
import contextlib
import io
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"src"))
from lfm3_lc.phase2c2 import RATE,select
from lfm3_lc.provenance import sha256_file,sha256_json,sha256_text
import analyze_retrieval_v3_phase2c2 as analyzer


class MockTransport:
    @staticmethod
    def function(**kw):
        return lambda f:types.SimpleNamespace(remote_gen=f)

    @staticmethod
    def local_entrypoint():
        return lambda f:f

    def __getattr__(self,k):
        return lambda *args,**kw:self


class Simulation(unittest.TestCase):
    def test_blind_stream(self):
        from transformers import AutoTokenizer
        tk=AutoTokenizer.from_pretrained(str(ROOT/"models/LFM3-1.7B"),local_files_only=True,trust_remote_code=True)
        fake=MockTransport()
        fake.Image=fake
        with patch.dict(sys.modules,{"modal":fake}):
            import modal_phase2c2 as m

        def generate(batch,binding,sources,pilot):
            yield dict(binding=binding,checkpoint=analyzer.FP,gpu="A10",sources=sources)
            for c,p in batch:
                text,keep=select(p,tk) if c["arm"]=="window" else (p,None)
                rendered=tk.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                       add_generation_prompt=True,enable_thinking=False)
                tokens=tk.encode("none",add_special_tokens=False)
                yield dict(**c,device="cuda",binding=binding,elapsed_s=2,selector_s=.01,
                           rendered_sha256=sha256_text(rendered),keep_sha256=sha256_json(keep),
                           triggered=keep is not None,prompt_sha256=sha256_text(p),total_seconds=1.9,
                           prefill_seconds=1.8,decode_seconds=.1,input_tokens=len(tk.encode(rendered,add_special_tokens=False)),
                           generated_token_ids=tokens,output_tokens=len(tokens),raw_generation="none",
                           stop_reason="eos",hit_cap=False,memory_measurements=dict(cuda_peak_allocated_mb=1,
                           cuda_peak_reserved_mb=2))

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            tmp=Path(tmp)
            out=tmp/"test"
            out.mkdir()
            plan=tmp/"mock.md"
            files=["src/lfm3_lc/"+n+".py" for n in ("__init__","runner","provenance","phase2c2")]
            plan.write_text("~~~json\n"+json.dumps({k:sha256_file(ROOT/k) for k in files})+"\n~~~")
            ledger=tmp/"ledger.json"
            ledger.write_text(json.dumps(dict(entries=[],billing_reconciliations=[])))
            pre=out/"preflight.json"
            pre.write_text(json.dumps(dict(verified=True,timestamp=time.time(),rate=RATE,monthly=1,
                                 ledger_sha256=sha256_file(ledger),remaining=16,pending=.033)))
            for module in [analyzer,m]:
                stack.enter_context(patch.multiple(module,OUT=out,PLAN=plan))
            stack.enter_context(patch.multiple(m,LEDGER=ledger,worker=generate,
                                snapshot=lambda:dict(monthly=1,apps={}),
                                cli=lambda *args:[] if args[0]=="container" else dict(
                                gpu_hour_cost_a10g=.99,cpu_hour_cost=.0473,mem_gib_hour_cost=.008)))
            stack.enter_context(patch.object(m.time,"sleep",lambda n:None))
            stack.enter_context(patch.object(analyzer,"REPORT",tmp/"report"))
            with contextlib.redirect_stdout(io.StringIO()) as log:
                m.main(sha256_file(pre),sha256_file(plan))
            self.assertNotIn("correct",log.getvalue())
            self.assertNotIn("none",log.getvalue())
            with self.assertRaises(RuntimeError):
                m.main(sha256_file(pre),sha256_file(plan))
            with contextlib.redirect_stdout(io.StringIO()):
                analyzer.analyze()
            self.assertEqual(analyzer.read(out/"analysis_summary.json")["decision"],"CONTROLS_INCONCLUSIVE")
            with (out/"shard_1.jsonl").open("a") as fp:
                fp.write("\n")
            with self.assertRaises(ValueError):
                analyzer.validated()
