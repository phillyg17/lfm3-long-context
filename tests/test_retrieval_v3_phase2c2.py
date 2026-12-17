import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lfm3_lc.phase2c2 import choose_blocks,select,schedule,verify_rows,grade_control,gate,forecast,decide
from lfm3_lc.provenance import sha256_text
from lfm3_lc.retrieval_v3 import derive_group_seed


class Screen(unittest.TestCase):
    def test_trigger_and_ties(self):
        rows=[list(range(100)) for _ in range(100)]
        special=list(range(200,220))
        self.assertIsNone(choose_blocks(rows+[special]))
        rows[42]=special
        keep=choose_blocks(rows+[special])
        self.assertTrue(set([0,42,99,100]).issubset(keep))
        self.assertEqual(keep,sorted(set(keep)))
        rows[80]=special
        self.assertIsNone(choose_blocks(rows+[special]))
        self.assertIsNone(choose_blocks(rows[:20]+[special]))

    def test_no_annotation_path_real_inputs(self):
        from transformers import AutoTokenizer
        tk=AutoTokenizer.from_pretrained(str(ROOT/"models/LFM3-1.7B"),local_files_only=True,trust_remote_code=True)
        data=ROOT/"data/retrieval_v3/phase2c2"
        req=json.loads((data/"requests.json").read_text())
        m=json.loads((data/"manifest.json").read_text())
        self.assertEqual(schedule(m["items"]),m["schedule"])
        for meta in m["items"]:
            x=dict(meta,prompt=req[meta["item_id"]])
            only={"prompt":x["prompt"]}
            before=select(x["prompt"],tk)
            after=select(only["prompt"],tk)
            self.assertEqual(before,after)
            rendered=tk.apply_chat_template([{"role":"user","content":after[0]}],tokenize=False,
                       add_generation_prompt=True,enable_thinking=False)
            self.assertEqual(sha256_text(rendered),x["selected_sha256"])
            self.assertEqual(after[1],x["kept_lines"])
            self.assertEqual(x["seed"],derive_group_seed(x["group"],42))
            self.assertEqual(after[1] is None,x["task"] in ("frequency","tracking"))
            if x["task"]=="dense":
                self.assertEqual(after[0].count(x["references"][0]),1)
                self.assertEqual(after[0].count(x["target_key"]),2)
        for shard in (0,1):
            cells=[c for c in m["schedule"] if c["shard"]==shard]
            self.assertEqual(len(cells),16)
            for a,b in zip(cells[::2],cells[1::2]):
                self.assertEqual((a["item_id"],a["seed"]),(b["item_id"],b["seed"]))
                self.assertNotEqual(a["arm"],b["arm"])

    def test_controls(self):
        for text in ("467212","**467212**","Final answer: 467212.", "The answer is 467212"):
            self.assertEqual(grade_control(text,"467212",False),1)
        for text in ("", "467212 or 123456","4672120","answer: maybe 467212"):
            self.assertEqual(grade_control(text,"467212",False),0)
        self.assertEqual(grade_control("467212","467212",True),0)
        self.assertEqual(grade_control("Pear.","pear",False),1)

    def test_stops(self):
        s=forecast([],{})["shard_seconds"]
        self.assertLess(gate(0,s,0,.033,16,1.35,1.87)["total"],.75)
        for args in ((0,s,0,.10,16,1.35,1.87),(1,821,0,0,16,1.35,1.87),
                     (1,s,.2,0,16,1.35,1.87),(1,s,0,0,4.1,1.35,1.87),
                     (2,s,0,0,16,2.7,2.7),(2,s,0,0,16,1,8.1),(1,s,0,float("nan"),16,1,1)):
            with self.assertRaises(ValueError):
                gate(*args)

    def test_incomplete(self):
        c=dict(item_id="a",seed=1,order=0,shard=0)
        with self.assertRaises(ValueError):
            schedule([c,c])
        cells=schedule([c])
        rows=[dict(**v,binding="b",device="cuda",output_tokens=1,generated_token_ids=[42],
            hit_cap=False,stop_reason="eos",elapsed_s=2,prefill_seconds=1,total_seconds=1.2) for v in cells]
        verify_rows(rows,cells,"b","cuda")
        for bad in (rows[:1],rows[::-1],rows*2,[rows[0]]*2,
                    [dict(rows[0],seed=2),rows[1]],[dict(rows[0],binding="x"),rows[1]]):
            with self.assertRaises(ValueError):
                verify_rows(bad,cells,"b","cuda")

    def test_decisions(self):
        ok=[4,3,0,6,1,0,1.15,1.10]
        self.assertEqual(decide(*ok),"ADVANCE_TO_CONFIRMATION_REVIEW")
        for i,v in enumerate([3,2,1,5,2,1,1.151,1.101]):
            x=ok.copy()
            x[i]=v
            self.assertEqual(decide(*x),"CONTROLS_INCONCLUSIVE" if i==3 else "NO_QUALIFYING_REMEDY")
