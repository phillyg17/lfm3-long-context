import ast
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lfm3_lc.phase2c2_followup import (DATA,OLD,LEDGER,read,prior_rows,split,forecast,
    gate,match_worker,check_selection,verify_rows)


class Followup(unittest.TestCase):
    def setUp(self):
        self.doc=read(DATA/"manifest.json")

    def test_worker_no_change(self):
        def source(suffix):
            src=(ROOT/("scripts/modal_phase2c2"+suffix+".py")).read_text()
            return ast.dump(next(n for n in ast.parse(src).body if getattr(n,"name","")=="worker"))
        self.assertEqual(source(""),source("_followup"))

    def test_disjoint_jobs(self):
        first=prior_rows(self.doc,read(LEDGER))
        lookup,long=split(self.doc)
        self.assertEqual([len(x) for x in (first,lookup,long)],[16,12,4])
        ids=[c["cell_id"] for c in first+lookup+long]
        self.assertEqual(ids,[c["cell_id"] for shard in (0,1) for c in self.doc["schedule"] if c["shard"]==shard])
        self.assertEqual(len(set(ids)),32)
        self.doc["schedule"][-1]["seed"]+=1
        with self.assertRaises(ValueError):
            split(self.doc)

    def test_tampering(self):
        w=read(OLD/"shard_0_worker.json")
        match_worker(w,w["binding"])
        with self.assertRaises(ValueError):
            match_worker(dict(w,cuda="unknown"),w["binding"])
        rows=prior_rows(self.doc,read(LEDGER))
        x=next(i for i in self.doc["items"] if i["item_id"]==rows[0]["item_id"])
        check_selection(rows[0],x)
        with self.assertRaises(ValueError):
            check_selection(dict(rows[0],prompt_sha256="0"),x)
        with self.assertRaises(ValueError):
            verify_rows(rows,split(self.doc)[0],w["binding"],"cuda")

    def test_accounting(self):
        self.assertAlmostEqual(forecast(False),577.26)
        self.assertAlmostEqual(forecast(True),724.88)
        self.assertAlmostEqual(gate(0,.2116,0,16,1.49,2.02)["combined_usd"],.726535094)
        for args in ((0,.21,0,16,1,2),(1,.2116,.3,16,1,2),(0,.2116,0,4.3,1,2),
                     (0,.2116,0,16,2.5,4),(0,.2116,0,16,1,8),(0,.2116,float("nan"),16,1,2)):
            with self.assertRaises(ValueError):
                gate(*args)
