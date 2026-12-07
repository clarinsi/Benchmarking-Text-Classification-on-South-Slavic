"""Exercise offline repair against real temporary checkpoints and runner files."""
import ast
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).parent
REPAIR = ROOT / "repair_openrouter.py"


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "run_openrouter.py"
        source = (ROOT / "run_openrouter.py").read_text()
        node = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "parse_label")
        lines = source.splitlines(keepends=True)
        lines[node.lineno-1:node.end_lineno] = [
            'def parse_label(content):\n    return LABELS[json.loads(content)["sentiment"]]\n']
        self.script.write_text("".join(lines))
        self.original_source = self.script.read_text()
        self.runner = runpy.run_path(str(self.script))
        self.data = self.root / "ParlaSent_data"
        self.data.mkdir()
        self.datafile = self.data / "ParlaSent_BCS_test.jsonl"
        rows = [dict(sentence="First.", country="SRB", label="Negative"),
                dict(sentence="Second.", country="HR", label="Neutral"),
                dict(sentence="Third.", country="BiH", label="Positive")]
        self.datafile.write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.output = self.root / "output"
        self.output.mkdir()
        self.dbfile = self.output / "checkpoint.sqlite3"
        self.models = ["test/regular", "test/batched:batch"]
        self.dataset = "ParlaSent-BCS-test"
        config = dict(version=1, dataset_sha256=hashlib.sha256(self.datafile.read_bytes()).hexdigest(),
                      total_rows=3, limit=None, parameters={}, prompt=self.runner["PROMPT"],
                      label_descriptions=self.runner["DESCRIPTION"])
        with closing(sqlite3.connect(self.dbfile)) as db, db:
            db.execute("CREATE TABLE runs (model TEXT, dataset TEXT, config TEXT, PRIMARY KEY(model,dataset))")
            db.execute("CREATE TABLE predictions (model TEXT,dataset TEXT,idx INTEGER,record TEXT,PRIMARY KEY(model,dataset,idx))")
            db.execute("CREATE TABLE batch_jobs (model TEXT,dataset TEXT,job_id TEXT,indices TEXT,state TEXT,metadata TEXT,PRIMARY KEY(model,dataset))")
            for model in self.models:
                db.execute("INSERT INTO runs VALUES (?,?,?)", (model,self.dataset,json.dumps(config)))
                db.execute("INSERT INTO predictions VALUES (?,?,?,?)",
                           (model,self.dataset,0,json.dumps({"label":"Negative","raw_response":"original"})))
            db.execute("INSERT INTO batch_jobs VALUES (?,?,?,?,?,?)",
                       (self.models[1],self.dataset,"batch_test","[0,1,2]","finished","{}"))
        errors=[]
        for model in self.models:
            errors.extend([self.error(model,0,2), self.error(model,1,1),
                           self.error(model,1,0), self.error(model,2,2)])
        self.errorfile = self.output / "errors.jsonl"
        self.errorfile.write_text("".join(json.dumps(e)+"\n" for e in errors))
        self.original_errors = self.errorfile.read_bytes()

    def error(self,model,index,label,finish="stop",job="batch_test"):
        body={"id":"gen-test","model":model.removesuffix(":batch"),"provider":"Test",
              "choices":[{"finish_reason":finish,"message":{"content":
                  '```json\n'+json.dumps({"sentiment":label})+'\n```\nAn explanation.'}}],
              "usage":{"prompt_tokens":12,"completion_tokens":20}}
        e={"model":model,"dataset":self.dataset,"index":index,"attempt":1,"error":"JSONDecodeError"}
        if model.endswith(":batch"):
            e["batch_id"]=job
            body={"custom_id":f"row-{index}","response":{"status_code":200,"body":body},"error":None}
        e["raw_response"]=json.dumps(body)
        return e

    def run_repair(self,*extra):
        self.assertTrue(REPAIR.exists(), "Offline response repair command is missing")
        env=dict(os.environ)
        env.pop("OPENROUTER_API_KEY",None)
        return subprocess.run([sys.executable,"-B",str(REPAIR),"--script",str(self.script),
                               "--output-dir",str(self.output),*extra],env=env,
                              capture_output=True,text=True)

    def test_repairs_missing_rows_and_exports_scores_without_replacing_saved_answers(self):
        result=self.run_repair()
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        with closing(sqlite3.connect(self.dbfile)) as db:
            for model in self.models:
                records=[json.loads(r[0]) for r in db.execute(
                    "SELECT record FROM predictions WHERE model=? ORDER BY idx",(model,))]
                self.assertEqual([r["label"] for r in records],["Negative","Neutral","Positive"])
                self.assertEqual(records[0]["raw_response"],"original")
                self.assertIn("recovery",records[1])
                self.assertEqual(records[1]["usage"]["completion_tokens"],20)
        scores=json.loads((self.output/"results.json").read_text())
        self.assertEqual(len(scores),2)
        self.assertEqual([s["Micro F1"] for s in scores],[1,1])
        self.assertEqual(len(list((self.output/"submissions").glob("*.json"))),2)
        patched=runpy.run_path(str(self.script))
        self.assertEqual(patched["parse_label"]('Explanation. {"sentiment": 2}'),"Positive")
        self.assertEqual(patched["MODELS"],self.runner["MODELS"])
        self.assertEqual(patched["PROMPT"],self.runner["PROMPT"])
        self.assertEqual(self.errorfile.read_bytes(),self.original_errors)
        backups=list(self.output.glob("checkpoint.before-json-repair-*.sqlite3"))
        self.assertEqual(len(backups),1)
        with closing(sqlite3.connect(backups[0])) as backup:
            self.assertEqual(backup.execute("SELECT count(*) FROM predictions").fetchone()[0],2)
        second=self.run_repair()
        self.assertEqual(second.returncode,0,second.stderr)
        self.assertEqual(len(json.loads((self.output/"results.json").read_text())),2)
        self.assertEqual(len(list(self.output.glob("checkpoint.before-json-repair-*.sqlite3"))),1)

    def test_dry_run_and_dataset_mismatch_leave_checkpoint_and_script_untouched(self):
        before=self.dbfile.read_bytes()
        result=self.run_repair("--dry-run")
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertEqual(self.dbfile.read_bytes(),before)
        self.assertEqual(self.script.read_text(),self.original_source)
        self.assertFalse((self.output/"results.json").exists())
        self.datafile.write_text(self.datafile.read_text().replace("First.","Changed."))
        result=self.run_repair()
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(self.dbfile.read_bytes(),before)
        self.assertEqual(self.script.read_text(),self.original_source)

    def test_invalid_or_unrelated_responses_stay_unresolved_without_scores(self):
        entries=[self.error(self.models[0],1,True),self.error(self.models[0],2,2,finish="length"),
                 self.error(self.models[1],1,1,job="other_batch"),self.error(self.models[1],99,2)]
        self.errorfile.write_text("".join(json.dumps(e)+"\n" for e in entries))
        result=self.run_repair()
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        with closing(sqlite3.connect(self.dbfile)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM predictions").fetchone()[0],2)
        self.assertFalse((self.output/"results.json").exists())

    def test_running_runner_lock_prevents_any_repair(self):
        import fcntl
        with (self.output/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=self.run_repair()
        self.assertNotEqual(result.returncode,0)
        self.assertIn("using this output directory",result.stderr)
        self.assertEqual(self.script.read_text(),self.original_source)


if __name__ == "__main__":
    unittest.main()
