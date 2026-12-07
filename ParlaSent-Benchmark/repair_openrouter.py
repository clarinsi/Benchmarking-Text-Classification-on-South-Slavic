#!/usr/bin/env python3
"""Offline JSON-parser repair and recovery of logged ParlaSent answers (Python 3.9+).

Copy this file beside the server's existing run_openrouter.py. Only parse_label
is replaced; the server's model list, prompt and orchestration are preserved.
Missing predictions are recovered from that output directory's errors.jsonl.
No requests are submitted, and existing predictions are never overwritten.
"""
import argparse
import ast
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from types import SimpleNamespace

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}


def parse_label(content):
    """Accept one unambiguous JSON object, optionally surrounded by prose/fences."""
    if not isinstance(content, str):
        raise ValueError("Missing text response")
    content = content.strip()

    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj

    decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
    try:
        result = decoder.decode(content)
    except json.JSONDecodeError:
        objects, cursor = [], 0
        while True:
            start = content.find("{", cursor)
            if start == -1:
                break
            # Do not repair malformed JSON or skip it to find a later label.
            obj, cursor = decoder.raw_decode(content, start)
            objects.append(obj)
        if len(objects) != 1:
            raise ValueError("Expected exactly one sentiment JSON object")
        result = objects[0]
    value = result.get("sentiment") if isinstance(result, dict) else None
    if type(value) is not int or value not in LABELS:
        raise ValueError("Expected JSON sentiment integer 0, 1, or 2")
    return LABELS[value]


def prepare_runner(script):
    source = script.read_text(encoding="utf-8")
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, ast.FunctionDef) and n.name == "parse_label"]
    if len(nodes) != 1:
        raise ValueError("Expected exactly one top-level parse_label function in the runner")
    node = nodes[0]
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [inspect.getsource(parse_label)]
    updated = "".join(lines)
    namespace = {"__name__": "parlasent_offline_repair", "__file__": str(script)}
    exec(compile(updated, str(script), "exec"), namespace)
    return SimpleNamespace(**namespace), source, updated


def load_runs(db, runner, data_dir):
    """Verify row identity before any checkpoint or runner-file mutation."""
    runs, datasets = {}, {}
    for model, dataset, text in db.execute("SELECT model, dataset, config FROM runs"):
        config = json.loads(text)
        match = re.fullmatch(r"ParlaSent-(BCS|EN)-test", dataset)
        if not match or config.get("prompt") != runner.PROMPT or config.get("label_descriptions") != runner.DESCRIPTION:
            raise ValueError(f"Dataset/prompt configuration does not match the runner: {model} / {dataset}")
        if dataset not in datasets:
            datasets[dataset] = runner.load_dataset(data_dir, match[1])
        all_rows, digest = datasets[dataset]
        if digest != config.get("dataset_sha256") or len(all_rows) != config.get("total_rows"):
            raise ValueError(f"Dataset changed since this checkpoint: {dataset}")
        limit = config.get("limit")
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError(f"Invalid saved limit for {model} / {dataset}")
        rows = all_rows[:limit]
        records = {i: json.loads(record) for i, record in db.execute(
            "SELECT idx, record FROM predictions WHERE model=? AND dataset=?", (model, dataset))}
        if any(type(i) is not int or not 0 <= i < len(rows) for i in records):
            raise ValueError(f"Checkpoint row indices do not match {model} / {dataset}")
        runs[model, dataset] = {"config": config, "rows": rows, "records": records}
    return runs


def plan_recovery(db, runner, runs, error_file):
    """Keep the earliest recoverable logged answer per missing row, never use gold."""
    pending, skipped = {}, Counter()
    jobs = {(m, d): job for m, d, job in db.execute("SELECT model, dataset, job_id FROM batch_jobs")}
    if not error_file.exists():
        return pending, skipped
    with error_file.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                error = json.loads(line)
                pair = error["model"], error["dataset"]
                index = error["index"]
                if pair not in runs:
                    skipped["unknown run"] += 1
                    continue
                run = runs[pair]
                if type(index) is not int or not 0 <= index < len(run["rows"]):
                    raise ValueError("Invalid row index")
                identity = (*pair, index)
                if index in run["records"] or identity in pending:
                    continue
                body = json.loads(error["raw_response"])
                if pair[0].endswith(":batch"):
                    if not error.get("batch_id") or error["batch_id"] != jobs.get(pair):
                        raise ValueError("Batch ID does not match saved job")
                    if body.get("custom_id") != f"row-{index}" or body.get("error"):
                        raise ValueError("Invalid batch result identity/error")
                    response = body.get("response") or {}
                    if response.get("status_code") != 200:
                        raise ValueError("Unsuccessful batch response")
                    body = response["body"]
                choice = body["choices"][0]
                if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
                    raise ValueError("Incomplete/refused response")
                record = runner.completion_record(body)
                record["recovery"] = {"source": "errors.jsonl", "line": line_number,
                                      "parser": "single-json-object-v2", "original_error": error.get("error")}
                if pair[0].endswith(":batch"):
                    record["batch_id"] = error["batch_id"]
                else:
                    record["attempts"] = error.get("attempt")
                pending[identity] = record
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                skipped[str(exc)] += 1
    return pending, skipped


def export_complete(runner, output, runs):
    """Regenerate the runner's normal artifacts, without calling its API loop."""
    for (model, dataset), run in runs.items():
        rows, records, config = run["rows"], run["records"], run["config"]
        print(f"{model} | {dataset}: {len(records)}/{len(rows)} saved", flush=True)
        if len(records) != len(rows):
            continue
        scores = runner.evaluate(model, dataset, rows, records)
        scores["Instances"] = len(rows)
        if not config.get("limit"):
            submissions = output / "submissions"
            submissions.mkdir(exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)[:80]
            slug += "-" + hashlib.sha256(model.encode()).hexdigest()[:8]
            runner.write_json(submissions / f"submission-{slug}-{dataset}.json", {
                "system": model, "predictions": [{"train": "NA (zero-shot)", "test": dataset,
                    "predictions": [records[i]["label"] for i in range(len(rows))]}],
                "run_config": config,
            })
        result_path = output / ("smoke-results.json" if config.get("limit") else "results.json")
        existing = json.loads(result_path.read_text()) if result_path.exists() else []
        existing = [r for r in existing if (r["Model"], r["Test Dataset"]) != (model, dataset)]
        runner.write_json(result_path, existing + [scores])
        print(f"  Exported: macro-F1={scores['Macro F1']:.4f}, micro-F1={scores['Micro F1']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, default=Path(__file__).with_name("run_openrouter.py"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Report recoverable rows without changing files")
    args = parser.parse_args(argv)
    try:
        script, output = args.script.resolve(), args.output_dir.resolve()
        checkpoint = output / "checkpoint.sqlite3"
        if not checkpoint.is_file():
            raise ValueError(f"Existing checkpoint not found: {checkpoint}")
        runner, source, updated = prepare_runner(script)
        with (output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another runner is using this output directory; stop it before repairing") from None
            with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=rw", uri=True)) as db:
                runs = load_runs(db, runner, args.data_dir or script.parent / "ParlaSent_data")
                pending, skipped = plan_recovery(db, runner, runs, output / "errors.jsonl")
                print(f"Recoverable missing predictions: {len(pending)} (no API calls)")
                for (model, dataset), count in Counter((m, d) for m, d, i in pending).items():
                    print(f"  {model} | {dataset}: {count}")
                for reason, count in skipped.items():
                    print(f"  Left unresolved ({count}): {reason}")
                if args.dry_run:
                    print("Dry run: runner, predictions and result files unchanged.")
                    return 0
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                if pending:
                    backup = output / f"checkpoint.before-json-repair-{stamp}.sqlite3"
                    with closing(sqlite3.connect(backup)) as destination:
                        db.backup(destination)
                    print(f"Checkpoint backup: {backup}")
                if source != updated:
                    backup_script = script.with_name(f"{script.stem}.before-json-repair-{stamp}.py")
                    shutil.copy2(script, backup_script)
                    temporary = script.with_name(f".{script.name}.{stamp}.tmp")
                    temporary.write_text(updated, encoding="utf-8")
                    shutil.copymode(script, temporary)
                    temporary.replace(script)
                    print(f"Updated parser only; runner backup: {backup_script}")
                with db:
                    for (model, dataset, index), record in pending.items():
                        db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?)",
                                   (model, dataset, index, json.dumps(record)))
                        runs[model, dataset]["records"][index] = record
                export_complete(runner, output, runs)
                print("Offline repair finished. Resume the regular runner for any still-missing predictions.")
        return 0
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Repair failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
