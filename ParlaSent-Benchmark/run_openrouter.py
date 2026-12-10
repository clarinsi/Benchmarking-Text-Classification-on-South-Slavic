#!/usr/bin/env python3
"""Resumable OpenRouter evaluation of the two ParlaSent test sets (Python 3.9+)."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


# EDIT THIS LIST: paste the exact OpenRouter model IDs you want to benchmark.
# Then run: python3 run_openrouter.py
# Optional --models arguments override this list for a single run.
MODELS = [
    "google/gemini-4-neon:batch",
    "google/gemini-4-hydrogen:batch",
    "google/gemini-3.1-pro-preview:batch",
    "openai/gpt-6.1-terra:batch",
    "anthropic/claude-opus-5.5:batch",
    "openai/gpt-5.4-pro:batch",
    "anthropic/claude-opus-4.6:batch",
    "anthropic/claude-sonnet-5.5:batch",
    "google/gemini-2.5-pro",
    "openai/gpt-6-luna:batch",
    "anthropic/claude-sonnet-4.6:batch",
    "google/gemini-3.1-flash-lite:batch",
    "openai/gpt-5.4:batch",
    "anthropic/claude-haiku-4.5:batch",
    "meta-llama/llama-4-maverick",
    "mistralai/pixtral-large-2502",
]

ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
BATCH_ENDPOINT = "https://openrouter.ai/api/v1/batches"
MODELS_ENDPOINT = "https://openrouter.ai/api/v1/models"
LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
LANGUAGES = {"UK": "en", "HR": "hr", "SRB": "sr", "BiH": "bs"}
DESCRIPTION = {
    "Negative - text that is entirely or predominantly negative": 0,
    "Neutral - text that only contains non-sentiment-related statements": 1,
    "Positive - text that is entirely or predominantly positive": 2,
}
# Same task wording, label descriptions, and language codes as the notebook.
PROMPT = """### Task
Your task is to classify the provided parliamentary text into a sentiment label, meaning that you need to recognize whether the speaker's sentiment towards the topic is negative, neutral, positive or somewhere in between. You will be provided with an excerpt from a parliamentary speech in {lang} language, delimited by single quotation marks. Always provide a label, even if you are not sure.

### Output format
Return a valid JSON dictionary with the following key: 'sentiment' and a value should be an integer which represents one of the labels according to the following dictionary: {description}.

Text: '{text}'
"""


def load_dataset(data_dir, code):
    path = data_dir / f"ParlaSent_{code}_test.jsonl"
    content = path.read_bytes()
    rows = []
    allowed = {"UK"} if code == "EN" else {"HR", "SRB", "BiH"}
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or row.get("country") not in allowed
                or row.get("label") not in LABELS.values()
                or not isinstance(row.get("sentence"), str) or not row["sentence"].strip()):
            raise ValueError(f"Invalid sentence, country, or label in {path}, line {number}")
        rows.append({"text": row["sentence"], "label": row["label"],
                     "lang": LANGUAGES[row["country"]]})
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows, hashlib.sha256(content).hexdigest()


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


def f1_scores(gold, predicted):
    """Match eval.py: F1 over the labels present in this subset's gold data."""
    counts = []
    for label in sorted(set(gold)):
        tp = sum(a == label and b == label for a, b in zip(gold, predicted))
        fp = sum(a != label and b == label for a, b in zip(gold, predicted))
        fn = sum(a == label and b != label for a, b in zip(gold, predicted))
        counts.append((tp, fp, fn))
    def f1(tp, fp, fn):
        return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"Macro F1": sum(f1(*c) for c in counts) / len(counts),
            "Micro F1": f1(*(sum(c[i] for c in counts) for i in range(3)))}


def request_body(row, model, parameters):
    return {"model": model, "messages": [{"role": "user", "content": PROMPT.format(
        lang=row["lang"], text=row["text"], description=DESCRIPTION)}], **parameters}


def completion_record(result):
    if not isinstance(result, dict) or result.get("error"):
        raise ValueError(f"OpenRouter error: {result}")
    choice = result["choices"][0]
    if choice.get("finish_reason") in {"length", "content_filter", "error"}:
        raise ValueError(f"Unfinished response: {choice['finish_reason']}")
    content = choice["message"]["content"]
    return {"label": parse_label(content), "raw_response": content,
            "api_model": result.get("model"), "provider": result.get("provider"),
            "completion_id": result.get("id"), "usage": result.get("usage")}


def error_detail(raw):
    """OpenRouter's explanation from an error body, e.g. 'No endpoints found ...'."""
    try:
        error = json.loads(raw).get("error")
        message = error.get("message") if isinstance(error, dict) else error
        return message.strip() if isinstance(message, str) and message.strip() else None
    except (TypeError, ValueError, AttributeError):
        return (raw or "").strip()[:300] or None


def model_catalog(timeout):
    """Public model list: {model_id: set(supported_parameters)}, or None if unreachable."""
    try:
        with urlopen(Request(MODELS_ENDPOINT), timeout=timeout) as response:
            data = json.load(response)["data"]
        return {m["id"]: set(m.get("supported_parameters") or []) for m in data}
    except (HTTPException, URLError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Warning: could not check OpenRouter's model list ({exc}); skipping parameter check",
              file=sys.stderr, flush=True)
        return None


def check_supported_parameters(models, parameters, catalog):
    """Fail before any paid call or checkpoint write if OpenRouter would refuse a model."""
    sent = sorted(k for k in parameters if k != "provider")
    problems = []
    for model in models:
        if model not in catalog:
            problems.append(f"{model}: not in OpenRouter's model list (check the exact ID)")
            continue
        missing = [p for p in sent if p not in catalog[model]]
        if missing:
            hint = " (use --temperature default)" if "temperature" in missing else ""
            problems.append(f"{model}: does not support {', '.join(missing)}{hint}")
    if problems:
        raise ValueError("OpenRouter would reject these runs (require_parameters is on, so "
                         "it answers HTTP 404):\n  " + "\n  ".join(problems) +
                         "\nRun these models separately with adjusted flags. Nothing was sent or saved.")


def predict(index, row, model, parameters, key, args):
    payload = request_body(row, model, parameters)
    request = Request(ENDPOINT, data=json.dumps(payload).encode("utf-8"), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    errors = []
    started = time.monotonic()
    for attempt in range(1, args.attempts + 1):
        raw = None
        retry = True
        delay = min(2 ** (attempt - 1), 30)
        try:
            with urlopen(request, timeout=args.timeout) as response:
                raw = response.read().decode("utf-8")
            result = json.loads(raw)
            return {**completion_record(result), "attempts": attempt,
                    "elapsed_seconds": time.monotonic() - started}, errors
        except HTTPError as exc:
            with exc:
                raw = exc.read().decode("utf-8", errors="replace")
            message = f"HTTP {exc.code}: {error_detail(raw) or exc.reason}"
            retry = exc.code in {408, 429} or 500 <= exc.code < 600
            try:
                delay = min(max(float(exc.headers.get("Retry-After", delay)), 0), 60)
            except (TypeError, ValueError):
                pass
        except (HTTPException, URLError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            message = f"{type(exc).__name__}: {exc}"
        errors.append({"index": index, "attempt": attempt, "error": message.replace(key, "[redacted]"),
                       "raw_response": raw.replace(key, "[redacted]") if raw else raw,
                       "time": datetime.now(timezone.utc).isoformat()})
        if not retry or attempt == args.attempts:
            break
        time.sleep(delay)
    return None, errors


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def evaluate(model, dataset, rows, records):
    predicted = [records[i]["label"] for i in range(len(rows))]
    scores = f1_scores([row["label"] for row in rows], predicted)
    by_language = {}
    for lang in sorted({row["lang"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["lang"] == lang]
        by_language[lang] = f1_scores([rows[i]["label"] for i in indices],
                                     [predicted[i] for i in indices])
    return {"Model": model, "Test Dataset": dataset, **scores, "Epochs": None,
            "Learning Rate": None, "Language-Specific Scores": by_language}


def run_sync_predictions(db, output, model, dataset, rows, parameters, key, args, records):
    pending = iter(i for i in range(len(rows)) if i not in records)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    active = {}
    failed = False
    try:
        while True:
            # Keep at most --workers requests in flight; stop queueing on failure.
            while not failed and len(active) < args.workers:
                index = next(pending, None)
                if index is None:
                    break
                active[pool.submit(predict, index, rows[index], model, parameters, key, args)] = index
            if not active:
                break
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                index = active.pop(future)
                record, errors = future.result()
                if errors:
                    with (output / "errors.jsonl").open("a", encoding="utf-8") as handle:
                        for error in errors:
                            handle.write(json.dumps({"model": model, "dataset": dataset, **error}) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                if record is None:
                    failed = True
                    print(f"Row {index} failed: {errors[-1]['error']}", file=sys.stderr, flush=True)
                    continue
                with db:
                    db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?)",
                               (model, dataset, index, json.dumps(record)))
                records[index] = record
                if len(records) % 25 == 0 or len(records) == len(rows):
                    print(f"{model} | {dataset}: {len(records)}/{len(rows)} saved", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if failed:
        raise ValueError("Run incomplete; see errors.jsonl. Rerun the same command to resume.")


class BatchAPIError(ValueError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def batch_json(url, key, args, payload=None):
    """Retry reads only: an uncertain POST must never duplicate paid work."""
    request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    attempts = 1 if payload is not None else args.attempts
    for attempt in range(attempts):
        status = None
        try:
            with urlopen(request, timeout=args.timeout) as response:
                value = json.load(response)
            if not isinstance(value, dict) or value.get("error") and "status" not in value:
                raise ValueError(f"Invalid batch response: {value}")
            return value
        except HTTPError as exc:
            status = exc.code
            with exc:
                body = exc.read().decode("utf-8", errors="replace")
            message = f"HTTP {status}: {body or exc.reason}"
            retry = status in {404, 408, 409, 429} or status >= 500
        except (HTTPException, URLError, OSError, ValueError) as exc:
            message, retry = str(exc), True
        if not retry or attempt + 1 == attempts:
            raise BatchAPIError(message.replace(key, "[redacted]"), status)
        time.sleep(args.batch_poll_interval)


def batch_result_pages(batch, url, key, args):
    if isinstance(batch.get("results"), list):
        yield batch["results"]
        return
    cursor, seen = None, set()
    while True:
        query = {"limit": 500}
        if cursor:
            query["cursor"] = cursor
        page = batch_json(url + "/results?" + urlencode(query), key, args)
        if not isinstance(page.get("data"), list):
            raise ValueError("Batch results page is missing its data array")
        yield page["data"]
        if not page.get("has_more"):
            return
        cursor = page.get("next_cursor")
        if not isinstance(cursor, str) or not cursor or cursor in seen:
            raise ValueError("Invalid or repeated batch results cursor")
        seen.add(cursor)


def run_batch_predictions(db, output, model, dataset, rows, parameters, key, args, records):
    if len(records) == len(rows):
        return
    base_model = model[:-len(":batch")]
    old = db.execute("SELECT job_id, indices, state FROM batch_jobs WHERE model=? AND dataset=?",
                     (model, dataset)).fetchone()
    if old and old[2] == "finished" and not args.retry_batch_failures:
        raise ValueError("Batch has unresolved rows. Use --retry-batch-failures to submit only those rows again.")
    indices = [i for i in range(len(rows)) if i not in records]
    job_id = None
    if old and old[2] != "finished":
        job_id, indices = old[0], json.loads(old[1])
        if not job_id and not args.batch_id:
            raise ValueError("Batch submission outcome is unknown. Check OpenRouter's Batches page; "
                             "resume with --batch-id ID. No duplicate batch was submitted.")
    if args.batch_id:
        if job_id and job_id != args.batch_id:
            raise ValueError("--batch-id differs from the saved batch job")
        job_id = args.batch_id
    if not job_id:
        # Persist intent before POST, including across SIGTERM or a lost response.
        with db:
            db.execute("INSERT OR REPLACE INTO batch_jobs VALUES (?, ?, NULL, ?, 'submitting', NULL)",
                       (model, dataset, json.dumps(indices)))
        # Batch routing is selected at submission; provider preferences cannot be
        # specified inside each request body. This runner uses default batch routing.
        body_params = {k: v for k, v in parameters.items() if k != "provider"}
        payload = {"endpoint": "/v1/chat/completions", "model": base_model,
                   "requests": [{"custom_id": f"row-{i}",
                                 "body": request_body(rows[i], base_model, body_params)} for i in indices]}
        try:
            submitted = batch_json(BATCH_ENDPOINT, key, args, payload)
        except BatchAPIError as exc:
            # These responses reject the job before accepting paid work.
            if exc.status in {400, 401, 402, 403, 404, 413, 422, 429}:
                with db:
                    db.execute("DELETE FROM batch_jobs WHERE model=? AND dataset=?", (model, dataset))
            raise
        job_id = submitted.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("Batch submission returned no ID; check OpenRouter before resubmitting")
    with db:
        db.execute("INSERT OR REPLACE INTO batch_jobs VALUES (?, ?, ?, ?, 'submitted', NULL)",
                   (model, dataset, job_id, json.dumps(indices)))
    print(f"{model} | {dataset}: batch {job_id} ({len(indices)} requests)", flush=True)
    url = BATCH_ENDPOINT + "/" + quote(job_id, safe="")
    last_status = None
    while True:
        batch = batch_json(url, key, args)
        if batch.get("model", base_model) != base_model or batch.get("endpoint", "/v1/chat/completions") != "/v1/chat/completions":
            raise ValueError("Saved batch model/endpoint does not match this run")
        status = batch.get("status")
        if status != last_status:
            print(f"Batch {job_id}: {status}", flush=True)
            last_status = status
        if status in {"completed", "failed", "expired", "cancelled"}:
            break
        if status not in {"validating", "in_progress", "finalizing"}:
            raise ValueError(f"Unknown batch status: {status}")
        time.sleep(args.batch_poll_interval)
    expected, seen = set(indices), set()
    for page in batch_result_pages(batch, url, key, args):
        for item in page:
            custom_id = item.get("custom_id", "") if isinstance(item, dict) else ""
            if not isinstance(custom_id, str) or not re.fullmatch(r"row-\d+", custom_id):
                raise ValueError(f"Invalid batch custom_id: {custom_id}")
            index = int(custom_id[4:])
            if index not in expected or index in seen:
                raise ValueError(f"Unknown or duplicate batch custom_id: {custom_id}")
            seen.add(index)
            if index in records:
                continue  # Durable results from an interrupted download.
            try:
                response = item.get("response")
                if item.get("error") or not isinstance(response, dict) or response.get("status_code") != 200:
                    raise ValueError(f"Batch row error: {item}")
                record = {**completion_record(response["body"]), "batch_id": job_id}
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                with (output / "errors.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"model": model, "dataset": dataset, "index": index,
                        "batch_id": job_id, "error": str(exc).replace(key, "[redacted]"),
                        "raw_response": json.dumps(item).replace(key, "[redacted]")}) + "\n")
                continue
            with db:
                db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?)",
                           (model, dataset, index, json.dumps(record)))
            records[index] = record
    with db:
        db.execute("UPDATE batch_jobs SET state='finished', metadata=? WHERE model=? AND dataset=?",
                   (json.dumps({k: v for k, v in batch.items() if k != "results"}), model, dataset))
    if len(records) != len(rows):
        raise ValueError(f"Batch {job_id} ended as {status}: {len(records)}/{len(rows)} valid predictions. "
                         f"{batch.get('error') or ''} Check errors.jsonl; use --retry-batch-failures to retry missing rows.")


def run_dataset(db, output, model, dataset, rows, parameters, key, args):
    records = {i: json.loads(record) for i, record in db.execute(
        "SELECT idx, record FROM predictions WHERE model=? AND dataset=?", (model, dataset))}
    print(f"{model} | {dataset}: {len(records)}/{len(rows)} already saved", flush=True)
    collect = run_batch_predictions if model.endswith(":batch") else run_sync_predictions
    collect(db, output, model, dataset, rows, parameters, key, args, records)
    scores = evaluate(model, dataset, rows, records)
    if not args.limit:
        submissions = output / "submissions"
        submissions.mkdir(exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)[:80]
        slug += "-" + hashlib.sha256(model.encode()).hexdigest()[:8]
        write_json(submissions / f"submission-{slug}-{dataset}.json", {
            "system": model, "predictions": [{"train": "NA (zero-shot)", "test": dataset,
                "predictions": [records[i]["label"] for i in range(len(rows))]}],
            "run_config": json.loads(db.execute(
                "SELECT config FROM runs WHERE model=? AND dataset=?", (model, dataset)).fetchone()[0]),
        })
    scores["Instances"] = len(rows)
    result_path = output / ("smoke-results.json" if args.limit else "results.json")
    existing = json.loads(result_path.read_text()) if result_path.exists() else []
    existing = [r for r in existing if (r["Model"], r["Test Dataset"]) != (model, dataset)]
    write_json(result_path, existing + [scores])
    print(f"{model} | {dataset}: macro-F1={scores['Macro F1']:.4f}, "
          f"micro-F1={scores['Micro F1']:.4f}" + (" (SMOKE TEST ONLY)" if args.limit else ""), flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="Exact OpenRouter model IDs (overrides MODELS in this script)")
    parser.add_argument("--datasets", nargs="+", choices=["BCS", "EN"], default=["BCS"],
                        help="Test sets to run (default: BCS only)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "ParlaSent_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "openrouter")
    parser.add_argument("--workers", type=int, default=16,
                        help="Concurrent regular requests (default: 16; does not affect batch processing)")
    parser.add_argument("--attempts", type=int, default=3, help="Maximum attempts per row (default: 3)")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds")
    parser.add_argument("--temperature", default="0", help="Temperature, or 'default' to omit it")
    parser.add_argument("--response-format", choices=["json", "text"], default="json")
    parser.add_argument("--max-tokens", type=int, help="Optional output token cap, including reasoning")
    parser.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    parser.add_argument("--batch-poll-interval", type=float, default=30, help="Seconds between batch status checks")
    parser.add_argument("--retry-batch-failures", action="store_true", help="Submit only unresolved rows from a finished batch")
    parser.add_argument("--batch-id", help="Recover an uncertain submission using its OpenRouter job ID (one model/dataset)")
    parser.add_argument("--limit", type=int, help="Smoke test: first N rows per dataset, isolated outputs")
    parser.add_argument("--dry-run", action="store_true", help="Validate input and print counts; no API calls or writes")
    parser.add_argument("--skip-parameter-check", action="store_true",
                        help="Do not check OpenRouter's model list for supported parameters before running")
    args = parser.parse_args(argv)
    if not args.models:
        parser.error("Add your OpenRouter model IDs to the MODELS list near the top of this script, or pass --models")
    for name in ("workers", "attempts", "timeout", "max_tokens", "limit", "batch_poll_interval"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.temperature != "default":
        try:
            args.temperature = float(args.temperature)
        except ValueError:
            parser.error("--temperature must be a number or 'default'")
        if not 0 <= args.temperature <= 2:
            parser.error("--temperature must be between 0 and 2")
    args.models = list(dict.fromkeys(args.models))
    args.datasets = list(dict.fromkeys(args.datasets))
    if args.batch_id and (len(args.models) != 1 or not args.models[0].endswith(":batch") or len(args.datasets) != 1):
        parser.error("--batch-id requires exactly one :batch model and one dataset")
    if any(not model.strip() or "/" not in model for model in args.models):
        parser.error("Use exact OpenRouter model IDs, such as provider/model-name")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        parameters = {"provider": {"require_parameters": True}}
        if args.temperature != "default":
            parameters["temperature"] = args.temperature
        if args.response_format == "json":
            parameters["response_format"] = {"type": "json_object"}
        if args.max_tokens:
            parameters["max_tokens"] = args.max_tokens
        if args.reasoning_effort:
            parameters["reasoning"] = {"effort": args.reasoning_effort}
        datasets = {}
        for code in args.datasets:
            rows, digest = load_dataset(args.data_dir, code)
            datasets[f"ParlaSent-{code}-test"] = (rows[:args.limit], {
                "version": 1, "dataset_sha256": digest, "total_rows": len(rows),
                "limit": args.limit, "parameters": parameters,
                "prompt": PROMPT, "label_descriptions": DESCRIPTION,
            })
        total = sum(len(rows) for rows, _ in datasets.values()) * len(args.models)
        output = args.output_dir.resolve()
        if args.limit:
            output = output / f"smoke-{args.limit}"
        print(f"Models: {', '.join(args.models)}; datasets: {', '.join(datasets)}\n"
              f"Selected predictions: {total} (before resume); output: {output}", flush=True)
        if args.dry_run:
            return 0
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY before running inference")
        if not args.skip_parameter_check:
            catalog = model_catalog(args.timeout)
            if catalog is not None:
                check_supported_parameters(args.models, parameters, catalog)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another runner is using this output directory") from None
            with closing(sqlite3.connect(output / "checkpoint.sqlite3")) as db:
                db.execute("CREATE TABLE IF NOT EXISTS runs (model TEXT, dataset TEXT, config TEXT, PRIMARY KEY(model, dataset))")
                db.execute("CREATE TABLE IF NOT EXISTS predictions (model TEXT, dataset TEXT, idx INTEGER, record TEXT, PRIMARY KEY(model, dataset, idx))")
                db.execute("CREATE TABLE IF NOT EXISTS batch_jobs (model TEXT, dataset TEXT, job_id TEXT, indices TEXT, state TEXT, metadata TEXT, PRIMARY KEY(model, dataset))")
                # Validate every selected run before making any API calls.
                with db:
                    for model in args.models:
                        for dataset, (_, config) in datasets.items():
                            effective = config
                            if model.endswith(":batch"):
                                effective = {**config, "transport": "batch",
                                             "parameters": {k: v for k, v in parameters.items() if k != "provider"}}
                            old = db.execute("SELECT config FROM runs WHERE model=? AND dataset=?",
                                             (model, dataset)).fetchone()
                            if old and json.loads(old[0]) != effective:
                                # Upgrade only the original failed :batch attempt: it
                                # could not produce predictions or create a batch job.
                                empty_legacy = (model.endswith(":batch") and json.loads(old[0]) == config
                                    and not db.execute("SELECT 1 FROM predictions WHERE model=? AND dataset=? LIMIT 1", (model, dataset)).fetchone()
                                    and not db.execute("SELECT 1 FROM batch_jobs WHERE model=? AND dataset=?", (model, dataset)).fetchone())
                                if not empty_legacy:
                                    raise ValueError(f"Data/settings changed for {model} / {dataset}; use a new --output-dir")
                                db.execute("UPDATE runs SET config=? WHERE model=? AND dataset=?",
                                           (json.dumps(effective), model, dataset))
                            db.execute("INSERT OR IGNORE INTO runs VALUES (?, ?, ?)",
                                       (model, dataset, json.dumps(effective)))
                for model in args.models:
                    for dataset, (rows, _) in datasets.items():
                        run_dataset(db, output, model, dataset, rows, parameters, key, args)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Saved predictions will be reused when you rerun this command.", file=sys.stderr)
        return 130
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
