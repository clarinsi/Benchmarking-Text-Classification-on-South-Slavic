"""Offline tests: no requests leave this process."""

import importlib.util
from contextlib import redirect_stderr
import fcntl
from http.client import IncompleteRead
import io
import json
import os
import sqlite3
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError


SCRIPT = Path(__file__).with_name("run_openrouter.py")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.exists(), "The command-line runner is missing")
        spec = importlib.util.spec_from_file_location("run_openrouter", SCRIPT)
        self.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.output = self.root / "output"
        self.rows = [
            {"sentence": "First speech.", "country": "SRB", "label": "Negative"},
            {"sentence": "Second speech.", "country": "HR", "label": "Neutral"},
            {"sentence": "Third speech.", "country": "BiH", "label": "Positive"},
        ]
        self.write_data()
        self.args = ["--models", "test/model", "--datasets", "BCS",
                     "--data-dir", str(self.data), "--output-dir", str(self.output),
                     "--workers", "1", "--attempts", "1"]
        self.env = patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"})
        self.env.start()
        self.addCleanup(self.env.stop)
        # Offline: the model-list preflight sees every test model as fully supported.
        self.catalog = patch.object(self.runner, "model_catalog", return_value=None)
        self.catalog.start()
        self.addCleanup(self.catalog.stop)

    def write_data(self):
        for code in ("BCS", "EN"):
            rows = self.rows if code == "BCS" else [dict(r, country="UK") for r in self.rows]
            (self.data / f"ParlaSent_{code}_test.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    @staticmethod
    def response(content, model="test/model"):
        return io.BytesIO(json.dumps({
            "id": "test-completion", "model": model, "provider": "Test",
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }).encode())

    def request(self, request, **kwargs):
        payload = json.loads(request.data)
        prompt = payload["messages"][0]["content"]
        if "First speech." in prompt:
            time.sleep(0.02)
            return self.response('{"sentiment": 0}')
        if "Second speech." in prompt:
            return self.response('{"sentiment": 1}')
        return self.response('{"sentiment": 2}')

    def run_cli(self, args=None, request=None):
        with patch.object(self.runner, "urlopen", side_effect=request or self.request):
            return self.runner.main(self.args if args is None else args)

    def test_raw_data_preserves_row_order_and_language(self):
        rows, _ = self.runner.load_dataset(self.data, "BCS")
        self.assertEqual([r["lang"] for r in rows], ["sr", "hr", "bs"])
        self.assertEqual([r["text"] for r in rows],
                         ["First speech.", "Second speech.", "Third speech."])
        self.assertEqual([r["label"] for r in rows], ["Negative", "Neutral", "Positive"])

    def test_unknown_country_is_rejected_before_inference(self):
        self.rows[0]["country"] = "UNKNOWN"
        self.write_data()
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.output.exists())

    def test_only_integer_sentiment_labels_are_accepted(self):
        self.assertEqual(self.runner.parse_label('```json\n{"sentiment": 2}\n```'), "Positive")
        for text in ['{"sentiment": true}', '{"sentiment": 1.0}', '{"sentiment": "1"}',
                     '{"sentiment": -1}', '{"sentiment": 3}', 'explanation 1', 'null']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.runner.parse_label(text)

    def test_sentiment_json_can_have_explanatory_text_before_or_after_it(self):
        for content, expected in [
            ('The speaker is critical.\n\n{"sentiment": 0}', "Negative"),
            ('A procedural statement.\n```json\n{"sentiment": 1}\n```', "Neutral"),
            ('```json\n{"sentiment": 2}\n```\n\nThe speaker expresses approval.', "Positive"),
        ]:
            with self.subTest(content=content):
                self.assertEqual(self.runner.parse_label(content), expected)

    def test_embedded_json_never_guesses_between_labels_or_repairs_invalid_values(self):
        invalid = [
            'Example: {"sentiment": 0}. Answer: {"sentiment": 2}',
            '{"sentiment": 0, "sentiment": 2}',
            'Answer: {"sentiment": 0, "sentiment": 2}',
            'Answer: {"sentiment": true}', 'Answer: {"sentiment": "1"}',
            'Answer: {"sentiment": 1.0}', 'Answer: {"sentiment": 3}',
            'Answer: {"sentiment": 1', 'Answer: {"outer": {"sentiment": 1}',
            'Answer: {"outer": {"sentiment": 1}}', 'I think it is label 1.', '',
        ]
        for content in invalid:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.runner.parse_label(content)

    def test_metrics_match_hand_calculated_confusion_counts(self):
        scores = self.runner.f1_scores(
            ["Negative", "Neutral", "Positive"], ["Negative", "Negative", "Positive"])
        self.assertAlmostEqual(scores["Macro F1"], 5 / 9)
        self.assertAlmostEqual(scores["Micro F1"], 2 / 3)
        # Match the existing evaluator when a language has only one gold class.
        scores = self.runner.f1_scores(["Positive", "Positive"], ["Positive", "Negative"])
        self.assertAlmostEqual(scores["Macro F1"], 2 / 3)
        self.assertAlmostEqual(scores["Micro F1"], 2 / 3)

    def test_dry_run_from_another_directory_needs_no_key_and_writes_nothing(self):
        env = dict(os.environ)
        env.pop("OPENROUTER_API_KEY", None)
        result = subprocess.run([sys.executable, str(SCRIPT), *self.args, "--dry-run"],
                                cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3", result.stdout)
        self.assertFalse(self.output.exists())

    def test_parallel_completion_preserves_order_and_writes_benchmark_scores(self):
        self.assertEqual(self.run_cli(self.args + ["--workers", "3"]), 0)
        submissions = list((self.output / "submissions").glob("submission-*.json"))
        self.assertEqual(len(submissions), 1)
        submission = json.loads(submissions[0].read_text())
        self.assertEqual(submission["system"], "test/model")
        self.assertEqual(submission["predictions"][0]["predictions"],
                         ["Negative", "Neutral", "Positive"])
        scores = json.loads((self.output / "results.json").read_text())
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["Macro F1"], 1)
        self.assertEqual(set(scores[0]["Language-Specific Scores"]), {"sr", "hr", "bs"})
        # Finished runs require no calls and must not duplicate score entries.
        def no_requests(*args, **kwargs):
            raise AssertionError("A completed row was requested again")
        self.assertEqual(self.run_cli(request=no_requests), 0)
        self.assertEqual(len(json.loads((self.output / "results.json").read_text())), 1)

    def test_failed_run_has_no_submission_and_resumes_only_missing_rows(self):
        def fail_second(request, **kwargs):
            if "Second speech." in json.loads(request.data)["messages"][0]["content"]:
                return self.response('{"sentiment": true}')
            return self.request(request, **kwargs)
        self.assertEqual(self.run_cli(request=fail_second), 1)
        self.assertFalse((self.output / "results.json").exists())
        self.assertEqual(list(self.output.glob("submissions/submission-*.json")), [])
        error = json.loads((self.output / "errors.jsonl").read_text().splitlines()[0])
        self.assertEqual(error["index"], 1)
        self.assertIn("sentiment", error["raw_response"])
        def resume(request, **kwargs):
            if "First speech." in json.loads(request.data)["messages"][0]["content"]:
                raise AssertionError("Already checkpointed row repeated")
            return self.request(request, **kwargs)
        self.assertEqual(self.run_cli(request=resume), 0)
        self.assertEqual(json.loads((self.output / "results.json").read_text())[0]["Micro F1"], 1)

    def test_changed_settings_or_data_cannot_mix_with_checkpoint(self):
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.run_cli(self.args + ["--temperature", "0.5"]), 1)
        self.rows.reverse()
        self.write_data()
        self.assertEqual(self.run_cli(), 1)

    def test_smoke_run_is_separate_and_does_not_publish_benchmark_scores(self):
        self.assertEqual(self.run_cli(self.args + ["--limit", "2"]), 0)
        self.assertFalse((self.output / "results.json").exists())
        self.assertEqual(list(self.output.rglob("submission-*.json")), [])
        smoke = self.output / "smoke-2"
        self.assertTrue((smoke / "checkpoint.sqlite3").exists())
        self.assertTrue((smoke / "smoke-results.json").exists())
        self.assertEqual(self.run_cli(), 0)

    def test_transient_errors_retry_but_authentication_errors_stop(self):
        attempts = []
        def throttled(request, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise HTTPError(request.full_url, 429, "Rate limited", {}, io.BytesIO(b"{}"))
            return self.request(request, **kwargs)
        with patch.object(self.runner.time, "sleep"):
            self.assertEqual(self.run_cli(self.args + ["--attempts", "2"], throttled), 0)
        self.assertEqual(len(attempts), 4)
        def unauthorized(request, **kwargs):
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))
        other = self.root / "unauthorized"
        self.assertEqual(self.run_cli(self.args + ["--output-dir", str(other), "--attempts", "3"], unauthorized), 1)
        self.assertEqual(len((other / "errors.jsonl").read_text().splitlines()), 1)

    def test_default_bcs_only_and_multiple_models_produce_distinct_results(self):
        (self.data / "ParlaSent_EN_test.jsonl").unlink()
        args = ["--models", "a/b_c", "a_b/c", "--data-dir", str(self.data),
                "--output-dir", str(self.output)]
        self.assertEqual(self.run_cli(args), 0)
        self.assertEqual(len(list((self.output / "submissions").glob("submission-*.json"))), 2)
        scores = json.loads((self.output / "results.json").read_text())
        self.assertEqual({(r["Model"], r["Test Dataset"]) for r in scores}, {
            ("a/b_c", "ParlaSent-BCS-test"), ("a_b/c", "ParlaSent-BCS-test")})

    def test_script_models_are_used_unless_command_line_overrides_them(self):
        with patch.object(self.runner, "MODELS", ["test/from-script"], create=True):
            self.assertEqual(self.run_cli(self.args[2:]), 0)
            self.assertEqual(self.run_cli(), 0)
        scores = json.loads((self.output / "results.json").read_text())
        self.assertEqual([r["Model"] for r in scores], ["test/from-script", "test/model"])

    def test_empty_script_models_explains_where_to_configure_them(self):
        stderr = io.StringIO()
        with patch.object(self.runner, "MODELS", [], create=True), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as error:
                self.runner.main(self.args[2:])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("MODELS list", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_output_lock_prevents_two_processes_using_same_checkpoint(self):
        self.output.mkdir()
        with (self.output / ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.run_cli(), 1)
            self.assertFalse((self.output / "checkpoint.sqlite3").exists())

    def test_request_uses_selected_model_and_never_sends_gold_labels(self):
        def inspect_request(request, **kwargs):
            payload = json.loads(request.data)
            self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(payload["model"], "test/model")
            self.assertEqual(payload["provider"], {"require_parameters": True})
            self.assertNotIn("temperature", payload)
            self.assertNotIn("response_format", payload)
            self.assertNotIn("label", payload)
            return self.request(request, **kwargs)
        self.assertEqual(self.run_cli(
            self.args + ["--temperature", "default", "--response-format", "text"], inspect_request), 0)

    def test_truncated_http_body_is_retried(self):
        attempts = []
        def disconnected(request, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise IncompleteRead(b'{"choices":')
            return self.request(request, **kwargs)
        with patch.object(self.runner.time, "sleep"):
            self.assertEqual(self.run_cli(self.args + ["--attempts", "2"], disconnected), 0)
        self.assertEqual(json.loads((self.output / "results.json").read_text())[0]["Macro F1"], 1)

    def batch_args(self, *extra):
        return self.args + ["--models", "test/model:batch", *extra]

    def batch_result(self, index, sentiment=None):
        body = json.loads(self.response(json.dumps({
            "sentiment": index if sentiment is None else sentiment})).read())
        return {"custom_id": f"row-{index}", "error": None,
                "response": {"status_code": 200, "body": body}}

    def batch_response(self, results=None, status="completed"):
        return io.BytesIO(json.dumps({"id": "batch_test", "model": "test/model",
            "endpoint": "/v1/chat/completions", "status": status,
            "request_counts": {"total": 3}, "results": results,
            "usage": {"cost": 0.001}}).encode())

    def batch_request(self, request, **kwargs):
        if request.get_method() == "POST":
            self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/batches")
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "test/model")
            self.assertEqual(payload["endpoint"], "/v1/chat/completions")
            self.assertLess(list(payload).index("model"), list(payload).index("requests"))
            for item in payload["requests"]:
                self.assertEqual(item["body"]["model"], "test/model")
                self.assertNotIn("provider", item["body"])
            return self.batch_response(status="validating")
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/batches/batch_test")
        return self.batch_response([self.batch_result(i) for i in [2, 0, 1]])

    def test_batch_variant_uses_batch_api_and_preserves_result_order(self):
        self.assertEqual(self.run_cli(self.batch_args(), self.batch_request), 0)
        submission = json.loads(next((self.output / "submissions").glob("*.json")).read_text())
        self.assertEqual(submission["system"], "test/model:batch")
        self.assertEqual(submission["predictions"][0]["predictions"],
                         ["Negative", "Neutral", "Positive"])
        self.assertEqual(json.loads((self.output / "results.json").read_text())[0]["Micro F1"], 1)

    def test_batch_resume_polls_saved_job_without_resubmitting(self):
        def interrupt_poll(request, **kwargs):
            if request.get_method() == "GET":
                raise KeyboardInterrupt
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.batch_args(), interrupt_poll), 130)
        def resume(request, **kwargs):
            self.assertEqual(request.get_method(), "GET", "Batch was submitted twice")
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.batch_args(), resume), 0)

    def test_unknown_batch_submission_outcome_is_not_automatically_retried(self):
        def lost_response(request, **kwargs):
            self.assertEqual(request.get_method(), "POST")
            raise URLError("Connection lost after submission")
        self.assertEqual(self.run_cli(self.batch_args(), lost_response), 1)
        def no_requests(*args, **kwargs):
            raise AssertionError("Ambiguous submission must not be sent again")
        self.assertEqual(self.run_cli(self.batch_args(), no_requests), 1)
        def attach(request, **kwargs):
            self.assertEqual(request.get_method(), "GET")
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.batch_args("--batch-id", "batch_test"), attach), 0)

    def test_batch_pagination_failure_does_not_resubmit_and_failed_rows_need_explicit_retry(self):
        def paginated(request, **kwargs):
            if request.get_method() == "POST":
                return self.batch_request(request, **kwargs)
            if "/results?" not in request.full_url:
                return self.batch_response()
            if "cursor=" not in request.full_url:
                page = {"data": [self.batch_result(2)], "has_more": True, "next_cursor": "page-2"}
            else:
                page = {"data": [self.batch_result(0), self.batch_result(1, True)], "has_more": False}
            return io.BytesIO(json.dumps(page).encode())
        self.assertEqual(self.run_cli(self.batch_args(), paginated), 1)
        self.assertFalse((self.output / "results.json").exists())
        def no_requests(*args, **kwargs):
            raise AssertionError("Failed batch rows must not be charged again automatically")
        self.assertEqual(self.run_cli(self.batch_args(), no_requests), 1)
        def retry_missing(request, **kwargs):
            if request.get_method() == "POST":
                payload = json.loads(request.data)
                self.assertEqual([r["custom_id"] for r in payload["requests"]], ["row-1"])
                return self.batch_response(status="validating")
            return self.batch_response([self.batch_result(1)])
        self.assertEqual(self.run_cli(self.batch_args("--retry-batch-failures"), retry_missing), 0)
        self.assertEqual(json.loads((self.output / "results.json").read_text())[0]["Micro F1"], 1)

    def test_batch_get_failure_keeps_job_for_next_run(self):
        def unavailable(request, **kwargs):
            if request.get_method() == "POST":
                return self.batch_request(request, **kwargs)
            raise HTTPError(request.full_url, 503, "Unavailable", {}, io.BytesIO(b"{}"))
        self.assertEqual(self.run_cli(self.batch_args(), unavailable), 1)
        def resume(request, **kwargs):
            self.assertEqual(request.get_method(), "GET")
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.batch_args(), resume), 0)

    def test_batch_rejection_allows_corrected_resubmission(self):
        def rejected(request, **kwargs):
            raise HTTPError(request.full_url, 402, "Insufficient credits", {}, io.BytesIO(b"{}"))
        self.assertEqual(self.run_cli(self.batch_args(), rejected), 1)
        self.assertEqual(self.run_cli(self.batch_args(), self.batch_request), 0)

    def test_batch_unknown_row_id_cannot_be_scored(self):
        def bad_id(request, **kwargs):
            if request.get_method() == "POST":
                return self.batch_request(request, **kwargs)
            return self.batch_response([self.batch_result(99)])
        self.assertEqual(self.run_cli(self.batch_args(), bad_id), 1)
        self.assertFalse((self.output / "results.json").exists())

    def test_unsupported_parameter_fails_before_any_call_or_checkpoint(self):
        self.catalog.stop()
        catalog = {"test/model": {"response_format", "max_tokens"}}
        def no_requests(*args, **kwargs):
            raise AssertionError("No inference request may be sent")
        stderr = io.StringIO()
        with patch.object(self.runner, "model_catalog", return_value=catalog), redirect_stderr(stderr):
            self.assertEqual(self.run_cli(request=no_requests), 1)
        self.assertIn("test/model: does not support temperature (use --temperature default)", stderr.getvalue())
        self.assertFalse(self.output.exists())
        with patch.object(self.runner, "model_catalog", return_value=catalog):
            self.assertEqual(self.run_cli(self.args + ["--temperature", "default"]), 0)
        self.catalog.start()

    def test_unknown_model_id_fails_before_any_call(self):
        self.catalog.stop()
        stderr = io.StringIO()
        with patch.object(self.runner, "model_catalog", return_value={"other/model": set()}), \
                redirect_stderr(stderr):
            self.assertEqual(self.run_cli(request=lambda *a, **k: self.fail("request sent")), 1)
        self.assertIn("test/model: not in OpenRouter's model list", stderr.getvalue())
        self.catalog.start()

    def test_unreachable_model_list_only_warns(self):
        self.catalog.stop()
        def offline(request, **kwargs):
            if request.full_url == self.runner.MODELS_ENDPOINT:
                raise URLError("offline")
            return self.request(request, **kwargs)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(self.run_cli(request=offline), 0)
        self.assertIn("skipping parameter check", stderr.getvalue())
        self.catalog.start()

    def test_http_error_message_includes_openrouter_explanation(self):
        body = json.dumps({"error": {"code": 404, "message":
            "No endpoints found that can handle the requested parameters."}}).encode()
        def rejected(request, **kwargs):
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(body))
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(self.run_cli(request=rejected), 1)
        self.assertIn("HTTP 404: No endpoints found that can handle the requested parameters.",
                      stderr.getvalue())

    def test_original_404_checkpoint_can_upgrade_when_no_predictions_exist(self):
        def rejected(request, **kwargs):
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"{}"))
        self.assertEqual(self.run_cli(self.batch_args(), rejected), 1)
        with sqlite3.connect(self.output / "checkpoint.sqlite3") as db:
            config = json.loads(db.execute("SELECT config FROM runs").fetchone()[0])
            config.pop("transport")
            config["parameters"]["provider"] = {"require_parameters": True}
            db.execute("UPDATE runs SET config=?", (json.dumps(config),))
        self.assertEqual(self.run_cli(self.batch_args(), self.batch_request), 0)
        with sqlite3.connect(self.output / "checkpoint.sqlite3") as db:
            config = json.loads(db.execute("SELECT config FROM runs").fetchone()[0])
            self.assertEqual(config["transport"], "batch")
            self.assertNotIn("provider", config["parameters"])

    def test_mixed_model_list_keeps_regular_requests_on_chat_api(self):
        def mixed(request, **kwargs):
            if request.full_url.endswith("/chat/completions"):
                self.assertEqual(json.loads(request.data)["model"], "test/model")
                return self.request(request, **kwargs)
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.args + ["--models", "test/model:batch", "test/model"], mixed), 0)
        self.assertEqual(len(json.loads((self.output / "results.json").read_text())), 2)

    def test_interrupted_batch_download_keeps_partial_results_and_job(self):
        def interrupted_page(request, **kwargs):
            if request.get_method() == "POST":
                return self.batch_request(request, **kwargs)
            if "/results?" not in request.full_url:
                return self.batch_response()
            if "cursor=" in request.full_url:
                raise HTTPError(request.full_url, 503, "Unavailable", {}, io.BytesIO(b"{}"))
            return io.BytesIO(json.dumps({"data": [self.batch_result(2)],
                "has_more": True, "next_cursor": "page-2"}).encode())
        self.assertEqual(self.run_cli(self.batch_args(), interrupted_page), 1)
        with sqlite3.connect(self.output / "checkpoint.sqlite3") as db:
            self.assertEqual(db.execute("SELECT idx FROM predictions").fetchall(), [(2,)])
        def resume(request, **kwargs):
            self.assertEqual(request.get_method(), "GET")
            return self.batch_request(request, **kwargs)
        self.assertEqual(self.run_cli(self.batch_args(), resume), 0)

    def test_completed_batch_reuses_local_predictions_without_api_calls(self):
        self.assertEqual(self.run_cli(self.batch_args(), self.batch_request), 0)
        def no_requests(*args, **kwargs):
            raise AssertionError("Completed batch must not be sent or fetched again")
        self.assertEqual(self.run_cli(self.batch_args(), no_requests), 0)


if __name__ == "__main__":
    unittest.main()
