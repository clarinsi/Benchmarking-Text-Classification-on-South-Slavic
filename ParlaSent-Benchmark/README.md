# Sentiment Identification in Parliamentary Proceedings Benchmark

A benchmark for evaluating performance of various classification models on sentiment identification for parliamentary proceedings.

The benchmark is based on ParlaSent test datasets, available on [Hugging Face](https://huggingface.co/datasets/classla/ParlaSent).

The multilingual fine-tuned XLM-R-ParlaSent classifier is freely available at the HuggingFace repository: https://huggingface.co/classla/xlm-r-parlasent

The code for all evaluated models is available in the [systems](systems) directory.

## Run new models through OpenRouter on a server

Use [run_openrouter.py](run_openrouter.py) with Python 3.9+ on Linux or macOS.
It uses only the Python standard library: no notebook, pip installation, or GPU
is required. Copy the script and the BCS test file to the server, preserving
this layout (the raw data must be transferred too if it is absent from your clone):

```text
ParlaSent-Benchmark/
  run_openrouter.py
  ParlaSent_data/
    ParlaSent_BCS_test.jsonl
    ParlaSent_EN_test.jsonl  # Optional: only needed if you select EN
```

Edit the `MODELS` list near the top of `run_openrouter.py`, adding exact
[OpenRouter model IDs](https://openrouter.ai/models) as quoted strings. The script
contains the selected 16-model list; edit it to choose a different set. For example:

```python
MODELS = [
    "provider/first-model-id",
    "provider/second-model-id",
]
```

From the server's `ParlaSent-Benchmark` directory, set your key. To enter it
without putting it in Bash history:

```bash
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY
export OPENROUTER_API_KEY
printf '\n'

# Validate the BCS file without API calls, output writes, or an API key.
python3 run_openrouter.py --dry-run

# Paid smoke test: five BCS examples, in an isolated output folder.
python3 run_openrouter.py --limit 5

# Full BCS benchmark: 2,600 examples per model.
python3 run_openrouter.py
```

Every model in `MODELS` is run on the BCS test set. To override the list for one
run, use `--models provider/model-one provider/model-two`.

### Batch models

Keep `:batch` on the batch entries in `MODELS`. The script automatically submits
these through the [Batch API](https://openrouter.ai/docs/batch-quickstart), using
the base model ID in the API request. Entries without `:batch` continue to use
regular chat completions. It never switches a batch entry to regular pricing.
Regular requests use 16 workers by default; change this with `--workers N`.
This setting does not affect OpenRouter's batch processing speed.

For the mixed model list, omit the temperature parameter because some models
do not accept it. Use a fresh output directory if an earlier run used temperature 0:

```bash
python3 run_openrouter.py --temperature default --output-dir runs/openrouter-bcs-batch
```

Batch processing is asynchronous and can take hours. The script polls every
30 seconds (`--batch-poll-interval`), saves the job ID in `checkpoint.sqlite3`,
and matches results back to the original rows. Rerunning the command reconnects
to the saved job. Ctrl+C stops local polling; the submitted job continues on
OpenRouter and can still incur charges. Models run sequentially.

After a finished batch with failed or invalid rows, inspect `errors.jsonl` and
rerun with `--retry-batch-failures` to submit only the unresolved rows. Without
that flag, the script does not automatically submit another paid batch.
Successful rows remain checkpointed and are never replaced with fallback labels.

If the submission response is lost, the runner stops rather than risking a duplicate
job. Check OpenRouter's Batches page and recover with the same settings/output
directory plus `--models provider/model:batch --batch-id batch_ID` (one dataset).
If there is no accepted job, use a new output directory after confirming that.
Batch job metadata and reported usage are retained in the checkpoint database.

Only BCS is selected by default. Use `--datasets BCS EN` to include English,
or `--datasets EN` for English only. `--data-dir /path/to/data` overrides the input directory;
`--output-dir /path/to/output` overrides the output directory. Default paths are
relative to the script, so launching it from a different working directory works.
For a long run that should survive an SSH disconnect:

```bash
nohup python3 -u run_openrouter.py > parlasent.log 2>&1 &
tail -f parlasent.log
```

### Outputs and resume

The default output directory is `runs/openrouter/`, which contains:

- `checkpoint.sqlite3`: each successful prediction, raw answer, reported model
  and provider, usage, and run configuration. Saved after each completed request.
- `submissions/submission-*.json`: benchmark-format predictions in original row
  order, written only after the entire selected dataset succeeds.
- `results.json`: overall and per-language macro/micro F1, updated without
  duplicate model/dataset entries. The script calculates these directly; running
  the older `eval.py` is unnecessary. Existing published result files are unchanged.
- `errors.jsonl`: failed attempts, including invalid model output and API errors.

Rerun the same command to resume. Successfully checkpointed examples are skipped.

If an older runner rejected answers that contain a JSON sentiment object plus
an explanation, use the offline repair command before retrying paid requests:

```bash
python3 repair_openrouter.py --output-dir /path/to/existing/run
```

Copy `repair_openrouter.py` beside the server's existing `run_openrouter.py`.
It replaces only that runner's `parse_label` function, preserving its model list,
prompt, settings and other functions. It verifies dataset hashes against the
checkpoint, backs up the runner before patching and backs up the checkpoint before
inserting recovered predictions. No API key or network request is needed. Stop
any process using the same output directory first; repair respects its lock.
Use `--dry-run` to inspect recovery without modifying the runner, checkpoint or
result files; `--data-dir` and `--script` override the default paths.

The parser accepts exactly one JSON object with an integer `sentiment` of 0, 1 or
2, optionally surrounded by explanatory text or Markdown fences. It rejects
multiple objects, duplicate keys, malformed JSON, and invalid label values.
Repair never overwrites an existing prediction. When several failed attempts
have recoverable answers, the earliest logged valid answer is used, without
consulting the gold label. Recovered records retain the raw answer, API model,
usage and error-log provenance; `errors.jsonl` remains unchanged. This is a
format-tolerant label-extraction policy, not strict JSON-format compliance.

Completed model/dataset runs are exported to `results.json` and `submissions/`
offline. Incomplete runs retain their saved predictions but receive no score.
Resume the ordinary runner with the same inference settings to finish missing
rows. Batch and regular model IDs remain separate; repair does not move answers
between them. For a `--limit` run, point repair at its `smoke-N/` directory.

For regular requests, an exhausted retry or permanent API error stops the run after other in-flight
requests finish; failures never become sentiment labels. Authentication errors
are not retried. Ctrl+C/SIGTERM retains saved predictions; requests in flight at
interruption can be charged and repeated. Only one process may use an output
directory at a time. Keep checkpoints on a local disk with reliable SQLite and
file locking support.

Changing the dataset contents, prompt, or inference settings requires a new
`--output-dir`; the script rejects incompatible checkpoints. Worker count,
timeout, and retry count can change when resuming. `--limit N` uses
`runs/openrouter/smoke-N/`, writes `smoke-results.json`, and never emits benchmark
submissions. Smoke predictions are not reused in full runs.

### Model settings

The task wording and three sentiment labels match the OpenRouter notebook
(prompt whitespace is normalized). Defaults are temperature 0 and JSON-object
output. Regular requests require the selected provider to support the supplied
parameters. Batch provider selection happens at submission; the per-request
`provider.require_parameters` option is not sent to the Batch API. See
[OpenRouter's parameter documentation](https://openrouter.ai/docs/api/reference/parameters).

- `--temperature default`: omit temperature for models that need their default.
- `--response-format text`: omit the JSON-mode API parameter; the prompt still
  requests JSON and only integer labels 0, 1, or 2 are accepted.
- `--reasoning-effort low`: explicitly choose reasoning effort if the model supports
  it; otherwise reasoning settings are left to the provider.
- `--max-tokens N`: optional output cap; leave enough room for reasoning. No cap
  is sent by default. Responses truncated by a token limit are rejected.
- `--attempts 3`, `--timeout 120`: total attempts per example and HTTP timeout.

Use separate output directories for experiments with different settings, and
prefer fixed model versions where available. Retries can add API charges beyond
the 2,600 BCS predictions per model (5,200 when both test sets are selected).
Inspect the smoke test before a full run.

Offline checks, without an API key:

```bash
python3 -m unittest discover -s . -p 'test_run_openrouter.py'
```

## Benchmark scores

![](evaluation-for-the-paper/sentiment-results-heatmap.png)

![](evaluation-for-the-paper/sentiment_gpt_comparison.png)

| Model                      |   Croatian (macro-F1) |   Croatian (micro-F1) |   Serbian (macro-F1) |   Serbian (micro-F1) |   Bosnian (macro-F1) |   Bosnian (micro-F1) |   English (macro-F1) |   English (micro-F1) |
|:---------------------------|----------------------:|----------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|
| Gemini 2.5 Flash           |              0.76076  |              0.786677 |             0.734062 |             0.760708 |             0.691179 |             0.731579 |             0.767511 |             0.767692 |
| GPT-4o                     |              0.756521 |              0.782186 |             0.738277 |             0.764432 |             0.700967 |             0.747368 |             0.77108  |             0.773077 |
| GPT-5                      |              0.755703 |              0.773204 |             0.768287 |             0.783054 |             0.758745 |             0.778947 |             0.784195 |             0.781923 |
| GPT-5-mini                 |              0.751794 |              0.761976 |             0.760502 |             0.773743 |             0.734124 |             0.752632 |             0.77311  |             0.770769 |
| Mistral Medium 3.1         |              0.733918 |              0.75524  |             0.704335 |             0.718211 |             0.641216 |             0.673684 |             0.759354 |             0.756684 |
| Gemma 3                    |              0.728032 |              0.741766 |             0.706839 |             0.725326 |             0.718384 |             0.742105 |             0.7676   |             0.766154 |
| LLaMA 3.3                  |              0.727872 |              0.742515 |             0.692514 |             0.711359 |             0.673139 |             0.710526 |             0.748669 |             0.745    |
| GPT-5-Nano                 |              0.710145 |              0.72006  |             0.719812 |             0.727188 |             0.684415 |             0.694737 |             0.751874 |             0.749231 |
| Qwen 3                     |              0.704196 |              0.728293 |             0.706558 |             0.723464 |             0.614208 |             0.657895 |             0.743945 |             0.743462 |
| Fine-Tuned BERT-Like Model |              0.698117 |              0.719311 |             0.710006 |             0.731844 |             0.696696 |             0.721053 |             0.727563 |             0.726538 |
| GPT-4o-mini                |              0.686036 |              0.718563 |             0.681355 |             0.705773 |             0.593245 |             0.652632 |             0.733126 |             0.733462 |
| LLaMA 4 Scout              |              0.668083 |              0.678892 |             0.650636 |             0.668529 |             0.628227 |             0.657895 |             0.705206 |             0.702308 |
| GPT-3.5-Turbo              |              0.651793 |              0.672904 |             0.664137 |             0.670391 |             0.583875 |             0.626316 |             0.69977  |             0.697692 |
| DeepSeek-R1-Distill        |              0.594813 |              0.613024 |             0.597349 |             0.614525 |             0.56766  |             0.589474 |             0.616906 |             0.617308 |
| Naive Bayes Classifier     |              0.431904 |              0.452096 |             0.441573 |             0.476723 |             0.447165 |             0.494737 |             0.262311 |             0.327692 |
| Support Vector Machine     |              0.34509  |              0.496257 |             0.369759 |             0.535382 |             0.345019 |             0.531579 |             0.34615  |             0.395385 |
| Dummy (Frequent)           |              0.196906 |              0.419162 |             0.210616 |             0.461825 |             0.215896 |             0.478947 |             0.162937 |             0.323462 |

------------------------------------------



## Contributing to the benchmark

Should you wish to contribute an entry, feel free to submit a folder in the [systems](systems) directory with or without the code used (see the submission examples in the directory).

The results JSON file name should start with `submission-` and the content should be structured like this:

```python
{
    "system": "Pick a name for your system",
    "predictions": [
        {   "train": "what you trained on", # e.g. "ParlaSent (train split)"
            "test": "what you evaluated on", # should be "ParlaSent-EN-test" or "ParlaSent-BCS-test"
            "predictions": [....] # The length of predictions should match the length of test data
        },
    ],
    # Additional information, e.g. fine-tuning params:
    "model": "EMBEDDIA/crosloengual-bert",
    "lr": "4e-5",
    "epoch": "15"
}
```

All submission JSON files should be saved in a `submissions` directory inside the directory for your system. They will be evaluated against the datasets in the `data/datasets` directory.

It is highly encouraged that you also provide additional information about your system in a README file, and that you provide the code used for the classification with the system.

## Evaluation

Micro and Macro F1 scores will be used to evaluate and compare systems.

The submissions are evaluated using the following code with the path to the submissions directory (e.g., ``systems/dummy-classifier/submissions``) as the argument. The log file is to be saved in the relevant system directory:
```python eval.py "submission-path" > systems/dummy-classifier/evaluation.log```

The code produces:
- a JSON file with the results of all tested models: `results/results.json`
- a table with the results, e.g. `results/results-ParlaSent-BCS-test.md`
