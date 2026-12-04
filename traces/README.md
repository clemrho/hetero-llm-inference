# Traces (owner: Hannah)

One JSON object per line, **one line per workflow**. Only token counts and timings are
stored, not text: prefix caching only depends on *which tokens are shared and how many*,
so `replay/replay.py` rebuilds prompts from these numbers (as token ids) and both devices
see identical input.

```json
{
  "wf_id": "syn-s5-c4096-2",
  "source": "synthetic",
  "arrival_s": 0.0,
  "steps": [
    {"prompt_tokens": 4096, "output_tokens": 120, "tool_s": 1.4, "obs_tokens": 512},
    {"prompt_tokens": 4728, "output_tokens": 95,  "tool_s": 0.0, "obs_tokens": 0}
  ]
}
```

| Field | Meaning |
|---|---|
| `prompt_tokens` | full context sent at this step; must never shrink (earlier steps are a prefix of later ones) |
| `output_tokens` | tokens generated at this step (replay sends `max_tokens` = this, with `ignore_eos`) |
| `tool_s` | tool wait after this call, the gap GapShift uses; 0 on the last step |
| `obs_tokens` | tool output appended before the next step (informational; `prompt_tokens` is what replay uses) |
| `arrival_s` | start time for `--mode open`; ignored by the default closed-loop replay |

Required: `wf_id`, `steps[].prompt_tokens`, `steps[].output_tokens`, `steps[].tool_s`. Anything else is metadata.

## Synthetic

```bash
python traces/gen_synthetic.py                         # 32 workflows -> traces/synthetic.jsonl
python traces/gen_synthetic.py --max_model_len 16384   # if vLLM runs with --max-model-len 16384
```

Plan parameters: steps {3, 5, 7, 9} × initial context {1k, 4k}, 4 workflows per combo,
400–600 tokens of tool output per step, 0.5–2 s tool wait, 50–200 output tokens.

**`--max_model_len` must match vLLM.** At 8192, the 9-step × 4k workflows don't fit and get cut to
7 steps (the generator prints a table of what was cut). Running vLLM with `--max-model-len 16384`
on both devices keeps every workflow at full length.

### Simulation seeds

`traces/sim/` holds three extra seeds with the shapes of the EC2 long16 and short64
traces, used by `scripts/sim_compare.py` so that a policy is not tuned to one trace:

```bash
python traces/gen_synthetic.py --steps 3 5 --init_ctx 8192 16384 --per_combo 4 --obs_min 1500 --obs_max 3000 \
    --out_min 20 --out_max 60 --tool_min 0.5 --tool_max 2.0 --max_model_len 32768 --seed 1 --out traces/sim/long16_s1.jsonl
python traces/gen_synthetic.py --steps 3 5 --init_ctx 2048 8192 --per_combo 16 --obs_min 400 --obs_max 600 \
    --out_min 20 --out_max 60 --tool_min 0.2 --tool_max 0.8 --max_model_len 16384 --seed 1 --out traces/sim/short64_s1.jsonl
```

## HotpotQA

```bash
pip install datasets
python traces/collect_hotpotqa.py --llm_url http://127.0.0.1:8000 --n 50          # -> traces/hotpotqa.jsonl
python traces/collect_hotpotqa.py --llm_url http://127.0.0.1:8000 --n 50 --tool context   # no internet
```

Same format, `"source": "hotpotqa-wiki"` (or `"hotpotqa-context"`). A ReAct agent answers sampled
HotpotQA questions (distractor, validation) with `search[entity]`, `lookup[keyword]` and
`finish[answer]`; each question is one workflow. Per step it records the prompt and output token
counts reported by vLLM (Qwen3 tokenizer), the tool's wall-clock time and the observation size.
The prompt is append-only (prompt + generated text + observation), so earlier steps are a prefix
of later ones.

- `--tool wiki` (default) queries the live Wikipedia API, so `tool_s` is real tool latency.
  `--tool context` searches only the question's own HotpotQA paragraphs; `tool_s` is then ~0
  and should not be used for gap timing.
- The LLM endpoint must serve the same model as the experiments (`Qwen/Qwen3-4B`), and
  `--max_model_len` must match vLLM; a workflow that no longer fits is cut (`"truncated": true`).
- Extra metadata: `question`, `gold_answer`, `pred_answer`, `finished`, `em`, `f1`, `type`,
  `level`, `invalid_actions`, `tool_errors`, `model`, and per step `action`. Replay ignores them.
- Replay rebuilds prompts from random token ids, so the shared instruction prefix of real ReAct
  prompts is not shared across workflows (a conservative assumption), and accuracy is not
  measured during replay.
- The longest final `prompt_tokens` (printed at the end) must be inside the device profile grid.

The same file can compare `CA`, `GAPSHIFT` (v3), `GAPSHIFT_KV` and
`GAPSHIFT_HYBRID`. See [the combined-method guide](../docs/gapshift_hybrid.md).
Check the smallest prompt too: real QA traces may start below the old 1K profile
minimum. Replay uses token counts and timings only, and supplies no future trace
steps or actual future tool durations to the hybrid planner.
