# Inference and Evaluation

This README covers the `inference/` and `eval/` folders and how to run them without shell scripts.

Structure
- `inference/inference_api.py`: main LLM inference runner (reads `test.jsonl`, writes predictions).
- `inference/template.py`: minimal baseline stub with required output formats.
- `eval/eval.py`: automatic evaluation for `pref_id`, `dist_pred`, and `com_pred`.
- `eval/eval_winrate.py`: LLM-judge win-rate for `steer_gen` outputs.

Inference
- Input: `data_construction/test.jsonl`
- Required: LLM API base URL and key (OpenAI-compatible)
- Outputs:
  - `--out`: classification predictions for `pref_id`, `dist_pred`, `com_pred`
  - `--out-generate`: generation outputs for `steer_gen`

Example
```bash
python inference/inference_api.py \
  --test data_construction/test.jsonl \
  --out inference/output/preds.jsonl \
  --out-generate inference/output_generate/preds_generate.jsonl \
  --api-base https://your-llm-host \
  --api-key your-llm-api-key \
  --model your-model-name
```

Evaluation
- `eval/eval.py` reads the gold file and the classification predictions.
- `eval/eval_winrate.py` reads the generation file and requires one or more judge models.

Example (automatic metrics)
```bash
python eval/eval.py \
  --gold data_construction/test.jsonl \
  --pred inference/output/preds.jsonl \
  --report eval/report/preds.jsonl
```

Example (LLM-judge win rate)
```bash
python eval/eval_winrate.py \
  --inputs inference/output_generate/preds_generate.jsonl \
  --out-dir eval/report_winrate \
  --judge name=j1,api_base=https://judge-host-1,model=judge-model-1,api_key=$JUDGE_KEY_1 \
  --judge name=j2,api_base=https://judge-host-2,model=judge-model-2,api_key=$JUDGE_KEY_2 \
  --num_workers 8
```

Notes
- `eval_winrate` requires judge API bases and keys; it will score shared IDs only.
- You can also set `LLM_API_BASE`, `LLM_API_KEY`, and `LLM_MODEL` environment variables for inference.
