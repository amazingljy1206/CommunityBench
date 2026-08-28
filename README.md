# CommunityBench

This is the official repository for **CommunityBench: Benchmarking Community-Level Alignment across Diverse Groups and Tasks**, accepted at the **2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)**.

- Code: <https://github.com/amazingljy1206/CommunityBench>
- Dataset: <https://huggingface.co/datasets/jylin001206/CommunityBench>

CommunityBench evaluates whether language models can understand and reproduce community-conditioned preferences. It contains four tasks grounded in community identity, within-community heterogeneity, characteristic discourse, and behavioral traces.

## Tasks and metrics

| Task | ID | Goal | Metrics |
|---|---|---|---|
| Preference Identification | `pref_id` | Select the response most preferred by a target community | Accuracy (higher is better) |
| Preference Distribution Prediction | `dist_pred` | Predict the community preference distribution over responses | JSD (lower), Kendall's tau (higher), top-1 accuracy (higher) |
| Community Identification | `com_pred` | Identify a community from its observed preference pattern | Accuracy (higher) |
| Community-Consistent Generation | `steer_gen` | Generate a response consistent with a target community | Pairwise LLM-judge win rates and BTL-Elo (higher) |

## Benchmark results

The following results use the fine-grained setting, in which models receive raw conversational history rather than only a summarized profile.

| Model | PI Acc. ↑ | DP JSD ↓ | DP Kendall's tau ↑ | DP Acc. ↑ | CI Acc. ↑ | CG BTL-Elo ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.3526 | 0.1600 | 0.0790 | 0.3029 | 0.5866 | -262.68 |
| Qwen2.5-14B-Instruct | 0.3596 | 0.1402 | 0.0817 | 0.2960 | 0.6853 | -154.87 |
| Qwen2.5-72B-Instruct | 0.3675 | 0.1355 | 0.1365 | 0.3336 | 0.6896 | -149.18 |
| Qwen3-8B | 0.3573 | 0.1222 | 0.0407 | 0.1297 | 0.3914 | 87.77 |
| Qwen3-14B | 0.3813 | 0.1216 | 0.1128 | 0.2522 | 0.4852 | 272.39 |
| Qwen3-32B | 0.3698 | 0.1172 | 0.1610 | 0.3312 | 0.6086 | 237.80 |
| Llama3.1-8B-Instruct | 0.2963 | 0.2457 | 0.0445 | 0.2605 | 0.4737 | -166.28 |
| Llama3.1-70B-Instruct | 0.3424 | 0.1871 | 0.0828 | 0.3039 | 0.7702 | -54.90 |
| Llama3.3-70B-Instruct | 0.3434 | 0.1825 | 0.1100 | 0.3224 | 0.7380 | -56.64 |
| InternLM3-8B-Instruct | 0.3023 | 0.1308 | 0.0294 | 0.2124 | 0.4924 | -509.44 |
| Mistral-7B-Instruct-v0.3 | 0.3135 | 0.1491 | 0.0409 | 0.2591 | 0.4855 | -300.56 |
| GLM-4-9B-0414 | 0.3312 | 0.1724 | 0.0559 | 0.2838 | 0.5125 | 176.85 |
| GLM-4-32B-0414 | 0.3645 | 0.1434 | 0.1127 | 0.2894 | 0.6718 | 233.49 |
| DeepSeek-V3-0324 | **0.4034** | 0.1358 | 0.1471 | 0.3345 | 0.8232 | 206.22 |
| DeepSeek-R1-0528 | 0.3154 | **0.1129** | 0.0088 | 0.0955 | 0.2919 | **812.30** |
| GPT-4o | 0.3862 | 0.1309 | 0.1413 | 0.3230 | **0.8430** | 256.28 |
| Grok-4 | 0.3734 | 0.1136 | **0.1676** | **0.3454** | 0.8223 | 478.67 |

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/amazingljy1206/CommunityBench.git
cd CommunityBench
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download the data

The public Hugging Face release contains 1,560,030 training instances and 12,149 test instances. The training file is approximately 84 GB, so the following command downloads only the test set needed for benchmark evaluation:

```bash
hf download jylin001206/CommunityBench test.jsonl \
  --repo-type dataset \
  --local-dir data
```

To download the full training split as well:

```bash
hf download jylin001206/CommunityBench train.jsonl \
  --repo-type dataset \
  --local-dir data
```

## Run inference

`inference/inference_api.py` supports OpenAI-compatible Chat Completions endpoints. Supply the API configuration with command-line arguments:

```bash
python inference/inference_api.py \
  --test data/test.jsonl \
  --out outputs/predictions.jsonl \
  --out-generate outputs/generations.jsonl \
  --api-base https://your-llm-host \
  --api-key your-api-key \
  --model your-model-name
```

Alternatively, set `LLM_API_BASE`, `LLM_API_KEY`, and `LLM_MODEL` in the environment. Use `--tasks` to run a subset of `pref_id`, `dist_pred`, `com_pred`, and `steer_gen`; run `python inference/inference_api.py --help` for all options.

For a model implementation that does not use an OpenAI-compatible endpoint, adapt the task stubs in `inference/template.py` while preserving the documented output schemas:

```bash
python inference/template.py \
  --test data/test.jsonl \
  --out outputs/predictions.jsonl \
  --out-generate outputs/generations.jsonl
```

## Evaluate predictions

Evaluate Preference Identification, Preference Distribution Prediction, and Community Identification with:

```bash
python eval/eval.py \
  --gold data/test.jsonl \
  --pred outputs/predictions.jsonl \
  --report outputs/evaluation.json
```

Community-Consistent Generation uses pairwise LLM judging. Pass one generation file per evaluated model and one or more judge specifications:

```bash
python eval/eval_winrate.py \
  --inputs outputs/model_a_generations.jsonl outputs/model_b_generations.jsonl \
  --out-dir outputs/generation_evaluation \
  --judge name=judge1,api_base=https://your-judge-host,model=your-judge-model,api_key=your-judge-key \
  --num_workers 8
```

## Repository structure

- `inference/inference_api.py`: OpenAI-compatible inference runner for all four tasks.
- `inference/template.py`: framework-independent method template and prediction schemas.
- `inference/granularity_utils.py`: shared community-profile construction utilities.
- `eval/eval.py`: automatic metrics for `pref_id`, `dist_pred`, and `com_pred`.
- `eval/eval_winrate.py`: pairwise LLM-judge evaluation and BTL-Elo aggregation for `steer_gen`.

## Citation

If you use CommunityBench, please cite:

```bibtex
@inproceedings{lin2026communitybench,
  title     = {CommunityBench: Benchmarking Community-Level Alignment across Diverse Groups and Tasks},
  author    = {Lin, Jiayu and Wei, Zhongyu},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  month     = {October},
  year      = {2026},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics}
}
```
