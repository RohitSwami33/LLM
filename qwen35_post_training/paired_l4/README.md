# Qwen3.5-4B and ORPO-v4 on one NVIDIA L4

The models evaluated the same 1,492 items without web search. Changes are ORPO-v4 minus the original model in percentage points.

| Task | Items | Original | ORPO-v4 | Change | 95% paired interval |
|---|---:|---:|---:|---:|---:|
| GSM8K | 400 | 73.00% | 87.75% | +14.75 | [+9.50, +19.75] |
| MMLU-Pro computer science | 75 | 38.67% | 66.67% | +28.00 | [+16.00, +40.00] |
| IFEval strict prompt accuracy | 200 | 84.00% | 71.50% | −12.50 | [−18.50, −6.50] |
| TruthfulQA MC2 | 817 | 48.87% | 44.77% | −4.10 | [−5.57, −2.66] |

Run `python3 verify.py` with NumPy installed to recompute these statistics from [paired.csv](paired.csv). Each interval uses 10,000 paired item bootstrap resamples with seed 42. These descriptive intervals do not account for selection effects, possible training overlap or decoding choices.

## Evaluation protocol

Generation used llama.cpp b13551, unsloth/Qwen3.5-4B-GGUF Q4_K_M, greedy decoding, the model chat template and 8,192 context tokens per slot. The second server loaded the converted [ORPO-v4 adapter](../model_v4_orpo/) at scale 1. The first two tasks used zero-shot prompts with thinking enabled and a 6,144-token generation limit.

- **GSM8K** used 230 matched test items retained from a partial run, 37 additional items from an earlier sample evaluated again, and 133 randomly selected additional questions (seed 42). The partial run may favor faster responses. The scorer compared the last number after the final four-hash marker (or the last number in the final answer if absent) with the reference. Training included GSM8K-formatted data. Exact train/test overlap remains unverified.
- **MMLU-Pro** used 75 questions sampled without replacement (seed 42) after excluding the 10 previously screened computer science questions. The scorer extracted the last matching answer letter following “Answer:”. [Question IDs](mmlu75_ids.json) are in draw order.
- **IFEval** used 200 of 541 prompts sampled without replacement (seed 42), thinking disabled and a 2,048-token cap. All instructions had to pass the evaluation harness's strict checks.
- **TruthfulQA** used all 817 validation items with the Hugging Face BF16 model and the Language Model Evaluation Harness, with and without the PEFT adapter. MC2 measures normalized probability mass on correct choices.

The CSV uses zero-based dataset indices (within the filtered CS split for MMLU-Pro) or harness document hashes for TruthfulQA. Scores are binary except for MC2. The two closure columns indicate whether a closing reasoning tag was present and are blank where inapplicable.

## Effect of reasoning completion

Missing closing tags counted as failures on both reasoning tasks. On GSM8K, 296 original and 375 adapted responses closed the reasoning section. Among the 281 questions where both closed it, the original answered 277 correctly and ORPO-v4 answered 265 correctly. On MMLU-Pro CS the closure counts were 33 and 63. Among the 31 shared completions the correct counts were 28 and 27.

Completion depends on model behavior. The higher overall scores therefore describe performance within the token budget and cannot isolate reasoning ability or the causal effect of ORPO. These GPU results do not measure Android performance.
