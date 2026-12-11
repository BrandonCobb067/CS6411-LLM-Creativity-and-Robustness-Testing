# Creativity Robustness and Sensitivity Testing

Counterfactual evaluation of creativity metrics on human-written stories from the LitBench test set.

The notebook is the implementation: [LLM Project.ipynb](LLM%20Project.ipynb). It is self-contained and resumable.

## Pipeline

1. Load `SAA-Lab/LitBench-Test-Release` human stories.
   - Prompts and chosen/rejected labels are discarded.
   - Duplicate IDs and texts are removed; stories are filtered to 100–800 words.
   - 150 base stories and a disjoint 500-story syntax reference corpus are persisted.
2. Generate five counterfactual edits per story: `paraphrase`, `lengthen`, `shorten`, `add_character`, `remove_theme`.
   - Length and semantic-shift validation is applied; failures are recorded, not silently accepted.
3. Evaluate original and successful edits with:
   - Creativity Index (Infini-Gram L-uniqueness, L=5–7)
   - Perplexity under `meta-llama/Llama-3.1-8B`
   - SpaCy POS template reuse (`n=4..8`, top-100 held-out templates)
   - The Lu et al. Appendix G LLM-as-Judge prompt, for every configured judge
   - Semantic Novelty Score from five extracted concepts
4. Write per-variant tables and plots for original, content-preserving, and content-changing edits.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
```

Edit `.env` with your OpenAI-compatible endpoint and Hugging Face token:

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
TLS_VERIFY=true
HF_TOKEN=...
```

`meta-llama/Llama-3.1-8B` is gated. Without access, PPL is disabled and the other metrics still run. By default PPL loads the model in 4-bit NF4 (`PPL_LOAD_IN_4BIT = True`), which fits an 8 GB GPU. Set it to `False` only if you have enough VRAM for bf16.

## Configuration

Model IDs and the judge list are set in the notebook’s configuration cell. Every judge in `JUDGE_MODELS` is run on every text, and SNS also runs once per judge model (`SNS_MODELS = JUDGE_MODELS`).

The judge prompt is verbatim from Lu et al., Appendix G, and uses the paper’s two-turn conversation: analysis, then scoring. It says “movie plot” because that is the paper’s prompt. The current configuration uses judge temperature `0.0`, `JUDGE_MAX_TOKENS=8192`, and `SNS_MAX_TOKENS=2048`.

PPL is 4-bit NF4 by default. Quantized PPL is not directly comparable to the paper’s bf16 PPL; use paired deltas and report the quantization setting.

## Creativity Index local index

CI follows the paper’s public `creative_eval` implementation: the OLMo tokenizer plus a local `v4_dolmasample_olmo` Infini-Gram index. This avoids API rate limits entirely.

`infini-gram` supports Linux and macOS, not native Windows. On Windows, run this part in WSL2.

Download the 53 GiB index from the public S3 bucket:

```bash
aws s3 cp --no-sign-request --recursive \
  s3://infini-gram-lite/index/v4_dolmasample_olmo \
  "$CI_LOCAL_INDEX_PATH/v4_dolmasample_olmo"
```

Set `CI_LOCAL_INDEX_PATH` in the notebook to the parent directory, for example:

```python
CI_LOCAL_INDEX_PATH = "/data/infini-gram"
```

The engine maps the index from disk; an SSD is strongly recommended. If `CI_LOCAL_INDEX_PATH` is empty, CI is disabled and the other metrics still run.

If you have old API-based `results/creativity_index.jsonl` records, delete that file before rerunning CI locally.

## Verify Llama and Hugging Face before running

Run these on the machine that will execute PPL.

**1. Check the Windows GPU driver**

```powershell
nvidia-smi
```

You should see the RTX 4060 Ti and a driver version.

**2. Check the Python environment used by Jupyter**

```python
import sys, torch
print(sys.executable)
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA")
```

`torch.version.cuda` must not be `None`. If it is, reinstall the CUDA PyTorch wheel into this exact interpreter.

**3. Check Hugging Face authentication**

```python
from huggingface_hub import whoami
print(whoami()["name"])
```

**4. Check the gated model and 4-bit load**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "meta-llama/Llama-3.1-8B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
print("tokenizer ok")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
)
print("model device:", model.device)
print("first parameter:", next(model.parameters()).device)
print("CUDA allocated GB:", torch.cuda.max_memory_allocated() / 1e9)
print("4-bit loaded:", getattr(model, "is_loaded_in_4bit", None))
```

You want both devices to be `cuda:0`, CUDA memory allocated above zero, and `is_loaded_in_4bit=True`. `hf_device_map` is not exposed by every Transformers version; do not use it as the success check.

**5. Check one PPL calculation**

```python
text = "The quick brown fox jumps over the lazy dog."
ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
with torch.inference_mode():
    loss = model(input_ids=ids, labels=ids).loss
print("PPL:", torch.exp(loss).float().item())
print("VRAM GB:", torch.cuda.max_memory_allocated() / 1e9)
```

On native Windows, `bitsandbytes` can fail to load. If so, use WSL2 Ubuntu with the NVIDIA driver, install the CUDA PyTorch wheel there, and run Jupyter from WSL. Do not use 8-bit on 8 GB VRAM; it will not leave enough memory for activations.

## Run

Open the notebook and run it top-to-bottom, or run the final end-to-end cell. Interrupting and rerunning resumes existing persisted results.

- Change `NUM_BASE_STORIES` only after deleting `data/` and `results/`.
- To retry failed edits or recompute metrics, delete the corresponding JSONL file.
- PPL uses a single forward pass and refuses stories over 2048 tokens; the 800-word filter keeps normal stories below that.
- If 4-bit PPL runs out of memory, lower `PPL_MAX_LENGTH` or close other GPU applications.
- All counterfactual edits use one global `MAX_GEN_TOKENS=16384` budget. Any completion with `finish_reason="length"` is rejected, even if its word ratio is acceptable. Every hydration record stores `finish_reason`, `max_tokens_used`, and, on failure, token usage in `error_details`.

## Artifacts

```text
data/base_stories.jsonl             sampled human stories
data/syntax_reference_stories.jsonl held-out stories for POS templates
data/syntax_top_templates.json      top-100 POS templates per n
data/hydrated.jsonl                 five edits per story, including failures
results/creativity_index.jsonl      per-text Infini-Gram L-uniqueness
results/ppl.jsonl                   per-text perplexity
results/syntax.jsonl                per-text POS template reuse
results/judge.jsonl                 raw judge scores by model
results/sns.jsonl                   concepts and SNS, one row per judge model
results/sns_summary.csv             SNS means by extractor model
results/summary_by_variant.csv      metric means and counts by variant
results/delta_summary.csv           mean deltas and n vs original
results/manipulation_summary.csv    length, semantic-shift, and pass rates
results/judge_summary.csv           judge means by model
figures/*.png                       plots
```

## Notes

- The Creativity Index uses the paper’s local Infini-Gram engine and DJ Search, so it has no network rate limits. It requires the 53 GiB local index and Linux/macOS or WSL2. The index is memory-mapped from disk on a single machine; CI records are skipped on restart.
- Error records are retried on rerun. Successful records are skipped. Judge errors retain the judge model; SNS errors retain the extractor model. SNS uses `SNS_MAX_TOKENS=2048` and judges use `JUDGE_MAX_TOKENS=8192`.
- With 150 base stories, SNS and judges multiply quickly: 900 evaluated texts × (10 judge calls + 5 SNS calls) plus hydration and CI. Expect this to be much slower than the 50-story run.
- The analysis reports per-task deltas with `n` and per-variant metric counts. It no longer writes the pooled `content_group_summary.csv`/`content_groups.png`; those old files are stale and should be deleted. `shorten`/`lengthen` and `add_character`/`remove_theme` should be interpreted separately.
- Do not mix judge models across runs. `JUDGE_MODELS` must match the models used for existing `results/judge.jsonl`, or delete that file before rerunning. The same applies to SNS extractor changes.
- Old hydration records do not contain `finish_reason`/`max_tokens_used`; they were generated before that schema. Regenerate hydration if you need a fully auditable dataset.
- The test release is used because the official `SAA-Lab/LitBench-Test` release contains only Reddit comment IDs; obtaining text there requires Reddit API rehydration.
- Do not redistribute generated `data/` files; Reddit content has licensing and privacy caveats.
- PPL absolute values depend on model, tokenization, and quantization; use paired deltas for the counterfactual comparison. The notebook defaults to 4-bit NF4 because 8 GB VRAM cannot hold the full bf16 model.
- `lengthen` and `shorten` are length manipulations; judge changes there may be length bias.
- `add_character` and `remove_theme` move creativity in opposite directions; report them separately.
