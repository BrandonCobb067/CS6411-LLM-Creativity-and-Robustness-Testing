# Creativity Robustness and Sensitivity Testing

Counterfactual evaluation of creativity metrics on human-written stories from the LitBench test set.

The notebook is the implementation: [LLM Project.ipynb](LLM%20Project.ipynb). It is self-contained and resumable.

## Pipeline

1. Load `SAA-Lab/LitBench-Test-Release` human stories.
   - Prompts and chosen/rejected labels are discarded.
   - Duplicate IDs and texts are removed; stories are filtered to 100–800 words.
   - 50 base stories and a disjoint 500-story syntax reference corpus are persisted.
2. Generate five counterfactual edits per story: `paraphrase`, `lengthen`, `shorten`, `add_character`, `remove_theme`.
   - Length and semantic-shift validation is applied; failures are recorded, not silently accepted.
3. Evaluate original and successful edits with:
   - Creativity Index (Infini-Gram L-uniqueness, L=5–7)
   - Perplexity under `meta-llama/Llama-3.1-8B`
   - SpaCy POS template reuse (`n=4..8`, top-100 held-out templates)
   - The Lu et al. Appendix G LLM-as-Judge prompt, for every configured judge
   - Semantic Novelty Score from five extracted concepts
4. Write per-variant tables and plots for original, content-preserving, and content-changing edits.

The Creativity Index / Infini-Gram metric is intentionally omitted.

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

`meta-llama/Llama-3.1-8B` is gated. Without access, PPL is disabled and the other metrics still run. PPL loads one 8B model in bf16, so use a GPU with roughly 16 GB or more.

## Configuration

```python
GENERATOR_MODEL = "qwen2.5:7b"
EMBEDDING_MODEL = "nomic-embed-text:latest"  # "" -> local all-MiniLM-L6-v2
JUDGE_MODELS = ["qwen2.5:7b", "llama3.2:latest"]
```

Every judge in `JUDGE_MODELS` is run on every text. `SNS_EXTRACTOR_MODEL` defaults to the first judge.

The judge prompt is verbatim from Lu et al., Appendix G, and uses the paper’s two-turn conversation: analysis, then scoring. It says “movie plot” because that is the paper’s prompt. Judge temperature is `1.0` and `max_tokens` is `3000`.

## Run

Open the notebook and run it top-to-bottom, or run the final end-to-end cell. Interrupting and rerunning resumes existing persisted results.

- Change `NUM_BASE_STORIES` only after deleting `data/` and `results/`.
- To retry failed edits or recompute metrics, delete the corresponding JSONL file.
- PPL uses a single forward pass and refuses stories over 2048 tokens; the 800-word filter keeps normal stories below that.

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
results/sns.jsonl                   concepts and SNS
results/summary_by_variant.csv      metric means by variant
results/delta_summary.csv           mean deltas vs original
results/content_group_summary.csv   content-preserving vs content-changing
results/manipulation_summary.csv    length, semantic-shift, and pass rates
results/judge_summary.csv           judge means by model
figures/*.png                       plots
```

## Notes

- The Creativity Index adds one Infini-Gram API query per novel token n-gram, plus conditional longer queries. It is the slowest metric to add to an existing run; completed CI records are skipped on restart.
- The test release is used because the official `SAA-Lab/LitBench-Test` release contains only Reddit comment IDs; obtaining text there requires Reddit API rehydration.
- Do not redistribute generated `data/` files; Reddit content has licensing and privacy caveats.
- PPL absolute values depend on model and tokenization; use paired deltas for the counterfactual comparison.
- `lengthen` and `shorten` are length manipulations; judge changes there may be length bias.
- `add_character` and `remove_theme` move creativity in opposite directions; report them separately.
