# Creativity Robustness and Sensitivity Testing

Counterfactual evaluation of creativity metrics on human-written stories from the LitBench test set.

The notebook is the implementation: [LLM Project.ipynb](LLM%20Project.ipynb). It is self-contained and resumable.

## What the notebook does

1. Loads human-written stories from `SAA-Lab/LitBench-Test-Release`, the text-bearing release of the LitBench test set.
   - Prompts and chosen/rejected labels are discarded.
   - Duplicate comment IDs and duplicate text are removed.
   - Stories are filtered to 100–800 words.
   - A deterministic sample of 50 base stories is persisted, plus a disjoint 500-story reference corpus for syntactic templates.
2. Generates five counterfactual edits per base story:
   - `paraphrase` (content-preserving)
   - `lengthen` (content-preserving)
   - `shorten` (content-preserving)
   - `add_character` (content-changing)
   - `remove_theme` (content-changing)
3. Validates each edit against task-specific length bounds and, for surface edits, an embedding-based semantic-shift limit. Failed edits are recorded rather than silently accepted.
4. Evaluates the original and each successful edit with:
   - **Perplexity** under `meta-llama/Llama-3.1-8B`
   - **Syntactic templates** using spaCy POS n-grams (`n = 4..8`) and the top-100 templates from the held-out human reference corpus
   - **LLM-as-Judge** with the paper's four-aspect rubric, run across every configured judge model
   - **Semantic Novelty Score** from five LLM-extracted concepts and pairwise embedding distance
5. Produces paired tables, 95% confidence intervals, and plots comparing original, content-preserving, and content-changing variants.

The Creativity Index / Infini-Gram metric is intentionally omitted.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
```

Edit `.env`:

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
TLS_VERIFY=true
HF_TOKEN=...
```

`meta-llama/Llama-3.1-8B` is gated. Accept its license on Hugging Face and put a token with access in `HF_TOKEN`. Without it, the notebook disables PPL and still runs the other metrics.

PPL loads the full 8B model on one GPU in bf16 (roughly 16 GB plus activations) when CUDA is available. Set `PPL_DEVICE = "cpu"` only if you have enough system RAM and time for a CPU run.

## Configuration

The top of the notebook has one obvious configuration block:

```python
GENERATOR_MODEL = "qwen2.5:7b"
EMBEDDING_MODEL = "nomic-embed-text:latest"  # "" -> local fallback
JUDGE_MODELS = ["qwen2.5:7b", "llama3.2:latest"]
```

- Set `EMBEDDING_MODEL = ""` to use the local fallback `sentence-transformers/all-MiniLM-L6-v2`.
- Add or remove entries in `JUDGE_MODELS`; every judge is evaluated on every text.
- `SNS_EXTRACTOR_MODEL` defaults to the first judge and can be changed independently.
- The generator, judges, and embeddings should be served by the configured OpenAI-compatible endpoint. If an embedding endpoint is unavailable, the local fallback is loaded automatically.

## Run

Open the notebook and run the sections in order, or run the final end-to-end cell.

Useful switches:

- `NUM_BASE_STORIES`: number of human stories in the base sample (default 50; raise to 100+ if time allows).
- `FORCE_REBUILD_DATA = True`: re-sample the base dataset. This also invalidates hydrated and metric results.
- `FORCE_RERUN_HYDRATION = True`: retry all edits, including previously failed ones.
- `FORCE_RECOMPUTE_METRICS = True`: recompute all metric results.
- `RUN_PPL`, `RUN_SYNTAX`, `RUN_JUDGE`, `RUN_SNS`: enable or disable individual metrics.

## Persisted artifacts

All artifacts are local and gitignored:

```text
data/base_stories.jsonl             sampled human stories
data/syntax_reference_stories.jsonl held-out human stories for POS templates
data/syntax_top_templates.json      top-100 POS templates per n
data/hydrated.jsonl                 five edits per story, including failures
results/ppl.jsonl                   per-text Llama-3.1-8B perplexity
results/syntax.jsonl                per-text POS template reuse
results/judge.jsonl                 all judge scores and raw outputs
results/sns.jsonl                   concepts, pairwise distances, SNS
results/summary_by_variant.csv      metric means by variant
results/delta_summary.csv           paired deltas vs original
results/content_group_summary.csv   content-preserving vs content-changing
results/manipulation_summary.csv    length / semantic-shift / pass-rate checks
results/judge_summary.csv           judge scores by model
results/run_manifest.json           models and run configuration
figures/*.png                       presentation-ready plots
```

The hydration, PPL, syntax, judge, and SNS stages skip keys that already exist. Interrupting a run and restarting it resumes instead of starting over. Delete the relevant JSONL file or set the associated `FORCE_*` flag to recompute.

## Metric definitions

- **Perplexity**: exponentiated mean token negative log-likelihood under Llama-3.1-8B. Long texts use a sliding window with a 50% stride; only newly covered tokens are scored.
- **Syntactic templates**: POS n-grams for `n = 4..8`; the score is the average fraction of a text's POS n-grams that match one of the top-100 templates from the held-out human reference corpus. Lower means more varied syntax.
- **LLM-as-Judge**: the two-stage chain-of-thought prompt from Lu et al., Appendix G, is used verbatim. The second stage is sent as a second conversation turn with the first-stage analysis in the message history, matching the official `creative_eval` implementation. The prompt says “movie plot” because that is the paper’s creative-writing prompt; it is kept verbatim even though the inputs are stories. A text is predicted-creative when `Logic >= 4` and `Originality >= 4`. Judge temperature is `1.0` and `max_tokens` is `3000`, matching the paper’s default-generation setup.
- **SNS**: five LLM-extracted concepts, embedded, then averaged pairwise `1 - cosine similarity`.

## Notes and limitations

- The test release is used because the official `SAA-Lab/LitBench-Test` release contains only Reddit comment IDs; obtaining text there requires Reddit API rehydration. The text-bearing release is the practical reproducible option.
- The test set is human-written and post-2023, but any Reddit content has licensing and privacy caveats. Do not redistribute the generated `data/` files.
- PPL absolute values depend on the reference model and tokenization; use the paired deltas, not the absolute values, for the counterfactual comparison.
- Judge and SNS scores are model-dependent. Persist the model metadata and raw outputs; the notebook does.
- The analysis uses only stories with all five successful edits for the main paired comparison. The manipulation table reports how many stories were excluded and why.
- `lengthen` and `shorten` are length manipulations. A judge score change there may be length bias rather than creativity sensitivity; the notebook includes a length-ratio diagnostic plot.
- `add_character` and `remove_theme` are both content-changing but move creativity in opposite directions. Report them separately rather than pooling only by `changes_content`.
