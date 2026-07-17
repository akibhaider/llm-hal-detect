# context.md — অলীকবচন Hallucination Detector: Design Log

Running log of every design step and decision. Newest entries at the bottom of each section. Written so the project can be lifted cleanly into another repo.

---

## 1. Task summary

Binary classification per row: `context` (or `[NULL]`), `prompt_bn`, `response_bn` → `label` (1 = faithful, 0 = hallucinated). Metric: **macro F1**. Two phases:
- Phase 1: Kaggle leaderboard, `test set.csv` (2,516 rows).
- Phase 2: in-person, ~5,000 rows, broader sources (Common Crawl bn, bn Wikipedia + Banglapedia, bangladesh.gov.bd, ebanglalibrary, newspapers, bdlaws, NCTB). Must be Kaggle code-competition compliant and fit the kernel budget at 5k scale. Optimize for generalization, not Phase-1 memorization.

Three cultural bands: C0 (global facts), C1 (Bangladeshi-situated — headline phenomenon), C2 (contested/recent/time-sensitive).

## 2. Repo state (pre-existing, before 2026-07-17)

- `bangla_fact_extraction.ipynb` — extracts (subject, attribute, question, answer) facts from Bengali Wikipedia passages. Outputs `facts_progress.jsonl`, `small_facts_progress.json`.
- `generate_qa.py` + `bengali_qa_generation_qwen3.5*.ipynb` — QA-pair generation from contexts via local Ollama (qwen2.5:14b recommended in README). Output: `question_answer.json` (fact-grounded QA pairs incl. context, subject, attribute).
- `questions.md` — hand-reviewed sample of generated WH questions with groundedness flags (1/16 flagged ungrounded → generation quality is decent but needs a grounding filter).
- `dataset samples.json` — the hand-curated labeled sample file (299 rows).
- `test set.csv`, `sample submission.csv` — Phase-1 test (2,516 rows) and submission template.
- `data/`, `dataset/` gitignored (scraped corpora live there, not in git).

## 3. Data audit (2026-07-17)

### Shapes and balance
- **Samples**: 299 rows; labels 163 faithful / 136 hallucinated (near-balanced → macro F1 ≈ accuracy on this file). 2 rows have `context: null` (JSON None, not the string `[NULL]`) — **normalize None → `[NULL]` when loading**.
- **Test**: 2,516 rows; 1,155 closed-book (`[NULL]`), 1,361 grounded. All 2,516 prompts unique (no intra-test duplicates).
- Sample label × context: grounded 84 F / 48 H; closed-book 79 F / 88 H — closed-book skews slightly hallucinated.

### Task-type composition (regex heuristic on prompt)
- Test: idiom (ভাবার্থ/শাব্দিক অর্থ/বাগধারা) ≈ 212 rows (153 closed-book, 59 grounded); explicit translation ≈ 5; rest QA/other ≈ 2,299.
- Closed-book QA content observed: literature attribution, **math word problems (probability, digit puzzles) — require actual computation**, spelling/grammar MCQs (ক/খ/গ/ঘ answers), world + Bangladeshi geography, history (Mughal, Liberation War), **recent events (e.g., 2024 interim government — C2 band confirmed present)**.

### Sample↔test overlap (important)
- 188 test prompts appear verbatim in the sample file (of 299 sample rows).
- Only **5** exact (context, prompt, response) triples match → direct label transfer for those 5 (4×label-1, 1×label-0); 11 match on (prompt, response).
- So the overlap is *same question, different candidate response*: **104 test rows have a known-correct answer** from a label-1 sample row, **85 have a known-wrong answer** from a label-0 row. Usable as high-precision anchors: if test response ≈ known-correct answer → 1; if ≈ known-wrong answer → 0. Needs semantic (not exact) matching. 4 sample prompts have both labels (contrast pairs).
- Caveat: anchors are Phase-1-only leverage; must not be the backbone (Phase 2 is disjoint by design).

### Baseline signal probe (grounded rows, n=130)
Lexical grounding = fraction of Bengali tokens of `response_bn` appearing as substrings of `context`:
- Best threshold 0.9 → acc 0.869, **macro F1 0.853** on grounded sample rows.
- Failure modes: (a) **12 intrinsic hallucinations with cov ≥ 0.9** — right words, wrong relation/value (wrong year for রানওয়ে release, wrong glacier length, wrong principal) — lexical can't catch; (b) 5 faithful rows with cov < 0.9 — numbers spelled in words vs digits (আঠারশ' বত্রিশ = ১৮৩২), world knowledge answers not in context but true (সালাউদ্দিন কাদের চৌধুরী → বিএনপি… actually he was BNP MP — context may not contain party). → Need entailment-level checking + Bengali numeral/word-number normalization.

### Label-noise watch
- Sample row `ইংরেজি ভাষায় কম্পিটেন্ট শব্দের অর্থ কী?` → `অযোগ্য` is labeled **1** but competent = যোগ্য. Either intentional trap, transcription of "ইনকম্পিটেন্ট", or label noise. Keep a noise-tolerant eval mindset; don't chase 100% on the sample file.

## 4. Environment constraints (2026-07-17)

- Local machine: **no working NVIDIA driver**, no torch/transformers/sklearn; only pandas/numpy. Ollama has only tinyllama. → Local = data prep/analysis only; **all model training + inference on Kaggle GPUs** (which code-competition compliance requires anyway).
- Implication: notebooks must be written to run end-to-end on Kaggle; local repo holds data prep, corpus building, and analysis scripts.

## 5. Architecture decision (2026-07-17)

Two-lane detector, both lanes sharing one final calibrated decision layer:

**Lane A — grounded rows (context ≠ [NULL]):** entailment scoring of (context → question-conditioned response). Base: multilingual NLI cross-encoder (mDeBERTa-v3 / XLM-R fine-tuned; XNLI lacks Bengali but XLM-R/mDeBERTa pretraining covers it — verify zero-shot transfer, then fine-tune on our synthetic data). Literature anchors: SummaC (Laban+ TACL'22), AlignScore (Zha+ ACL'23), TrueTeacher (Gekhman+ EMNLP'23) — all support NLI-style faithfulness scoring; RAGTruth (Niu+ ACL'24) for span-level grounded hallucination taxonomy.

**Lane B — closed-book rows:** retrieve evidence, then reduce to Lane A. Retrieval index over Bengali Wikipedia + Banglapedia + idiom dictionary (+ Phase-2 sources), embedded with a multilingual embedder (e.g., BGE-M3 — strong Bengali coverage, runs in kernel), FAISS/np dot-product index shipped as a Kaggle dataset. For math/MCQ/reasoning items where retrieval is useless: LLM-judge lane (Qwen-2.5-7B/14B-Instruct in-kernel, structured verdict prompt, self-consistency ≥3 samples on low-confidence only, to respect the kernel budget at 5k rows).

**Training data:** the existing fact-extraction → QA pipeline becomes the **synthetic trainset generator**: for each extracted (context, question, answer) emit a faithful pair and hallucinated variants (entity swap from same attribute class, date/number perturbation, cross-article entity confusion — mirrors the C1 failure modes described in the brief). Train the NLI head on this + the 299 sample rows (sample rows as dev, k-fold).

**Anchors (Phase-1 only):** semantic match of test responses against known-correct/known-wrong sample answers for the 188 overlapping prompts; override model predictions only at high similarity. Kept as a separate, clearly-flagged module so Phase 2 can drop it.

**Efficiency budget:** target ≤ 4s/row worst case at 5k rows (~5.5h) — embedder + NLI are milliseconds; LLM-judge reserved for the closed-book/hard slice; batch everything.

## 6. Open questions (pending organizer ruling)
1. "Kernel budget" = standard 12h notebook limit, or stricter?
2. May frozen per-record Phase-1 prediction artifacts be used for reproducibility, or must all predictions come from reusable inference logic? (Affects whether the anchor module is even legal — build it toggleable.)

## 7. Baseline v0 (2026-07-17)

Built `bn_num_norm.py` (Bengali digit + spelled-out-number normalizer; unit-tested, incl. আঠারশ' বত্রিশ → 1832, দুই লক্ষ তেরো হাজার দুই শত → 213200) and `baseline_submit.py` → `submission_baseline.csv`.

Logic: anchors (sample-answer match for the 188 overlapping prompts) → grounded lexical coverage (threshold 0.9, numeral-normalized) → closed-book default 0.

Dev results (299 samples, anchors disabled there — circular otherwise):
- Overall: acc 0.686, **macro F1 0.679**
- Grounded (n=130): acc 0.892, **macro F1 0.877** (numeral normalizer: 0.853 → 0.877)
- Closed-book (n=169): macro F1 0.345 — all-0 default; this lane is where all future gains live (RAG + LLM judge).

Test breakdown: 1,312 rows via coverage, 1,107 closed-book default, 97 anchored (13 match-gold→1, 4 match-known-wrong→0, 80 far-from-gold→0). Predicted label dist {0: 1732, 1: 784}. Format validated against the template. Risk noted: the far-from-gold→0 rule (80 rows) can't be dev-validated; token-Jaccard may miss paraphrase-correct answers.

## 8. Next steps
- [ ] Build Bengali Wikipedia + idiom-dictionary corpus and embedding index (local prep OK, CPU embedder or Kaggle GPU run; store under `data/`).
- [ ] Scale fact extraction + perturbation → synthetic train set (target ≥ 20k pairs, balanced, with hard negatives).
- [ ] Kaggle notebook 1: fine-tune multilingual NLI verifier on synthetic + evaluate k-fold on the 299 sample rows (report macro F1 per band: grounded/closed-book, idiom/QA/math).
- [ ] Kaggle notebook 2: end-to-end inference (retrieval → verifier → LLM-judge fallback → anchors toggle) producing `submission.csv`.
- [ ] Bengali numeral/word-number normalizer (আঠারশ' বত্রিশ ↔ ১৮৩২ ↔ 1832) as a shared util — needed by both lanes.
- [ ] Decide LLM-judge model by measuring in-kernel throughput (Qwen2.5-7B vs 14B AWQ under vLLM).
