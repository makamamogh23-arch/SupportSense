# SupportSense — Project Brief

Dec 5, 2026 · @Dharm

## Overview

SupportSense is an open-source AI assistant for customer support teams that sorts incoming tickets, drafts cited answers, protects customer data and suggests the next best action. Any company's product can be plugged in through one settings file.

**In plain words:** a customer writes in with a problem. SupportSense decides what kind of problem it is and how upset the customer is, looks up the answer in the product's help docs, and drafts a reply that cites its source. When it is unsure, it hands the ticket to a human agent instead of guessing. It removes personal details before the AI sees anything, logs every decision, and tests itself so a change that makes answers worse is blocked.

**One-line pitch:** a domain-agnostic support copilot with a fine-tuned triage model, cited RAG answers, PII protection, a next-best-action bandit and a CI evaluation gate, built on free resources plus about $1 of API spend for labeling.

**Scope:** 4 weekends, about $1 of API spend (Claude Haiku labeling; everything else free), public GitHub repo under makamamogh23-arch.

## Why build it

The project fills five gaps that keep coming up in recent AI Engineer and Data Scientist postings, and it has a public repo, which work projects like ClearSight cannot have.

| Gap in current portfolio | How SupportSense closes it |
| --- | --- |
| Classic NLP: text classification, sentiment, generation | Triage model for category, sentiment and an escalation-risk proxy; drafted replies |
| Training a model in PyTorch | DeBERTa fine-tuned in PyTorch against a TF-IDF + logistic regression baseline |
| Chatbots / virtual assistants with public code | Cited RAG assistant with human handoff |
| Ethical AI and data privacy | Presidio PII redaction and an audit log of every decision |
| Reinforcement learning | Offline contextual bandit for next-best-action |

**Where to reuse it:** which part leads depends on the role.

| Role type | Lead with |
| --- | --- |
| AI Engineer / chatbot roles (e.g. Commvault, Mercury) | Assistant, RAG and human handoff |
| Data Scientist roles asking for NLP and PyTorch (e.g. PhonePe) | Fine-tuned DeBERTa vs. baseline and the domain-shift result |
| Trust & risk roles (e.g. eBay) | Sentiment and escalation-risk proxy scoring, complaint KPIs (framed as a proxy, not real complaint outcomes) |
| Agent platform roles (e.g. Supabase, BlackRock) | Eval harness, LLM-judge rubric, CI gate, audit log |
| Customer experience / martech roles | Next-best-action bandit, linked to uplift modeling |

## What it does

SupportSense has four working parts and one self-testing layer. All product-specific details live in a YAML domain config.

1. **Triage model.** Reads each ticket and predicts its category, the customer's sentiment and an escalation-risk score. Urgent tickets go to the front of the queue. The escalation score is a proxy learned from the ticket's wording (anger, urgency, threats to cancel or complain), because no public dataset records which tickets really escalated.
2. **Answer assistant.** Searches the product's help docs with hybrid retrieval and drafts a reply that cites the page it used. Below a confidence threshold, or for high-risk tickets, it hands the ticket to a human instead of answering.
3. **Privacy layer.** Removes names, emails, phone numbers and card numbers with Presidio before any model sees the text. Every prediction, retrieval and handoff is written to an audit log.
4. **Next-best-action.** An offline contextual bandit picks the action most likely to resolve the case, such as a guide link, a callback or an offer. It is evaluated with off-policy methods on logged data.
5. **Self-testing.** A golden test set, behavioral assertions and an LLM judge with a written rubric score every change. A GitHub Actions check blocks a merge when scores fall below thresholds.

**Domain config:** one YAML file per product holds the ticket categories, the docs to index and the escalation rules. Switching products means swapping the file, not the code.

## Architecture

```text
                    configs/domains/<product>.yaml
             (categories · docs to index · escalation rules)
                                 │
                                 ▼
ticket ──► Presidio redaction ──► Triage model ──► Router
                 │              (category,          │
                 │               sentiment,         ├── confident + low risk ──► RAG answerer ──► cited draft reply
                 │               escalation proxy)  │                               │
                 │                                  │                     low retrieval confidence
                 │                                  │                               ▼
                 │                                  └── high risk ──────────► Human agent
                 │
                 │               Next-best-action bandit (runs alongside: guide link, callback, offer)
                 ▼
            Audit log  ◄── every redaction, prediction, retrieval, route and handoff
```

Every ticket is redacted before any model reads it. Triage then decides whether the AI may answer or a person must. The next-best-action bandit runs alongside, and the domain config supplies the categories, docs and escalation rules.

## Data and free resources

Everything runs on free tools, a Mac and Kaggle's free GPU quota, except LLM labeling, which costs about $1 on Claude Haiku 5.5. The only real gap is that no public dataset of real SaaS support tickets exists, so the test sets are partly synthetic and labeled as such.

| Need | Resource | Notes |
| --- | --- | --- |
| Training tickets | [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | \~27K utterances, 27 intents in 10–11 categories; retail scenarios; CDLA-Sharing license |
| Sentiment and escalation labels | LLM-assisted labels + \~300 hand-checked gold rows | Bitext has no sentiment or escalation column; escalation is labeled from wording only and called a proxy everywhere; report agreement between LLM labels and the gold set |
| Cross-domain test sets | \~1–2K synthetic tickets for 2 domains (e.g. backup SaaS, payments app) | Held out, never trained on; marked synthetic in the README |
| Help docs for RAG | Docs of 2 open-source SaaS products with permissive licenses | Check each license and robots.txt; index a few hundred pages |
| GPU for fine-tuning | [Kaggle notebooks](https://www.kaggle.com/docs/efficient-gpu-usage) | About 30 GPU hours a week on P100 or 2x T4; DeBERTa-base on 27K short texts fits in one session |
| LLM for answers and judging | Groq free tier: `openai/gpt-oss-120b` (family A); a 3–4B Qwen model on Ollama locally, or `qwen/qwen3.8-27b` on Groq (family B) | Checked Dec 5, 2026: Groq offers gpt-oss and Qwen chat models, no Llama. Free tier is 1,000 requests/day, 8,000 tokens/minute and 200,000 tokens/day per model; Qwen is also held to 1,000 output tokens/minute, so it runs with reasoning off. The Mac has 8 GB RAM, so local models must stay at 3–4B. No employer accounts |
| LLM for labeling | Claude Haiku 5.5 (`claude-haiku-5-5`), medium effort, paid API | Groq's 200k tokens/day would take about 10 days for 24.6k tickets. Haiku labels them in about an hour for roughly $0.85 at $0.10 / $0.50 per million input / output tokens. On the 195 hand-labeled rows it matched gpt-oss-120b on escalation (kappa 0.90) and came close on sentiment (0.79 vs 0.82); gpt-oss-20b failed (escalation kappa 0.10) |
| Embeddings and vector store | bge-small + Qdrant (local) | Same stack as the Clinical Trial Co-Pilot |
| PII redaction | Microsoft Presidio | Open source, runs locally |
| Bandit data and estimators | [Open Bandit Pipeline (obp)](https://github.com/st-tech/zr-obp) | Small sample: 10,000 records per campaign/policy pair. Use the dataset only, not the obp library: every obp release pins torch<2 and cannot share an environment with DeBERTa. IPW, doubly robust estimators and a synthetic support-action generator are written in-house (\~100 lines of numpy) |
| Demo | Streamlit on Hugging Face Spaces, or a recorded demo | Free CPU tier |

## Evaluation

Each component reports one headline number against a baseline. The domain-shift result is the main finding to lead with.

Bitext utterances are templated, so both DeBERTa and the TF-IDF baseline are expected to score near the ceiling (around 0.95+ macro-F1) on its own test split. That number is reported as a sanity check, not a result. The headline triage numbers are cross-domain category F1 and escalation-proxy recall, where the gap between the two models should actually show.

| Component | Metric | Compared against |
| --- | --- | --- |
| Triage: category | Headline: macro-F1 on each synthetic domain. Sanity check: macro-F1 on the Bitext test split | TF-IDF + logistic regression |
| Triage: sentiment and escalation proxy | Macro-F1, and recall on escalation-proxy cases, vs. gold labels | Same baseline; LLM zero-shot |
| Domain shift | F1 drop from Bitext to each new domain, then recovery with 50–100 labeled examples | Model with no adaptation |
| Answer assistant | Ragas faithfulness, answer relevancy, context recall; citation accuracy | Dense-only retrieval |
| Human handoff | Share of wrong answers caught by the handoff rule; share of tickets handed off | No handoff |
| Privacy layer | PII recall on a seeded test set (planted names, emails, numbers) | None; target is near-total recall |
| Next-best-action | Estimated policy value via IPW and doubly robust estimators | Random and logged policies |
| System | p95 latency and cost per ticket | None; reported as-is |

Target numbers are set after the first baseline run. Every metric gets a pass threshold that the CI gate enforces.

**Keeping the evals honest.** If one LLM writes the synthetic tickets, labels the training data and judges the answers, the evals partly grade themselves. Each job uses a separate model, and three model families are involved:

| Job | Model |
| --- | --- |
| Generate synthetic test tickets | Family B: `qwen/qwen3.8-27b` (Groq), reasoning off. Not Claude, which made the training labels; gpt-oss-120b's daily quota was spent on labeling |
| Label sentiment and escalation proxy | Family C: Claude Haiku 5.5, medium effort, checked against the hand-labeled gold set |
| Draft answers | Family B: Qwen (3–4B local, or `qwen/qwen3.8-27b` on Groq) |
| Judge answers (LLM-judge rubric, Ragas) | Family A: `openai/gpt-oss-120b`, never the family that drafted the answer |

The README names every model used for each job.

**How the CI gate runs.** GitHub Actions runners have no GPU and cannot run a local 7B model fast enough. The gate is split in two:

| Check | When it runs | How |
| --- | --- | --- |
| Triage F1 on cached test sets, PII recall, behavioral assertions | Every PR | CPU only, no LLM; DeBERTa inference on a few hundred tickets |
| LLM judge and Ragas on a small golden set (\~50 tickets) | Every PR that touches `rag/`, prompts or the domain config | Free API tier (e.g. Groq), key stored as a repo secret |
| Full LLM judge and Ragas run | Nightly, or on a `full-eval` PR label | Same API; results committed as a report |

If the free API tier is down or rate-limited, the LLM step reports "skipped" rather than passing, and the PR needs a manual re-run before merge.

## Build plan

Four weekends, each ending with something that runs and is pushed to GitHub.

1. **Weekend 1: data and triage model**
   - Set up the repo, the YAML domain config and the Presidio redaction step.
   - Load Bitext, LLM-label sentiment and the escalation proxy, hand-check \~300 rows.
   - Train the TF-IDF + logistic regression baseline, then fine-tune DeBERTa on Kaggle.
2. **Weekend 2: domain shift and answer assistant**
   - Generate the two synthetic domain test sets (model family A, per the model table in Evaluation), spot-read 100, and measure the domain-shift drop and recovery.
   - Index two docs sets with bge-small, BM25 and Qdrant.
   - Build the RAG answerer with citations and the confidence-based human handoff.
   - Wire triage → router → assistant or human, with the audit log on every step.
3. **Weekend 3: evaluation and CI gate**
   - Write the golden set, behavioral assertions and the LLM-judge rubric.
   - Run Ragas and the PII recall test; set pass thresholds.
   - Add the GitHub Actions checks: CPU-only checks on every PR, the API-backed LLM judge on a \~50-ticket golden set for RAG changes, and a nightly full run.
4. **Weekend 4: bandit, demo and write-up**
   - Build the offline contextual bandit with obp and evaluate it with IPW and doubly robust estimators.
   - Build the Streamlit demo and record a 2-minute walkthrough.
   - Write the README: architecture, results table, domain-shift finding, limitations.

## Repo structure

One Python package with a folder per component, so each part can be shown on its own in an interview.

```text
supportsense/
├── configs/domains/        # one YAML per product: categories, docs, escalation rules
├── data/                   # loaders, LLM labeling, gold set, synthetic test sets
├── supportsense/
│   ├── privacy/            # Presidio redaction, audit log
│   ├── triage/             # baseline + DeBERTa training and inference
│   ├── rag/                # indexing, hybrid retrieval, cited answers, handoff
│   ├── nba/                # contextual bandit + off-policy evaluation
│   └── pipeline.py         # ticket → redact → triage → route → answer or human
├── evals/                  # golden set, assertions, judge rubric, thresholds
├── notebooks/              # Kaggle fine-tuning, analysis
├── app/                    # Streamlit demo
├── .github/workflows/      # CI eval gate
└── README.md
```

## Risks and honest caveats

The biggest risk is overclaiming realism. The README states plainly what is synthetic and what is not.

| Risk | Mitigation |
| --- | --- |
| Bitext is synthetic retail data, not real SaaS tickets | Frame it as the training domain; make domain shift the headline finding |
| Bitext is templated, so in-domain F1 sits near the ceiling and the DeBERTa vs. baseline gap may vanish | Report in-domain F1 as a sanity check only; lead with cross-domain F1 and escalation-proxy recall |
| LLM-made sentiment labels may be noisy | Hand-checked gold set, labeled blind; report agreement before training on them. Pilot showed low reasoning effort labeled the same wording inconsistently, so labeling uses medium |
| Bitext has little emotional range: a pilot of 200 rows was 94% neutral, 0% positive and 2.5% escalation, mostly driven by profanity | Report it; the gold set over-samples emotional rows (100 of 300) and reports agreement per sample; expect sentiment and escalation to be the hardest part of the domain shift |
| Escalation labels come from wording, not real outcomes | Call it an escalation-risk proxy in the code, README and resume; never claim it predicts real complaints |
| One LLM generating, labeling and judging grades its own work | Separate models per job across three model families; README lists them |
| Qwen both writes the synthetic test tickets and drafts answers | Triage results are unaffected: test labels come from the generation request, and the training labels come from Claude. For RAG, answers are judged by gpt-oss, not Qwen; note the overlap when reporting RAG results |
| CI runners cannot run a local 7B model | CPU-only checks on every PR; LLM judge via free API on a small golden set; full run nightly |
| Synthetic test tickets may be too easy or repetitive | Vary prompts and personas; dedupe; spot-read 100 before use |
| Bandit data is from fashion e-commerce, not support | Present it as off-policy evaluation of next-best-action; add obp synthetic support actions |
| Docs licenses or scraping limits | Use permissive-license docs only; respect robots.txt; small crawl |
| Mac has 8 GB RAM, too little for a 7B model | Local models stay at 3–4B; labeling, generation and judging use the Groq free tier; latency reported either way |
| Groq's model list or free limits change | Labels store model ID, prompt version and date; the labeling job resumes after a limit; labeling moved to Claude Haiku after Groq's 200k tokens/day cap proved too slow |
| Scope creep past 4 weekends | Synthetic domains moved to Weekend 2 to lighten Weekend 1; Weekend 4 bandit is optional; ship weekends 1–3 first |

## Resume bullets and talking points

Fill the brackets with real results after the build, then add the bullets to the Experience List. Nothing goes on a resume before it is measured.

**Draft bullets**

- Built SupportSense, an open-source customer-support copilot: fine-tuned DeBERTa (PyTorch) triage for category, sentiment and an escalation-risk proxy, reaching \[X\] macro-F1 on unseen product domains vs. \[Y\] for a TF-IDF baseline.
- Measured domain shift across \[2\] product domains: F1 fell \[X\] points on unseen domains and recovered \[Y\] points with \[N\] labeled examples.
- Built a cited RAG assistant with confidence-based human handoff (Ragas faithfulness \[X\]) and Presidio PII redaction with an audit log of every decision.
- Added a CI evaluation gate (golden set, behavioral assertions, LLM-judge rubric) that blocks regressions, and an offline contextual bandit for next-best-action evaluated with doubly robust estimators.

**Interview talking points**

- Why a fine-tuned small model for triage instead of an LLM: cost, latency and a measurable baseline.
- How the handoff threshold was chosen: the trade-off between wrong answers and agent workload.
- What broke under domain shift, and what fixed it.
- Why PII is removed before the model, not after.

## Sources

- [Bitext customer-support dataset on Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [Open Bandit Pipeline (obp) on GitHub](https://github.com/st-tech/zr-obp)
- [Kaggle: efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)
