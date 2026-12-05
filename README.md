# SupportSense

An open-source AI assistant for customer support teams. It sorts incoming tickets, drafts answers that cite their source, removes personal data before any model sees it, suggests a next best action, and tests itself so that a change that makes answers worse is blocked.

Any product can be plugged in through one YAML file in `configs/domains/`.

> **Status:** scaffold. Config loading, PII redaction, the audit log, routing rules, the pipeline and the CI gate are in place. Triage, RAG and next-best-action are stubs filled in over the build plan.

## How a ticket flows

```text
ticket -> Presidio redaction -> triage -> router -> RAG answer with citations
                                            |             |
                                            |      low retrieval score
                                            v             v
                                         human agent <----+
every step -> audit log
```

1. **Redact.** Names, emails, phone and card numbers are replaced with typed placeholders.
2. **Triage.** Category, sentiment and an escalation-risk proxy.
3. **Route.** High escalation proxy, low triage confidence or an always-human category goes to a person.
4. **Answer.** Hybrid retrieval over the product's docs; a weak retrieval score also goes to a person.
5. **Audit.** Every step is logged to JSONL, with redacted text only.

## Quick start

```bash
uv sync --extra dev
uv run pytest -m "not presidio"
```

Everything (privacy layer, baseline, LLM labeling). Copy `.env.example` to `.env` and add a Groq key for labeling:

```bash
uv sync --extra dev --extra triage --extra privacy --extra llm
uv run pytest
```

## Layout

```text
configs/domains/     one YAML per product: categories, docs, routing rules, actions
data/                loaders, LLM labeling, gold set, synthetic test sets
supportsense/
  config.py          domain config loading and validation
  privacy/           Presidio redaction, audit log
  triage/            baseline + DeBERTa
  rag/               indexing, hybrid retrieval, cited answers
  nba/               contextual bandit + off-policy evaluation
  routing.py         handoff rules
  pipeline.py        ticket -> redact -> triage -> route -> answer or human
evals/               thresholds, gate, golden set, rubric
.github/workflows/   eval-cpu (every PR), eval-llm (RAG PRs, nightly, full-eval label)
```

## Honest caveats

- **Training data is synthetic retail.** The Bitext dataset is machine-generated and templated. In-domain F1 is near the ceiling and is reported as a sanity check only; the headline is cross-domain F1.
- **Test domains are synthetic.** `backup_saas` and `payments_app` tickets are generated, never trained on, and marked `synthetic: true` in their configs.
- **Escalation is a proxy.** It is learned from wording (anger, urgency, threats to cancel), not from real complaint outcomes.
- **Labels are LLM-made, checked by hand.** 195 test-split tickets were hand-labeled blind. Claude Haiku 5.5 agrees at kappa 0.79 (sentiment) and 0.90 (escalation proxy); the sentiment rule was set from those rows, so that number is in-sample.
- **Separate models per job.** The models that generate test tickets, label data, draft answers and judge answers are listed below, across three model families.

| Job | Model |
| --- | --- |
| Generate synthetic tickets | `qwen/qwen3.8-27b` via Groq, reasoning off (family B) |
| Label sentiment and escalation proxy | Claude Haiku 5.5, medium effort (family C); about $0.85 for all 24.6k tickets |
| Draft answers | Qwen, 3–4B local or `qwen/qwen3.8-27b` via Groq (family B) |
| Judge answers | `openai/gpt-oss-120b` via Groq (family A) |

## Results

Measured so far (Dec 5, 2026). Cross-domain numbers, the headline, come once the synthetic test sets are generated.

| What | Model | Score | Notes |
| --- | --- | --- | --- |
| Category, Bitext val | TF-IDF + logistic regression | macro-F1 0.999 | Sanity check only: Bitext is templated |
| Sentiment vs hand labels | TF-IDF + logistic regression | macro-F1 0.869 | 195 blind hand-labeled test tickets |
| Escalation proxy vs hand labels | TF-IDF + logistic regression | recall 0.833, precision 1.0 | Only 18 positives in the gold set |
| PII redaction, seeded set | Presidio + phone-shape recognizer | recall 0.995 | Names 0.986; emails, phones, cards 1.0 |
| LLM labels vs hand labels | Claude Haiku 5.5 | kappa 0.79 sentiment, 0.90 escalation | Sentiment rule set from these rows (in-sample) |

The CI gate fails a change that drops below these levels; thresholds live in `evals/thresholds.yaml`.
