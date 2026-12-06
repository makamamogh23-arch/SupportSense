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

Measured so far (Dec 5-6, 2026).

| What | Model | Score | Notes |
| --- | --- | --- | --- |
| Category, Bitext val | TF-IDF + logistic regression | macro-F1 0.999 | Sanity check only: Bitext is templated |
| Sentiment vs hand labels | TF-IDF + logistic regression | macro-F1 0.869 | 195 blind hand-labeled test tickets |
| Escalation proxy vs hand labels | TF-IDF + logistic regression | recall 0.833, precision 1.0 | Only 18 positives in the gold set |
| PII redaction, seeded set | Presidio + phone-shape recognizer | recall 0.995 | Names 0.986; emails, phones, cards 1.0 |
| LLM labels vs hand labels | Claude Haiku 5.5 | kappa 0.79 sentiment, 0.90 escalation | Sentiment rule set from these rows (in-sample) |

The CI gate fails a change that drops below these levels; thresholds live in `evals/thresholds.yaml`.

### Domain shift (headline)

Models trained on Bitext only, scored on synthetic tickets for two products they never saw (`data/synthetic/`). Test labels are generation targets, checked by a blind human spot-read (below).

Both models trained on Bitext only. Bitext columns: category on the val split; sentiment and escalation against the 195 hand-labeled gold tickets.

| Metric | Model | Bitext | Backup SaaS | Payments app |
| --- | --- | --- | --- | --- |
| Category macro-F1 | TF-IDF baseline | 0.999 | 0.623 | 0.531 |
| | DeBERTa-v3-base | 0.998 | 0.611 | 0.578 |
| Sentiment macro-F1 | TF-IDF baseline | 0.869 | 0.413 | 0.438 |
| | DeBERTa-v3-base | 0.893 | 0.597 | 0.603 |
| Escalation recall | TF-IDF baseline | 0.833 | 0.000 | 0.000 |
| | DeBERTa-v3-base | 0.944 | 0.382 | 0.391 |
| Escalation precision | DeBERTa-v3-base | 1.000 | 0.737 | 0.606 |

- **Category does not transfer for either model** (about -38 and -40 points). Truncation is not the cause: reading 128 instead of 64 tokens changes nothing. Each product words its categories differently from Bitext's retail tickets.
- **Pretraining helps sentiment and escalation.** Every escalation in Bitext comes from profanity; the synthetic ones are threats, manager demands and repeated failures. TF-IDF never flags one (highest score on a true escalation: 0.11). DeBERTa catches about 38%, but would still route most of these customers to the AI instead of a person.
- DeBERTa was fine-tuned on Kaggle (T4, 3 epochs, `notebooks/finetune_deberta.ipynb`).

### How good are the synthetic labels? (human spot-read)

One person labeled 100 synthetic tickets (50 per product) blind, without seeing the intended labels; 99 were labeled.

| Agreement with intended label | All | Backup SaaS | Payments app |
| --- | --- | --- | --- |
| Category (exact) | 0.77 | 0.78 | 0.76 |
| Category (intended one among two listed) | 0.83 | 0.86 | 0.80 |
| Sentiment | 0.87 (kappa 0.77) | 0.88 | 0.86 |
| Escalation | 0.95 (kappa 0.88) | 0.96 | 0.94 |

- **Escalation labels are reliable.** Every intended escalation was confirmed. The 5 disagreements are tickets the person marked as escalation that the rules do not count, mostly plain requests for a human.
- **Category labels are noisier,** for two reasons: mixed tickets (a lost drive that is also a complaint), and 4 tickets with no topic at all ("your service is trash, I'm cancelling"). The 11 Bitext categories also have no slot for "the product is not working", which a SaaS product needs.
- **The shift is real, not label noise.** On the same 99 tickets the person reaches 0.79 category accuracy against the intended labels; TF-IDF and DeBERTa both reach 0.56. Read the cross-domain category F1 against a human ceiling of roughly 0.8, not 1.0.

### Escalation cues: a rule-based safety net

Because neither model learns non-profane escalations from Bitext, the router also sends a ticket to a person when a rule-based cue fires (`supportsense/triage/escalation_rules.py`): strong profanity or insults, explicit anger, threats (cancel, dispute, legal, public review), manager demands, and repeated failures. The rules were written from the label rules in `data/gold/README.md` and scored once afterwards; they leave out mild swearing, plain cancel or refund requests, and "I can't do X".

| Escalation recall (precision) | Hand gold | Backup SaaS | Payments app |
| --- | --- | --- | --- |
| TF-IDF | 0.833 (1.00) | 0.000 | 0.000 |
| TF-IDF + cues | 0.833 (1.00) | 0.927 (0.89) | 0.927 (0.88) |
| DeBERTa | 0.944 (1.00) | 0.382 (0.74) | 0.391 (0.61) |
| DeBERTa + cues | 0.944 (1.00) | 0.945 (0.80) | 0.964 (0.72) |

On Bitext val the cues alone reach recall 0.917 at precision 1.0. **Upper bound:** the synthetic escalations were generated from the same trigger list the cues encode, so they show the triggers more literally than real customers would; expect lower recall on real tickets.

### Behavioral assertions

`evals/assertions.py` runs 9 fixed checks on the real pipeline (Presidio, triage, routing, audit log) on every PR, and CI requires all of them to pass: PII never reaches a model or the audit log; clear escalations, always-human categories and weak retrieval go to a person; every step is audited; calm tickets trigger no cue; politeness and swapped personal details do not change the outcome; adding a manager demand moves a ticket to a person.

### Recovery with a few labeled target tickets

Each model is adapted with N labeled tickets from the new product and scored on the same ~990 held-out tickets (same 100-ticket pool for both models). TF-IDF is retrained with the target tickets weighted 10x; DeBERTa continues from its Bitext model for 2 epochs on the target tickets repeated 10x plus 2,000 Bitext tickets. Means over 5 draws (TF-IDF) or 3 draws (DeBERTa); N = 100 uses the whole pool.

| N | Model | Backup SaaS: category / sentiment / escalation recall | Payments app: category / sentiment / escalation recall |
| --- | --- | --- | --- |
| 0 | TF-IDF | 0.625 / 0.418 / 0.00 | 0.527 / 0.438 / 0.00 |
| | DeBERTa | 0.609 / 0.599 / 0.38 | 0.578 / 0.603 / 0.40 |
| 25 | TF-IDF | 0.703 / 0.509 / 0.33 | 0.618 / 0.545 / 0.39 |
| | DeBERTa | 0.691 / 0.614 / 0.85 | 0.662 / 0.605 / 0.84 |
| 50 | TF-IDF | 0.746 / 0.545 / 0.71 | 0.646 / 0.589 / 0.66 |
| | DeBERTa | 0.742 / 0.617 / 0.87 | 0.676 / 0.610 / 0.91 |
| 100 | TF-IDF | 0.827 / 0.651 / 0.76 | 0.736 / 0.714 / 0.76 |
| | DeBERTa | 0.809 / 0.624 / 0.86 | 0.743 / 0.611 / 0.92 |

- **Escalation:** DeBERTa needs 25 target tickets to reach about 0.85 recall; TF-IDF reaches 0.76 at 100.
- **Category:** both recover about the same; the transformer does not help here.
- **Sentiment:** DeBERTa starts higher but barely improves; TF-IDF passes it at N = 100. DeBERTa adds the `positive` class from scratch (Bitext has none) with about 5 examples per 100 tickets, 2 epochs and a low learning rate.

Reproduce with `uv run python -m evals.domain_shift` (TF-IDF) and `notebooks/recovery_deberta.ipynb` on Kaggle (DeBERTa).
