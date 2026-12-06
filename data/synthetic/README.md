# Synthetic held-out test sets (never trained on)

| File | Product | Tickets | Mix (sentiment / escalation) |
| --- | --- | --- | --- |
| `backup_saas.jsonl` | Cloud backup service | 1,091 | 544 neutral, 382 negative, 110 negative + escalation, 55 positive |
| `payments_app.jsonl` | Mobile payments app | 1,088 | 540 neutral, 383 negative, 110 negative + escalation, 55 positive |

**Synthetic: every ticket here was written by an LLM.** `qwen/qwen3.8-27b` on Groq (reasoning off, prompt `gen-v2` in `supportsense/data/synthetic.py`), Dec 5-6, 2026. Each ticket was generated to order: 100 per Bitext category, with the category's product-specific meaning from `configs/domains/<domain>.yaml`, a target sentiment and escalation, and one of 11 writing styles. Those targets are the labels (`category`, `sentiment`, `escalation`); they are **intended** labels. A blind human spot-read of 100 tickets (`spot_read/`) agreed on category 77% (83% counting two-category answers), sentiment 87% and escalation 95%.

Exact duplicates were dropped (9 and 12). Personal details the generator invented were removed with Presidio (`pii_redacted` lists the entity types; 92 and 89 tickets). Qwen is not the model that labeled the training data (Claude Haiku), so the test labels are independent of the training labels.

Median ticket length is 26-27 words, against 9 in Bitext.
