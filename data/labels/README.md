# LLM labels for Bitext

`bitext_labels.jsonl`: one row per Bitext ticket (all 24,635 after dedupe), with `sentiment` (negative | neutral | positive) and `escalation` (0 | 1, an escalation-risk **proxy** from wording only).

| Field | Value |
| --- | --- |
| Labeling model | Claude Haiku 5.5 (`claude-haiku-5-5`), effort `medium`, structured JSON output |
| Prompt | `v4` in `supportsense/data/label_llm.py`; rules in `data/gold/README.md` |
| Labeled | Dec 5, 2026; 974 requests, 1.42M input + 1.22M output tokens, about $0.75 |
| Distribution | 76.1% neutral, 23.9% negative, 0% positive; escalation 313 rows (1.27%) |

**Checks**
- Against 195 blind hand labels (`data/gold/`): sentiment kappa 0.788, escalation kappa 0.901 (15 of 18 caught, no false alarms). The sentiment rule was set from those rows, so the sentiment number is in-sample.
- Against gpt-oss-120b (same prompt) on 2,345 overlapping rows: sentiment kappa 0.865, escalation kappa 0.956.

Bitext contains no positive messages, so the sentiment heads never learn `positive`.

Source data: Bitext customer-support dataset, CDLA-Sharing-1.0; these labels are shared under the same license.
