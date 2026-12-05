# data/

Loaders and labeling code live here; raw and generated data files are git-ignored.

| File (planned) | Weekend | What |
| --- | --- | --- |
| `bitext.py` | 1 | Load Bitext from Hugging Face, check categories match `configs/domains/retail_bitext.yaml` |
| `label_llm.py` | 1 | LLM-label sentiment and the escalation-risk proxy |
| `gold/` | 1 | ~300 hand-checked rows; report agreement with LLM labels |
| `synthetic.py` | 2 | Generate held-out tickets for `backup_saas` and `payments_app` (model family A) |

Everything synthetic is marked synthetic here and in the README.
