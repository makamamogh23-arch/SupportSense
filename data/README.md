# data/

Data files only; all of them are git-ignored. Loader code lives in `supportsense/data/`.

| Item | Weekend | Status |
| --- | --- | --- |
| `supportsense/data/bitext.py` | 1 | Done. Downloads Bitext, checks categories against `configs/domains/retail_bitext.yaml`, turns `{{Order Number}}` slots into `<ORDER_NUMBER>` tokens, drops exact duplicates, splits 80/10/10 stratified by intent (seed 42). Cached to `data/generated/bitext_{train,val,test}.parquet` |
| `label_llm.py` | 1 | Next. LLM-label sentiment and the escalation-risk proxy |
| `gold/` | 1 | ~300 hand-checked rows; report agreement with LLM labels |
| `synthetic.py` | 2 | Generate held-out tickets for `backup_saas` and `payments_app` (model family A) |

Bitext facts measured on load: 26,872 rows, 11 categories, 27 intents; 2,237 exact duplicates dropped, leaving 24,635 (19,707 train / 2,464 val / 2,464 test).

Everything synthetic is marked synthetic here and in the README.
