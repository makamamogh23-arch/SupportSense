# Gold set: hand labels for sentiment and the escalation-risk proxy

`gold_sheet.csv` has 300 tickets from the Bitext **test** split. Fill in `sentiment` and `escalation` for every row; use `notes` for anything unclear. The sheet deliberately hides the LLM's labels and which sample each row came from, so your labels stay independent.

**Label by hand, without an AI tool.** This set is the human check on the LLM labels and the eval set for the sentiment and escalation heads; labels from another model would only measure one model against another. Partial labeling is fine: only filled rows are used, so label the rows in order and stop when you need to.

Open it in Numbers, Excel or Google Sheets, then export back to CSV with the same name and columns.

## Rules

**sentiment**: the customer's emotional tone.

| Value | When |
| --- | --- |
| `negative` | frustrated, angry, upset, disappointed, worried, sarcastic, or any swearing |
| `neutral` | plain request or question with no clear emotion |
| `positive` | thankful, pleased, friendly enthusiasm |

Politeness alone ("please", "could you") is `neutral`. A complaint, claim or reclamation, or a report that something is broken, failed or wrong, is `negative` even when worded calmly ("help me file a complaint", "I can't log in"). A plain question or request with no problem in it is `neutral` ("how do I change my address", "I want to cancel order X").

**escalation**: `1` if the *wording* shows a real risk of the ticket turning into a formal complaint, otherwise `0`. The topic alone never makes it `1`: complaints, refunds, money, feedback, problem reports and asking for a human are handled by routing rules on category, not by this label. Mark `1` only if at least one is present:

- strong profanity (e.g. the f-word) or insults aimed at the company or staff
- explicit anger ("I am furious", "this is unacceptable", "worst service")
- a threat to cancel, leave, dispute a charge, post a public review, or take legal action
- a demand for a manager or supervisor
- the customer says the problem keeps happening or they already tried and failed ("I can't do X" alone does not count)

Mild swear words alone ("damn", "goddamn", "bloody", "hell") are `0`, but make sentiment `negative`. A plain request to cancel, get a refund or file a complaint is `0` unless one of the above is also present.

If you disagree with a rule while labeling, label what you think is right and write why in `notes`. Disagreements with the rules are how the labeling prompt gets fixed.

Placeholders like `<ORDER_NUMBER>` or `<PERSON>` stand for redacted details; ignore them.

## After labeling

```bash
uv run python -m evals.label_agreement
```

Prints accuracy and Cohen's kappa per field and per sample, and every disagreement.

Bitext data is licensed CDLA-Sharing-1.0; these rows and labels are shared under the same license.
