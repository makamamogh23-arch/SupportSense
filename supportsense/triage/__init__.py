"""Triage: category, sentiment and escalation-risk proxy.

Weekend 1:
- baseline.py   TF-IDF + logistic regression, one head per task (done)
- model.py      DeBERTa inference (weights fine-tuned on Kaggle, see notebooks/)
Both expose `predict(ticket: RedactedTicket) -> TriageResult` (see pipeline.Triager).
"""
