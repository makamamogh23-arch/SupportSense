"""Answer assistant: hybrid retrieval (bge-small + BM25 over Qdrant) and cited draft replies.

Weekend 2:
- index.py      crawl permitted docs from the domain config, chunk, embed, store
- retrieve.py   hybrid retrieval with score fusion
- answer.py     cited answer drafting; exposes `answer(ticket, triage) -> DraftAnswer`
Handoff thresholds live in the domain config and are applied in supportsense.routing.
"""
