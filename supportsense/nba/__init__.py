"""Next-best-action: offline contextual bandit with off-policy evaluation. Optional, Weekend 4.

Uses the Open Bandit Dataset (downloaded directly) but not the obp library, which pins
torch<2 and cannot share an environment with the triage model. Estimators live here.

- policy.py     exposes `choose(ticket, triage, actions) -> str` (see pipeline.ActionPolicy)
- ope.py        IPW and doubly robust estimates against random and logged policies
"""
