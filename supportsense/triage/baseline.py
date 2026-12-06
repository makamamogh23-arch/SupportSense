"""TF-IDF + logistic regression triage baseline. One head per label.

Heads:
- category    (required) multiclass over the domain config's categories
- sentiment   (optional) negative | neutral | positive
- escalation  (optional) binary 0/1; predict_proba gives the escalation-risk proxy

Until sentiment and escalation labels exist (LLM labeling + gold set), those heads are
absent and the triager FAILS SAFE: sentiment "unknown", escalation risk 1.0, which routes
every ticket to a human. It never silently claims a ticket is low-risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from supportsense.types import RedactedTicket, TriageResult

HEADS = ("category", "sentiment", "escalation")
FAILSAFE_SENTIMENT = "unknown"
FAILSAFE_ESCALATION = 1.0


def _make_head():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class BaselineTriager:
    heads: dict[str, object] = field(default_factory=dict)

    @classmethod
    def train(cls, df: pd.DataFrame, text_col: str = "text", sample_weight=None) -> BaselineTriager:
        """Fit every head whose label column is fully present. sample_weight upweights rows
        (used to give a few target-domain tickets more pull during adaptation)."""
        if "category" not in df:
            raise ValueError("training data needs a 'category' column")
        heads = {}
        for head in HEADS:
            if head in df and df[head].notna().all():
                model = _make_head()
                fit_params = {} if sample_weight is None else {"clf__sample_weight": sample_weight}
                model.fit(df[text_col], df[head], **fit_params)
                heads[head] = model
        return cls(heads)

    def predict(self, ticket: RedactedTicket) -> TriageResult:
        return self.predict_many([ticket.text])[0]

    def predict_many(self, texts: list[str]) -> list[TriageResult]:
        cat_model = self.heads["category"]
        cat_proba = cat_model.predict_proba(texts)
        cat_labels = cat_model.classes_[cat_proba.argmax(axis=1)]
        cat_conf = cat_proba.max(axis=1)

        if "sentiment" in self.heads:
            sentiments = list(self.heads["sentiment"].predict(texts))
        else:
            sentiments = [FAILSAFE_SENTIMENT] * len(texts)

        if "escalation" in self.heads:
            esc = self.heads["escalation"]
            pos = list(esc.classes_).index(1)
            risks = list(esc.predict_proba(texts)[:, pos])
        else:
            risks = [FAILSAFE_ESCALATION] * len(texts)

        return [
            TriageResult(str(c), float(p), str(s), float(r))
            for c, p, s, r in zip(cat_labels, cat_conf, sentiments, risks, strict=True)
        ]

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.heads, path)

    @classmethod
    def load(cls, path: str | Path) -> BaselineTriager:
        import joblib

        return cls(joblib.load(path))
