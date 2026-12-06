"""DeBERTa-v3 multi-task triage model: one shared encoder, three heads.

Heads: category (softmax), sentiment (softmax), escalation (sigmoid, positive-weighted
because escalations are rare). Fine-tuning runs on Kaggle's free GPU via
notebooks/finetune_deberta.ipynb; inference runs anywhere through DebertaTriager.

Needs the `deberta` extra (torch, transformers).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from supportsense.types import RedactedTicket, TriageResult

BASE_MODEL = "microsoft/deberta-v3-base"


@dataclass
class TrainConfig:
    base_model: str = BASE_MODEL
    max_length: int = 64          # Bitext median is 9 words; synthetic tickets are longer
    batch_size: int = 32
    lr: float = 2e-5
    epochs: int = 3
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    head_weights: dict[str, float] = field(default_factory=lambda: {"category": 1.0, "sentiment": 1.0, "escalation": 1.0})
    seed: int = 42


@dataclass
class LabelMaps:
    category: list[str]
    sentiment: list[str]

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> LabelMaps:
        return cls(sorted(df["category"].unique()), sorted(df["sentiment"].unique()))


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_model(base_model: str, n_categories: int, n_sentiments: int):
    _, nn = _torch()
    from transformers import AutoModel

    class MultiTaskDeberta(nn.Module):
        def __init__(self):
            super().__init__()
            # Newer transformers load checkpoints in their stored dtype (fp16 for
            # DeBERTa-v3); training needs fp32 weights, with fp16 only under autocast.
            self.encoder = AutoModel.from_pretrained(base_model).float()
            hidden = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            self.category = nn.Linear(hidden, n_categories)
            self.sentiment = nn.Linear(hidden, n_sentiments)
            self.escalation = nn.Linear(hidden, 1)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self.dropout(out.last_hidden_state[:, 0])  # [CLS]
            return {
                "category": self.category(pooled),
                "sentiment": self.sentiment(pooled),
                "escalation": self.escalation(pooled).squeeze(-1),
            }

    return MultiTaskDeberta()


def _encode(tokenizer, texts: list[str], max_length: int):
    return tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def _grow_state(state: dict, old: LabelMaps, new: LabelMaps) -> dict:
    """Adapt a saved state dict to label maps that may hold extra classes (e.g. `positive`
    sentiment, absent from Bitext): rows of known classes are copied by name, new rows keep
    the fresh initialisation of the target model."""
    torch, _ = _torch()
    state = dict(state)
    for head, old_labels, new_labels in (("category", old.category, new.category),
                                          ("sentiment", old.sentiment, new.sentiment)):
        if old_labels == new_labels:
            continue
        for part in ("weight", "bias"):
            key = f"{head}.{part}"
            src = state[key]
            shape = (len(new_labels),) + tuple(src.shape[1:])
            dst = torch.zeros(shape, dtype=src.dtype)
            torch.nn.init.normal_(dst, std=0.02) if part == "weight" else None
            for j, label in enumerate(new_labels):
                if label in old_labels:
                    dst[j] = src[old_labels.index(label)]
            state[key] = dst
    return state


def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: str | Path,
    cfg: TrainConfig | None = None,
    init_dir: str | Path | None = None,
    keep_last: bool = False,
) -> dict:
    """Fine-tune and save the best epoch (by mean of category macro-F1 and escalation recall).

    init_dir: start from a saved model (domain adaptation) instead of the pretrained encoder;
    label classes present in train_df but not in that model are added to its heads.
    keep_last: save the last epoch instead of the best one on val_df.
    """
    torch, nn = _torch()
    from sklearn.metrics import f1_score, recall_score
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maps = LabelMaps.from_frame(train_df)
    old_maps = None
    if init_dir is not None:
        old_maps = LabelMaps(**json.loads(Path(init_dir, "label_maps.json").read_text()))
        maps = LabelMaps(sorted(set(old_maps.category) | set(maps.category)),
                         sorted(set(old_maps.sentiment) | set(maps.sentiment)))
    cat_ix = {c: i for i, c in enumerate(maps.category)}
    sen_ix = {s: i for i, s in enumerate(maps.sentiment)}

    tokenizer = AutoTokenizer.from_pretrained(init_dir or cfg.base_model)
    model = build_model(cfg.base_model, len(maps.category), len(maps.sentiment))
    if init_dir is not None:
        state = torch.load(Path(init_dir, "heads_and_encoder.pt"), map_location="cpu")
        model.load_state_dict(_grow_state(state, old_maps, maps))
    model = model.to(device)

    def tensors(df):
        enc = _encode(tokenizer, df["text"].tolist(), cfg.max_length)
        return torch.utils.data.TensorDataset(
            enc["input_ids"], enc["attention_mask"],
            torch.tensor(df["category"].map(cat_ix).values),
            torch.tensor(df["sentiment"].map(sen_ix).values),
            torch.tensor(df["escalation"].astype(float).values, dtype=torch.float),
        )

    train_dl = torch.utils.data.DataLoader(tensors(train_df), batch_size=cfg.batch_size, shuffle=True)
    val_dl = torch.utils.data.DataLoader(tensors(val_df), batch_size=cfg.batch_size * 2)

    pos = float(train_df["escalation"].sum())
    pos_weight = torch.tensor((len(train_df) - pos) / max(pos, 1.0), device=device)
    losses = {
        "category": nn.CrossEntropyLoss(),
        "sentiment": nn.CrossEntropyLoss(),
        "escalation": nn.BCEWithLogitsLoss(pos_weight=pos_weight),
    }
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(train_dl) * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(steps * cfg.warmup_ratio), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best, history = -1.0, []
    for epoch in range(cfg.epochs):
        model.train()
        for ids, mask, yc, ys, ye in train_dl:
            ids, mask, yc, ys, ye = (t.to(device) for t in (ids, mask, yc, ys, ye))
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(ids, mask)
                loss = sum(cfg.head_weights[h] * losses[h](out[h], y) for h, y in
                           (("category", yc), ("sentiment", ys), ("escalation", ye)))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        preds = _predict_loader(model, val_dl, device)
        metrics = {
            "epoch": epoch + 1,
            "category_macro_f1": f1_score(val_df["category"].map(cat_ix), preds["category"], average="macro"),
            "sentiment_macro_f1": f1_score(val_df["sentiment"].map(sen_ix), preds["sentiment"], average="macro"),
            "escalation_recall": recall_score(val_df["escalation"], preds["escalation_prob"] >= 0.5, zero_division=0),
        }
        history.append(metrics)
        print(metrics, flush=True)
        score = (metrics["category_macro_f1"] + metrics["escalation_recall"]) / 2
        if keep_last:
            score = float(epoch)
        if score > best:
            best = score
            save(model, tokenizer, maps, cfg, out_dir)
    Path(out_dir, "history.json").write_text(json.dumps(history, indent=2))
    return {"best_score": best, "history": history}


def _predict_loader(model, loader, device):
    torch, _ = _torch()
    model.eval()
    cats, sents, escs, cat_conf = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask = batch[0].to(device), batch[1].to(device)
            out = model(ids, mask)
            cp = out["category"].softmax(-1)
            cats.append(cp.argmax(-1).cpu())
            cat_conf.append(cp.max(-1).values.cpu())
            sents.append(out["sentiment"].argmax(-1).cpu())
            escs.append(out["escalation"].sigmoid().cpu())
    return {
        "category": torch.cat(cats).numpy(),
        "category_conf": torch.cat(cat_conf).numpy(),
        "sentiment": torch.cat(sents).numpy(),
        "escalation_prob": torch.cat(escs).numpy(),
    }


def save(model, tokenizer, maps: LabelMaps, cfg: TrainConfig, out_dir: str | Path) -> None:
    torch, _ = _torch()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "heads_and_encoder.pt")
    tokenizer.save_pretrained(out)
    (out / "label_maps.json").write_text(json.dumps(asdict(maps)))
    (out / "train_config.json").write_text(json.dumps(asdict(cfg)))


class DebertaTriager:
    """Inference wrapper with the same interface as BaselineTriager."""

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int | None = None):
        torch, _ = _torch()
        from transformers import AutoTokenizer

        d = Path(model_dir)
        self.maps = LabelMaps(**json.loads((d / "label_maps.json").read_text()))
        cfg = TrainConfig(**json.loads((d / "train_config.json").read_text()))
        self.max_length = max_length or cfg.max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.model = build_model(cfg.base_model, len(self.maps.category), len(self.maps.sentiment))
        self.model.load_state_dict(torch.load(d / "heads_and_encoder.pt", map_location=self.device))
        self.model.to(self.device).eval()

    def predict(self, ticket: RedactedTicket) -> TriageResult:
        return self.predict_many([ticket.text])[0]

    def predict_many(self, texts: list[str], batch_size: int = 64) -> list[TriageResult]:
        torch, _ = _torch()
        results = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                enc = _encode(self.tokenizer, texts[start : start + batch_size], self.max_length)
                out = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
                cp = out["category"].softmax(-1)
                for c, conf, s, e in zip(
                    cp.argmax(-1).tolist(), cp.max(-1).values.tolist(),
                    out["sentiment"].argmax(-1).tolist(), out["escalation"].sigmoid().tolist(), strict=True,
                ):
                    results.append(TriageResult(self.maps.category[c], conf, self.maps.sentiment[s], e))
        return results
