"""Adaptive Signal Gating (ASG) v2: end-to-end trained mixture of experts.

Three frozen per-signal-group logistic-regression "experts" (embedding,
NLI, lexical) each output P(hallucination). A small gate MLP, conditioned
on cheap meta-features, outputs a softmax mixture weight per expert. The
gate is trained end-to-end via gradient descent to directly minimize the
binary cross-entropy of the *weighted mixture* prediction -- not a proxy
classification target -- which is the standard, principled way to train a
mixture-of-experts gate.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EMBED_FEATS = ["embed_cos_sim"]
NLI_FEATS = ["nli_contradiction", "nli_entailment", "nli_neutral"]
LEXICAL_FEATS = [
    "unigram_overlap", "bigram_overlap", "novel_unigram_ratio",
    "entity_overlap", "n_claim_entities", "numeric_consistency",
    "has_numeric_claim", "len_ratio",
]
META_FEATS = ["claim_len_words", "context_len_words", "len_ratio",
              "has_numeric_claim", "n_claim_entities"]


class GateMLP(nn.Module):
    def __init__(self, n_meta, n_experts, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_meta, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_experts),
        )

    def forward(self, meta):
        return torch.softmax(self.net(meta), dim=1)


class AdaptiveSignalGatingV2:
    def __init__(self, epochs=300, lr=0.01, seed=42):
        self.expert_names = ["embed", "nli", "lexical"]
        self.expert_feats = {"embed": EMBED_FEATS, "nli": NLI_FEATS, "lexical": LEXICAL_FEATS}
        self.experts = {}
        self.expert_scalers = {}
        self.gate = None
        self.gate_scaler = None
        self.epochs = epochs
        self.lr = lr
        torch.manual_seed(seed)

    def _fit_experts(self, X_df, y):
        expert_probs = np.zeros((len(X_df), len(self.expert_names)))
        for i, name in enumerate(self.expert_names):
            feats = X_df[self.expert_feats[name]].values
            scaler = StandardScaler().fit(feats)
            self.expert_scalers[name] = scaler
            feats_s = scaler.transform(feats)
            clf = LogisticRegression(max_iter=1000).fit(feats_s, y)
            self.experts[name] = clf
            expert_probs[:, i] = clf.predict_proba(feats_s)[:, 1]
        return expert_probs

    def _expert_probs_transform(self, X_df):
        probs = np.zeros((len(X_df), len(self.expert_names)))
        for i, name in enumerate(self.expert_names):
            feats = self.expert_scalers[name].transform(X_df[self.expert_feats[name]].values)
            probs[:, i] = self.experts[name].predict_proba(feats)[:, 1]
        return probs

    def fit(self, X_df, y):
        y = np.asarray(y)
        expert_probs = self._fit_experts(X_df, y)

        meta = X_df[META_FEATS].values
        self.gate_scaler = StandardScaler().fit(meta)
        meta_s = self.gate_scaler.transform(meta)

        expert_probs_t = torch.tensor(expert_probs, dtype=torch.float32)
        meta_t = torch.tensor(meta_s, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.gate = GateMLP(n_meta=meta_s.shape[1], n_experts=len(self.expert_names))
        opt = torch.optim.Adam(self.gate.parameters(), lr=self.lr, weight_decay=1e-4)
        bce = nn.BCELoss()
        eps = 1e-6

        for epoch in range(self.epochs):
            opt.zero_grad()
            weights = self.gate(meta_t)  # (n, n_experts)
            mixed = torch.sum(expert_probs_t * weights, dim=1).clamp(eps, 1 - eps)
            loss = bce(mixed, y_t)
            loss.backward()
            opt.step()

        return self

    def predict_proba(self, X_df):
        expert_probs = self._expert_probs_transform(X_df)
        meta = X_df[META_FEATS].values
        meta_s = self.gate_scaler.transform(meta)
        with torch.no_grad():
            weights = self.gate(torch.tensor(meta_s, dtype=torch.float32)).numpy()
        mixed = np.sum(expert_probs * weights, axis=1)
        return mixed, weights

    def predict(self, X_df, threshold=0.5):
        probs, _ = self.predict_proba(X_df)
        return (probs >= threshold).astype(int)

    def recalibrate(self, X_df_few, y_few, epochs=100, lr=0.005):
        """Few-shot gate recalibration for cross-task transfer.

        Experts (and their scalers) remain entirely frozen -- they encode
        general-purpose signal extraction (semantic similarity, entailment,
        lexical overlap) that does not need to be task-specific. Only the
        gate is fine-tuned, warm-started from its source-task weights, using
        a small number (k) of labeled examples from the target task. This
        tests whether the *trust weighting* over signal groups, not the
        signals themselves, is what needs to adapt across tasks.
        """
        y_few = np.asarray(y_few)
        expert_probs = self._expert_probs_transform(X_df_few)
        meta = X_df_few[META_FEATS].values
        meta_s = self.gate_scaler.transform(meta)

        expert_probs_t = torch.tensor(expert_probs, dtype=torch.float32)
        meta_t = torch.tensor(meta_s, dtype=torch.float32)
        y_t = torch.tensor(y_few, dtype=torch.float32)

        opt = torch.optim.Adam(self.gate.parameters(), lr=lr, weight_decay=1e-3)
        bce = nn.BCELoss()
        eps = 1e-6

        for epoch in range(epochs):
            opt.zero_grad()
            weights = self.gate(meta_t)
            mixed = torch.sum(expert_probs_t * weights, dim=1).clamp(eps, 1 - eps)
            loss = bce(mixed, y_t)
            loss.backward()
            opt.step()

        return self
