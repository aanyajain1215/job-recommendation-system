"""Eligibility-Gated Neural Additive Model (component 1) — the network.

Shared by ml/train_criteria_ranker.py (training) and
app.services.ranking.criteria_ranker (serving).

    logit = bias + sum_j f_j(x_j) + sum_(j,k) f_jk(x_j, x_k) - penalty(x)

f_j: one small network per criterion feature (monotone increasing for skill
coverage and text fit); f_jk: pairwise terms chosen by FAST interaction
detection; penalty >= 0: monotone networks of the years / degree shortfall
(zero when there is no shortfall) plus a stage-vs-role network. Every term is
reported separately, so each recommendation is explained by its terms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

MONOTONE_UP = ("skill_coverage", "text_fit")
GATE_STAGE = ("years_since_graduation", "graduation_known", "candidate_years", "job_level_expected",
              "job_level_junior_prob", "job_asks_freshers")


class ShapeNet(nn.Module):
    """1-D (or 2-D) shape function; monotone increasing when asked."""

    def __init__(self, d_in: int, hidden: int, dropout: float, monotone: bool = False):
        super().__init__()
        self.monotone = monotone
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def _w(self, layer):
        return F.softplus(layer.weight) if self.monotone else layer.weight

    def forward(self, x):
        h = F.relu(F.linear(x, self._w(self.l1), self.l1.bias))
        h = self.drop(F.relu(F.linear(h, self._w(self.l2), self.l2.bias)))
        return F.linear(h, self._w(self.l3), self.l3.bias).squeeze(-1)

class EGNAM(nn.Module):
    def __init__(self, names: list[str], pairs: list[tuple[str, str]], hp: dict, use_gate: bool = True):
        super().__init__()
        self.names, self.pairs, self.use_gate = names, pairs, use_gate
        self.idx = {n: i for i, n in enumerate(names)}
        h, d = hp["hidden"], hp["dropout"]
        self.f = nn.ModuleList([ShapeNet(1, h, d, n in MONOTONE_UP) for n in names])
        self.g = nn.ModuleList([ShapeNet(2, h // 2, d) for _ in pairs])
        self.gate_years = ShapeNet(1, 16, 0.0, monotone=True)
        self.gate_degree = ShapeNet(1, 16, 0.0, monotone=True)
        self.gate_stage = ShapeNet(len(GATE_STAGE), 32, d)
        self.bias = nn.Parameter(torch.zeros(1))
        self.feature_dropout = hp["feature_dropout"]

    def shortfalls(self, raw):
        c = lambda n: raw[:, self.idx[n]]
        yrs = torch.relu(c("required_years_") - c("candidate_years")) * c("required_years_known") * c("candidate_years_known")
        known = (c("required_degree") > 0) & (c("candidate_degree") > 0)
        deg = torch.relu(c("required_degree") - c("candidate_degree")) * known.float() * (1 - c("degree_equivalent_ok"))
        return yrs, deg

    def terms(self, x, raw):
        """Per-term contributions [n, terms] (main effects, pairs, -penalty)."""
        main = torch.stack([f(x[:, i:i + 1]) for i, f in enumerate(self.f)], 1)
        if self.training and self.feature_dropout > 0:
            main = main * (torch.rand_like(main) > self.feature_dropout).float() / (1 - self.feature_dropout)
        cols = [main]
        if self.pairs:
            cols.append(torch.stack([g(x[:, [self.idx[a], self.idx[b]]]) for g, (a, b) in zip(self.g, self.pairs)], 1))
        if self.use_gate:
            yrs, deg = self.shortfalls(raw)
            zero = torch.zeros_like(yrs[:, None])
            p_y = self.gate_years(yrs[:, None]) - self.gate_years(zero)          # >= 0, 0 at no shortfall
            p_d = self.gate_degree(deg[:, None]) - self.gate_degree(zero)
            p_s = F.softplus(self.gate_stage(x[:, [self.idx[n] for n in GATE_STAGE]]))
            cols.append(-torch.stack([p_y, p_d, p_s], 1))
        return torch.cat(cols, 1)

    def forward(self, x, raw):
        t = self.terms(x, raw)
        return self.bias + t.sum(1), t

    def term_names(self):
        out = list(self.names) + [f"{a} x {b}" for a, b in self.pairs]
        return out + (["gate:years_shortfall", "gate:degree_shortfall", "gate:stage_vs_role"] if self.use_gate else [])

