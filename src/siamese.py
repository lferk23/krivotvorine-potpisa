"""Siamska mreza za verifikaciju dinamickih potpisa.

Podmreza (enkoder): jednodimenzionalna konvolucijska mreza koja potpis (niz od L tocaka
sa 7 znacajki) pretvara u vektor od 64 broja duljine 1. Obje grane siamske mreze dijele
isti enkoder, odnosno iste tezine (Bromley i sur., 1993).

Ucenje s trojkama: (referentni potpis osobe, drugi potpis iste osobe, negativni primjer).
Negativni primjer je potpis druge osobe, a u varijanti "s krivotvorinama" s vjerojatnoscu
0,5 vjesta krivotvorina iste osobe. Krivotvorine se uzimaju SAMO od osoba za ucenje.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

L = 256  # duljina na koju se svaki potpis preuzorkuje


def resample(seq: np.ndarray, length: int = L) -> np.ndarray:
    """Linearno preuzorkovanje niza na zadanu duljinu (po rednom broju tocke)."""
    n = len(seq)
    src = np.linspace(0, n - 1, length)
    return np.stack([np.interp(src, np.arange(n), seq[:, c]) for c in range(seq.shape[1])], axis=1)


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 7, emb: int = 64):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.MaxPool1d(2))
        self.conv = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 64), block(64, 128))
        self.head = nn.Linear(256, emb)

    def forward(self, x):                       # x: (batch, L, znacajke)
        h = self.conv(x.transpose(1, 2))         # (batch, 128, L/16)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return nn.functional.normalize(self.head(h), dim=1)


class TripletSampler:
    def __init__(self, data: dict, users: list[str], use_forgeries: bool, rng: np.random.Generator):
        self.gen = {u: [k for k in data if k.startswith(u + "_g")] for u in users}
        self.forg = {u: [k for k in data if k.startswith(u + "_s")] for u in users}
        self.users, self.use_forgeries, self.rng = users, use_forgeries, rng

    def batch(self, size: int):
        a, p, n = [], [], []
        for _ in range(size):
            u = self.users[self.rng.integers(len(self.users))]
            ka, kp = self.rng.choice(self.gen[u], 2, replace=False)
            if self.use_forgeries and self.forg[u] and self.rng.random() < 0.5:
                kn = self.rng.choice(self.forg[u])
            else:
                v = u
                while v == u:
                    v = self.users[self.rng.integers(len(self.users))]
                kn = self.rng.choice(self.gen[v])
            a.append(ka); p.append(kp); n.append(kn)
        return a, p, n


def train_encoder(data: dict, train_users: list[str], use_forgeries: bool, seed: int,
                  steps: int = 1500, batch: int = 64, margin: float = 0.3,
                  val_fn=None, val_every: int = 250) -> Encoder:
    """Ucenje enkodera. val_fn(model) -> EER na validacijskim osobama; cuva se najbolji model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Encoder(in_ch=next(iter(data.values())).shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.TripletMarginLoss(margin=margin)
    sampler = TripletSampler(data, train_users, use_forgeries, rng)
    best, best_state = np.inf, None
    for step in range(1, steps + 1):
        model.train()
        a, p, n = sampler.batch(batch)
        xa, xp, xn = (torch.from_numpy(np.stack([data[k] for k in ks])) for ks in (a, p, n))
        loss = loss_fn(model(xa), model(xp), model(xn))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if val_fn is not None and (step % val_every == 0 or step == steps):
            v = val_fn(model)
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def embed_all(model: Encoder, data: dict, keys: list[str]) -> dict:
    model.eval()
    out = {}
    for i in range(0, len(keys), 256):
        ks = keys[i:i + 256]
        e = model(torch.from_numpy(np.stack([data[k] for k in ks]))).numpy()
        out.update(zip(ks, e))
    return out


def enroll(refs: list[np.ndarray]) -> dict:
    """Isti nacin normalizacije kao kod DTW-a, samo s euklidskom udaljenoscu vektora."""
    R = np.stack(refs)
    d = np.linalg.norm(R[:, None] - R[None], axis=2)
    k = len(refs)
    off = d + np.diag(np.full(k, np.inf))
    template = int(np.argmin(d.sum(axis=1)))
    eps = 1e-9
    return dict(R=R, template=template, avg_min=off.min(axis=1).mean() + eps,
                avg_max=d.max(axis=1).mean() + eps,
                avg_template=np.delete(d[template], template).mean() + eps)


def score(model: dict, e: np.ndarray) -> float:
    d = np.linalg.norm(model["R"] - e, axis=1)
    return float((d.min() / model["avg_min"] + d.max() / model["avg_max"]
                  + d[model["template"]] / model["avg_template"]) / 3.0)
