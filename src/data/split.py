"""Podjela podataka po osobama (5 podjela) i protokol za svaku testnu osobu.

Pravila (poglavlje 5.2 i 5.3 rada):
 - osobe u ucenju, validaciji i testu se ne preklapaju
 - referentni potpisi: prvih 5 stvarnih iz 1. sesije
 - testni stvarni potpisi: svi stvarni iz 2. (i 3.) sesije
 - vjeste krivotvorine: sve krivotvorine te osobe
 - slucajne krivotvorine: 20 stvarnih potpisa drugih osoba iz ISTOG skupa (test ili validacija)
"""
from __future__ import annotations

import numpy as np


def key(sig: dict) -> str:
    return f"{sig['user']}_{sig['kind'][0]}{sig['sample']:02d}"


def make_folds(users: list[str], k: int = 5, val_frac: float = 0.15, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    users = sorted(users)
    order = list(rng.permutation(users))
    chunks = [order[i::k] for i in range(k)]
    folds = []
    for i in range(k):
        test = sorted(chunks[i])
        rest = [u for u in order if u not in test]
        n_val = max(1, round(val_frac * len(rest)))
        val = sorted(rest[:n_val])
        train = sorted(rest[n_val:])
        folds.append(dict(fold=i, train=train, val=val, test=test))
    return folds


def check_no_leakage(fold: dict) -> None:
    tr, va, te = set(fold["train"]), set(fold["val"]), set(fold["test"])
    assert not (tr & va), f"Osobe i u ucenju i u validaciji: {tr & va}"
    assert not (tr & te), f"Osobe i u ucenju i u testu: {tr & te}"
    assert not (va & te), f"Osobe i u validaciji i u testu: {va & te}"


def build_protocol(sigs: list[dict], users: list[str], n_ref: int = 5,
                   n_random: int = 20, seed: int = 0) -> list[dict]:
    """Za svaku osobu iz `users` vraca kljuceve referentnih i testnih potpisa."""
    rng = np.random.default_rng(seed)
    by_user = {u: [s for s in sigs if s["user"] == u] for u in users}
    protocol = []
    for u in users:
        gen = sorted([s for s in by_user[u] if s["kind"] == "genuine"], key=lambda s: s["sample"])
        s1 = [s for s in gen if s["session"] == 1]
        refs = s1[:n_ref]
        test_gen = [s for s in gen if s["session"] >= 2]
        skilled = [s for s in by_user[u] if s["kind"] == "skilled"]
        pool = [s for v in users if v != u for s in by_user[v]
                if s["kind"] == "genuine" and s["session"] >= 2]
        idx = rng.choice(len(pool), size=min(n_random, len(pool)), replace=False)
        random_f = [pool[i] for i in sorted(idx)]
        protocol.append(dict(user=u,
                             refs=[key(s) for s in refs],
                             genuine=[key(s) for s in test_gen],
                             skilled=[key(s) for s in skilled],
                             random=[key(s) for s in random_f]))
    return protocol


def forgeries_by_training_users(sigs: list[dict], fold: dict) -> int:
    """Broj vjestih krivotvorina testnih osoba koje je izradila osoba iz skupa za ucenje (MOBISIG)."""
    train = set(fold["train"])
    return sum(1 for s in sigs if s["kind"] == "skilled" and s["user"] in fold["test"]
               and s["forger"] in train)


def fit_feature_scaler(feats: list[np.ndarray]) -> dict:
    """Srednja vrijednost i standardna devijacija znacajki, samo iz potpisa osoba za ucenje."""
    allp = np.concatenate(feats, axis=0)
    mean, std = allp.mean(axis=0), allp.std(axis=0)
    std[std == 0] = 1.0
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32))
