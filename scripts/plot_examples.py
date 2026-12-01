"""Slika: stvarni potpis i vjesta krivotvorina iste osobe (izgled i brzina pisanja).

Pokretanje: python scripts/plot_examples.py [osoba]   (zadano: svc03)
"""
from __future__ import annotations

import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def with_breaks(sig):
    """Znacajke i vrijeme uz NaN na mjestima podignute olovke, da se potezi ne spajaju."""
    raw = sig["raw"]
    down = np.where(raw[:, 4] > 0)[0]
    if len(down) != len(sig["feat"]):
        down = np.arange(len(sig["feat"]))
    t = (raw[down, 2] - raw[0, 2]) / 1000.0
    f = sig["feat"].astype(float).copy()
    breaks = np.where(np.diff(down) > 1)[0] + 1
    f = np.insert(f, breaks, np.nan, axis=0)
    t = np.insert(t, breaks, np.nan)
    return f, t


def main(user: str = "svc03") -> None:
    db = "svc2004" if user.startswith("svc") else "mobisig"
    with open(os.path.join(ROOT, "data", "processed", f"{db}.pkl"), "rb") as fh:
        sigs = pickle.load(fh)["signatures"]
    by_key = {s["key"]: s for s in sigs}
    gen, forg = by_key[f"{user}_g11"] if db == "svc2004" else by_key[f"{user}_g16"], by_key[f"{user}_s01"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), gridspec_kw=dict(height_ratios=[1.4, 1]))
    for col, (sig, title) in enumerate([(gen, "Stvarni potpis"), (forg, "Vješta krivotvorina")]):
        f, t = with_breaks(sig)
        ax = axes[0, col]
        ax.plot(f[:, 0], f[:, 1], color="#1f4e79", lw=1.2)
        ax.set_title(title, fontsize=12)
        ax.set_aspect("equal")
        ax.axis("off")
        ax = axes[1, col]
        ax.plot(t, np.hypot(f[:, 2], f[:, 3]), color="#1f4e79", lw=1)
        ax.set_xlabel("vrijeme [s]")
        ax.set_ylabel("brzina [normirano/s]")
        ax.set_title(f"trajanje: {np.nanmax(t):.2f} s", fontsize=10)
        ax.grid(alpha=0.3)
    ymax = max(axes[1, 0].get_ylim()[1], axes[1, 1].get_ylim()[1])
    xmax = max(axes[1, 0].get_xlim()[1], axes[1, 1].get_xlim()[1])
    for c in (0, 1):
        axes[1, c].set_ylim(0, ymax)
        axes[1, c].set_xlim(0, xmax)
    fig.tight_layout()
    out_dir = os.path.join(ROOT, "results", "figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"primjer_potpisa_{user}.png")
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
