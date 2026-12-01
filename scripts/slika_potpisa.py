"""Samostalna skripta: crta stvarni potpis i krivotvorinu iz baze SVC2004 (Slika 2).

Potrebno: Python 3 i paketi numpy i matplotlib  (pip install numpy matplotlib)

Pokretanje:
    python slika_potpisa.py Task2/U7S11.TXT Task2/U7S21.TXT

Prva datoteka je stvarni potpis (S1-S20), druga krivotvorina (S21-S40).
Rezultat se sprema u mapu iz koje je skripta pokrenuta, a ime slike nastaje
iz imena datoteka (npr. slika_U7S11_U7S21.png). Naziv datoteke pise i iznad svakog potpisa.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


def ucitaj(putanja):
    """Ucitava SVC2004 datoteku i vraca polozaj, brzinu i vrijeme tocaka na kojima olovka pise."""
    d = np.loadtxt(putanja, skiprows=1)              # prvi red je broj tocaka
    x, y, t, olovka = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    t = (t - t[0]) / 1000.0                          # u sekunde (pretpostavka: oznake su u ms)
    # za racun brzine: ponovljene vremenske oznake zamijeni uobicajenim korakom
    dt = np.diff(t)
    korak = np.median(dt[dt > 0])
    t_racun = np.concatenate([[0], np.cumsum(np.where(dt > 0, dt, korak))])

    vx, vy = np.gradient(x, t_racun), np.gradient(y, t_racun)  # brzina iz promjene polozaja

    pise = np.where(olovka > 0)[0]                   # samo tocke u kojima olovka dodiruje tablet
    x, y, vx, vy, t = x[pise], y[pise], vx[pise], vy[pise], t[pise]

    # teziste u ishodiste, potpis na jedinicnu velicinu
    cx, cy = x.mean(), y.mean()
    velicina = np.sqrt(((x - cx) ** 2 + (y - cy) ** 2).mean())
    x, y = (x - cx) / velicina, (y - cy) / velicina
    brzina = np.hypot(vx, vy) / velicina

    # NaN na mjestima gdje je olovka bila podignuta, da se potezi ne spajaju crtom
    prekidi = np.where(np.diff(pise) > 1)[0] + 1
    x, y = np.insert(x, prekidi, np.nan), np.insert(y, prekidi, np.nan)
    brzina, t = np.insert(brzina, prekidi, np.nan), np.insert(t, prekidi, np.nan)
    return x, y, brzina, t


def main(stvarni, krivotvorina):
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), gridspec_kw=dict(height_ratios=[1.4, 1]))
    for stupac, (putanja, naslov) in enumerate([(stvarni, "Stvarni potpis"),
                                                (krivotvorina, "Vješta krivotvorina")]):
        x, y, brzina, t = ucitaj(putanja)
        gore = ax[0, stupac]
        gore.plot(x, y, color="#1f4e79", lw=1.2)
        gore.set_title(f"{naslov} ({os.path.basename(putanja)})", fontsize=12)
        gore.set_aspect("equal")
        gore.axis("off")
        dolje = ax[1, stupac]
        dolje.plot(t, brzina, color="#1f4e79", lw=1)
        dolje.set_title(f"trajanje: {np.nanmax(t):.2f} s", fontsize=10)
        dolje.set_xlabel("vrijeme [s]")
        dolje.set_ylabel("brzina [normirano/s]")
        dolje.grid(alpha=0.3)
    # isto mjerilo na oba donja grafa, da se brzine mogu usporediti
    ymax = max(ax[1, 0].get_ylim()[1], ax[1, 1].get_ylim()[1])
    xmax = max(ax[1, 0].get_xlim()[1], ax[1, 1].get_xlim()[1])
    for stupac in (0, 1):
        ax[1, stupac].set_ylim(0, ymax)
        ax[1, stupac].set_xlim(0, xmax)
    fig.tight_layout()
    # ime slike nastaje iz imena datoteka, npr. slika_U7S11_U7S21.png
    ime1 = os.path.splitext(os.path.basename(stvarni))[0]
    ime2 = os.path.splitext(os.path.basename(krivotvorina))[0]
    izlaz = f"slika_{ime1}_{ime2}.png"
    fig.savefig(izlaz, dpi=200)
    print(f"Spremljeno: {izlaz}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
