"""Ucitavanje baza SVC2004 (zadatak 2) i MOBISIG u zajednicki format.

Svaki potpis postaje rjecnik:
    db        naziv baze ('svc2004' ili 'mobisig')
    user      oznaka osobe ciji je potpis (vlasnik)
    sample    redni broj potpisa unutar vrste
    kind      'genuine' (stvarni) ili 'skilled' (vjesta krivotvorina)
    session   broj sesije (1, 2 ili 3)
    forger    oznaka osobe koja je izradila krivotvorinu (None ako nije poznata)
    raw       numpy polje (broj tocaka x 5): x, y, t [ms], pressure, pen_down
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np


def load_svc2004(root: str) -> list[dict]:
    """Ucitava SVC2004 zadatak 2.

    Datoteke se zovu U<osoba>S<uzorak>.TXT. Uzorci S1-S20 su stvarni potpisi
    (S1-S10 prva sesija, S11-S20 druga), a S21-S40 vjeste krivotvorine.
    Stupci: x, y, vrijeme, stanje olovke, azimut, elevacija, tlak.
    Tko je izradio pojedinu krivotvorinu, baza ne navodi.
    """
    files = glob.glob(os.path.join(root, "U*S*.TXT"))
    if not files:
        raise FileNotFoundError(f"Nema SVC2004 datoteka u {root}")
    out = []
    for f in sorted(files):
        m = re.search(r"U(\d+)S(\d+)\.TXT$", f, re.IGNORECASE)
        user, s = int(m.group(1)), int(m.group(2))
        arr = np.loadtxt(f, skiprows=1)
        if s <= 20:
            kind, sample, session = "genuine", s, 1 if s <= 10 else 2
        else:
            kind, sample, session = "skilled", s - 20, None
        raw = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 6], arr[:, 3]])
        out.append(dict(db="svc2004", user=f"svc{user:02d}", sample=sample, kind=kind,
                        session=session, forger=None, raw=raw.astype(float)))
    return out


def load_mobisig(root: str) -> list[dict]:
    """Ucitava MOBISIG.

    Mapa USERa sadrzi SIGN_GEN_USERa_USERa_n.csv (stvarni potpisi, 45 po osobi,
    sesije 1-15, 16-30, 31-45) i SIGN_FOR_USERa_USERb_n.csv (krivotvorina
    potpisa osobe a koju je izradila osoba b; prvih 10 u 2., sljedecih 10 u 3. sesiji).
    Potpis prstom nema podignute olovke, pa je pen_down uvijek 1.
    Datoteka users.csv (dob, spol, e-mail) namjerno se ne ucitava.
    """
    out = []
    user_dirs = sorted(glob.glob(os.path.join(root, "USER*")))
    if not user_dirs:
        raise FileNotFoundError(f"Nema MOBISIG mapa u {root}")
    for d in user_dirs:
        forg_count = 0
        for f in sorted(glob.glob(os.path.join(d, "SIGN_*.csv"))):
            m = re.search(r"SIGN_(GEN|FOR)_USER(\d+)_USER(\d+)_(\d+)\.csv$", f)
            kind_code, owner, author, n = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            arr = np.genfromtxt(f, delimiter=",", skip_header=1)
            raw = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], np.ones(len(arr))])
            if kind_code == "GEN":
                kind, sample, session, forger = "genuine", n, (n - 1) // 15 + 1, None
            else:
                # sesija pojedine krivotvorine nije zapisana u nazivu datoteke,
                # a protokol je ne treba (sve krivotvorine idu u test)
                forg_count += 1
                kind, sample, session, forger = "skilled", forg_count, None, f"mob{author:02d}"
            out.append(dict(db="mobisig", user=f"mob{owner:02d}", sample=sample, kind=kind,
                            session=session, forger=forger, raw=raw.astype(float)))
    return out
