"""Demonstracija sustava: provjera jednog potpisa.

Odabere se baza, testna osoba i potpis. Aplikacija:
 - DTW-om usporedi potpis s 5 referentnih potpisa te osobe (racuna se uzivo),
 - pokaze odluku (prihvacen / odbijen) uz prag odabran na validacijskim osobama,
 - oboji potpis prema odstupanju od predloska,
 - prikaze spremljene rezultate siamske mreze i fuzije za isti potpis.

Pokretanje (nakon run_all.py):
    streamlit run demo_app.py
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.common import RESULTS, load_db  # noqa: E402
from src.dtw import DTWVerifier, dtw_path  # noqa: E402
from scripts.run_dtw import features_for  # noqa: E402
from scripts.plot_deviation import draw, local_cost_per_point, stroke_breaks  # noqa: E402

BAZE = {"SVC2004 (olovka)": "svc2004", "MOBISIG (prst)": "mobisig"}
VRSTE = {"genuine": "stvarni potpis", "skilled": "vješta krivotvorina", "random": "slučajna krivotvorina"}


@st.cache_resource
def ucitaj(db):
    by_key, folds = load_db(db)
    with open(os.path.join(RESULTS, "dtw_results.json"), encoding="utf-8") as fh:
        cfg = {c["fold"]: c for c in json.load(fh)[db]["per_fold"]}
    return by_key, folds, cfg


@st.cache_resource
def znacajke(db, fold_id, norm, feat):
    by_key, folds, _ = ucitaj(db)
    fold = next(f for f in folds if f["fold"] == fold_id)
    return features_for(by_key, fold, norm, feat)


@st.cache_data
def spremljeni(db):
    out = []
    for ime, dat in (("Siamska mreža bez krivotvorina", f"siamese_{db}.csv"), ("Fuzija", f"fuzija_{db}.csv"),
                     ("Siamska mreža s krivotvorinama", f"siamese_{db}.csv")):
        p = os.path.join(RESULTS, "scores", dat)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[(d.split == "test") & (d.seed == d.seed.min())]
        if "siamese" in dat:
            d = d[d.method == ("siamese_s_krivotvorinama" if "s krivotvorinama" in ime else "siamese_bez_krivotvorina")]
        d = d.assign(metoda=ime)
        out.append(d)
    pragovi = {}
    for ime, dat, var in (("Siamska mreža bez krivotvorina", "siamese_results.json", "bez_krivotvorina"),
                          ("Siamska mreža s krivotvorinama", "siamese_results.json", "s_krivotvorinama"),
                          ("Fuzija", "fusion_results.json", None)):
        p = os.path.join(RESULTS, dat)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            runs = json.load(fh)[db]["per_run"]
        for r in runs:
            if var is None or r.get("variant") == var:
                pragovi.setdefault((ime, r["fold"]), {})[r["seed"]] = r["threshold"]
    return (pd.concat(out) if out else pd.DataFrame()), pragovi


def main():
    st.set_page_config(page_title="Provjera potpisa", layout="wide")
    st.title("Provjera dinamičkog potpisa")
    st.caption("Demonstracija projekta: otkrivanje vještih krivotvorina potpisa (DTW, siamska mreža, fuzija)")

    if not os.path.exists(os.path.join(RESULTS, "dtw_results.json")):
        st.error("Nema rezultata. Prvo pokreni: python run_all.py")
        return

    with st.sidebar:
        baza = BAZE[st.selectbox("Baza", list(BAZE))]
        by_key, folds, cfg = ucitaj(baza)
        osobe = sorted({p["user"] for f in folds for p in f["test_protocol"]})
        osoba = st.selectbox("Osoba (vlasnik potpisa)", osobe)
        fold = next(f for f in folds if osoba in f["test"])
        prot = next(p for p in fold["test_protocol"] if p["user"] == osoba)
        vrsta = st.radio("Vrsta testnog potpisa", list(VRSTE), format_func=VRSTE.get)
        kljuc = st.selectbox("Potpis", prot[vrsta])
        st.markdown(f"Osoba je testna u **podjeli {fold['fold']}**. Sustav je nikad nije vidio "
                    "pri odabiru postavki ni praga.")

    c = cfg[fold["fold"]]
    F = znacajke(baza, fold["fold"], c["normalization"], c["features"])
    ver = DTWVerifier(band=c["band"])
    model = ver.enroll([F[k] for k in prot["refs"]])
    rez = ver.score(model, F[kljuc])
    prihvacen = rez <= c["threshold"]

    a, b, d = st.columns(3)
    a.metric("Rezultat DTW-a", f"{rez:.3f}", help="Manji rezultat znači sličniji potpis.")
    b.metric("Prag (odabran na validacijskim osobama)", f"{c['threshold']:.3f}")
    d.metric("Odluka", "PRIHVAĆEN" if prihvacen else "ODBIJEN")
    tocno = prihvacen == (vrsta == "genuine")
    (st.success if tocno else st.error)(
        f"Stvarno je ovo {VRSTE[vrsta]}, pa je odluka sustava {'ispravna' if tocno else 'pogrešna'}.")

    # vizualizacija odstupanja
    tpl = prot["refs"][model["template"]]
    path, local = dtw_path(F[kljuc], F[tpl], band=c["band"])
    cost = local_cost_per_point(path, local, len(F[kljuc]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xy = by_key[tpl]["feat"][:, :2].astype(float)
    cut = np.where(stroke_breaks(by_key[tpl]))[0] + 1
    xy = np.insert(xy, cut, np.nan, axis=0)
    axes[0].plot(xy[:, 0], xy[:, 1], color="0.3", lw=1.5)
    axes[0].set_aspect("equal"); axes[0].axis("off")
    axes[0].set_title(f"Predložak osobe ({tpl})")
    lc = draw(axes[1], by_key[kljuc]["feat"][:, :2], cost, max(np.percentile(cost, 98), 1e-9),
              f"Testni potpis ({kljuc})", stroke_breaks(by_key[kljuc]))
    fig.colorbar(lc, ax=axes[1], fraction=0.04).set_label("lokalno odstupanje")
    st.subheader("Gdje potpis odstupa od predloška")
    st.pyplot(fig)
    st.caption("Tamnija boja znači manje odstupanje od sparene točke predloška, svjetlija veće. "
               f"Postavke DTW-a u ovoj podjeli: normalizacija {c['normalization']}, "
               f"značajke {c['features']}, pojas {c['band']}.")

    # referentni potpisi
    with st.expander("Referentni potpisi (5 potpisa iz prve sesije)"):
        cols = st.columns(5)
        for col, k in zip(cols, prot["refs"]):
            f2, ax = plt.subplots(figsize=(2.4, 1.6))
            p = by_key[k]["feat"][:, :2].astype(float)
            p = np.insert(p, np.where(stroke_breaks(by_key[k]))[0] + 1, np.nan, axis=0)
            ax.plot(p[:, 0], p[:, 1], color="0.2", lw=1)
            ax.set_aspect("equal"); ax.axis("off"); ax.set_title(k, fontsize=8)
            col.pyplot(f2)

    # spremljeni rezultati ostalih metoda
    sc, pragovi = spremljeni(baza)
    if len(sc):
        st.subheader("Ostale metode (spremljeni rezultati, prvo ponavljanje učenja)")
        redovi = []
        for ime, g in sc[sc.key == kljuc].groupby("metoda", sort=False):
            r = g.iloc[0]
            t = pragovi.get((ime, int(r.fold)), {}).get(int(r.seed))
            if t is None:
                continue
            redovi.append({"Metoda": ime, "Rezultat": round(float(r.score), 3), "Prag": round(float(t), 3),
                           "Odluka": "prihvaćen" if r.score <= t else "odbijen"})
        if redovi:
            st.table(pd.DataFrame(redovi))
        st.caption("Rezultat mreže i fuzije nisu na istoj ljestvici kao DTW, pa se uspoređuju samo sa svojim pragom.")


if __name__ == "__main__":
    main()
