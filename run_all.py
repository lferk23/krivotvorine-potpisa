"""Pokrece cijeli pokus redom, od pripreme podataka do tablica i slika.

Pokretanje (iz mape projekta):
    python run_all.py            puni pokus, kao u radu (mreza: 1500 koraka, 3 seeda; traje nekoliko sati)
    python run_all.py --brzo     skraceni pokus za provjeru da sve radi (mreza: 1 seed, 300 koraka; oko 20-40 min)
    python run_all.py --od 4     nastavi od 4. koraka (ako je neki korak prekinut)

Koraci:
    1  priprema podataka            scripts/prepare_data.py
    2  DTW                          scripts/run_dtw.py
    3  siamska mreza                scripts/run_siamese.py
    4  fuzija                       scripts/run_fusion.py
    5  ablacija postavki DTW-a      scripts/ablation_dtw.py
    6  tablice i DET krivulje       scripts/analyze_results.py
    7  slike 2, 3 i 5               scripts/slika_potpisa.py, scripts/plot_deviation.py

Rezultati se spremaju u mapu results (brojke u .json, rezultati svakog potpisa u results/scores,
slike u results/figures).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "results", "figures")


def korak(br, opis, args, cwd=ROOT):
    print(f"\n=== Korak {br}: {opis} ===", flush=True)
    t0 = time.time()
    env = dict(os.environ, TORCH_THREADS=os.environ.get("TORCH_THREADS", "1"), PYTHONUTF8="1")
    r = subprocess.run([sys.executable] + args, cwd=cwd, env=env)
    if r.returncode != 0:
        print(f"\nKorak {br} nije uspio (kod {r.returncode}). Nakon popravka nastavi s: "
              f"python run_all.py --od {br}")
        sys.exit(r.returncode)
    print(f"--- gotovo za {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    brzo = "--brzo" in sys.argv
    od = int(sys.argv[sys.argv.index("--od") + 1]) if "--od" in sys.argv else 1
    task2 = os.path.join(ROOT, "data", "raw", "svc", "Task2")
    mob = os.path.join(ROOT, "data", "raw", "mobisig")
    if od == 1 and not (os.path.isdir(task2) and os.path.isdir(mob)):
        print("Nisu pronadene baze. Ocekujem mape:\n  " + task2 + "\n  " + mob +
              "\nUpute za preuzimanje su u README.md, korak 3.")
        sys.exit(1)
    os.makedirs(FIG, exist_ok=True)
    siamese = ["scripts/run_siamese.py", "300", "svc2004,mobisig", "0"] if brzo else ["scripts/run_siamese.py"]
    koraci = [
        (1, "priprema podataka", ["scripts/prepare_data.py"]),
        (2, "DTW na obje baze", ["scripts/run_dtw.py"]),
        (3, "ucenje siamske mreze" + (" (skraceno)" if brzo else " (dugo traje)"), siamese),
        (4, "fuzija DTW-a i mreze", ["scripts/run_fusion.py"]),
        (5, "ablacija postavki DTW-a", ["scripts/ablation_dtw.py"]),
        (6, "tablice i DET krivulje", ["scripts/analyze_results.py"]),
    ]
    t0 = time.time()
    for br, opis, args in koraci:
        if br >= od:
            korak(br, opis, args)
    if od <= 7:
        korak(7, "slika 2 (primjer predobrade)",
              [os.path.join(ROOT, "scripts", "slika_potpisa.py"),
               os.path.join(task2, "U7S11.TXT"), os.path.join(task2, "U7S21.TXT")], cwd=FIG)
        korak(7, "slika 3 (vizualizacija odstupanja)", ["scripts/plot_deviation.py", "svc07", "svc07_g11", "svc07_s01"])
        korak(7, "slika 5 (primjer pogreske)", ["scripts/plot_deviation.py", "svc32", "svc32_g20", "svc32_s05"])
    print(f"\nSve gotovo za {(time.time() - t0) / 60:.1f} min. Rezultati su u mapi results.")


if __name__ == "__main__":
    main()
