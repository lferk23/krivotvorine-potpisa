# Otkrivanje vještih krivotvorina potpisa

Projekt iz kolegija Biometrijski sustavi (FOI, 2026.), tema 32.
Autori: Leonarda i Filip. Sve dijelove projekta izradili su zajedno.

Sustav provjerava dinamičke potpise (niz točaka zapisan tijekom pisanja) i odlučuje je li potpis
stvaran ili krivotvoren. Uspoređuju se tri metode: DTW (dinamičko vremensko poravnanje), siamska
neuronska mreža i njihova fuzija. Ispituju se na dvije javne baze, SVC2004 (olovka) i MOBISIG (prst).

---

## 1. Što treba imati

- Windows 10 ili 11 (radi i na Linuxu i macOS-u, naredbe su gotovo iste)
- Python 3.13 ili noviji (provjereno s Pythonom 3.13; paketi postoje i za 3.15)
- oko 2 GB slobodnog prostora (najviše zauzima paket PyTorch)
- internetska veza za instalaciju paketa i preuzimanje baza

Provjera Pythona, u PowerShellu:

```
python --version
```

## 2. Instalacija

Otvori PowerShell u mapi projekta (u Exploreru: desni klik u mapi, pa "Open in Terminal").

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Prva naredba napravi zasebno okruženje za projekt, druga ga uključi. Kad je okruženje uključeno,
na početku retka piše `(.venv)`. Svaki put kad ponovno otvoriš PowerShell, prije rada pokreni samo
`.venv\Scripts\Activate.ps1`.

Ako PowerShell javi da izvršavanje skripti nije dopušteno, jednom pokreni
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` i potvrdi s `Y`.

## 3. Preuzimanje baza

Baze se ne smiju dijeliti dalje, pa ih svatko preuzima sam sa službenih stranica.
Obje su dostupne za istraživanje, ali ne za komercijalnu uporabu.

**SVC2004, zadatak 2**
Stranica: https://cse.hkust.edu.hk/svc2004/download.html
Datoteka: https://cse.hkust.edu.hk/svc2004/Task2.zip

**MOBISIG**
Stranica: https://www.ms.sapientia.ro/~manyi/mobisig.html
Datoteka: https://www.ms.sapientia.ro/~manyi/mobisig/MOBISIG.ZIP

Raspakiraj ih tako da struktura mapa bude ovakva:

```
data/
  raw/
    svc/
      Task2/
        U1S1.TXT
        U1S2.TXT
        ...
    mobisig/
      USER1/
        SIGN_GEN_USER1_USER1_1.csv
        ...
      USER2/
      ...
```

Datoteku `users.csv` iz MOBISIG-a (dob, spol i slični osobni podaci sudionika) program namjerno ne
čita. Nije potrebna za pokus.

## 4. Pokretanje cijelog pokusa

```
python run_all.py
```

Skripta redom napravi svih sedam koraka i za svaki ispiše koliko je trajao:

| Korak | Što radi | Približno trajanje |
| --- | --- | --- |
| 1 | priprema podataka i podjela osoba u 5 podjela | manje od 1 min |
| 2 | DTW na obje baze | 2 do 5 min |
| 3 | učenje siamske mreže (60 učenja) | 3 do 5 sati |
| 4 | fuzija DTW-a i mreže | 1 min |
| 5 | ablacija postavki DTW-a | 1 do 5 min |
| 6 | tablice i DET krivulje | 1 min |
| 7 | slike 2, 3 i 5 | 1 min |

Najduže traje korak 3, pa je najbolje pokrenuti ga preko noći. Računalo ne smije otići u stanje
mirovanja (Postavke, Sustav, Napajanje).

Ako se neki korak prekine, ne treba sve ispočetka. Na primjer, za nastavak od 4. koraka:

```
python run_all.py --od 4
```

**Brza provjera.** Da provjeriš radi li sve prije dugog pokretanja:

```
python run_all.py --brzo
```

U toj verziji mreža uči kraće (300 koraka, jedno ponavljanje), pa sve traje 20 do 40 minuta.
Brojke za mrežu i fuziju tada NISU one iz rada. Nakon brze provjere za prave rezultate pokreni
`python run_all.py --od 3`.

## 5. Gdje su rezultati

| Datoteka | Sadržaj | U radu |
| --- | --- | --- |
| `results/dtw_results.json` | rezultati DTW-a po podjelama i prosjek | tablice 7 i 8 |
| `results/siamese_results.json` | rezultati obiju varijanti mreže | tablice 7 i 8 |
| `results/fusion_results.json` | rezultati fuzije | tablice 7 i 8 |
| `results/analiza.json` | analiza po podjelama i osobama, korelacija metoda | 8.3, 8.5 |
| `results/ablation_dtw.json` | ablacija postavki DTW-a | tablica 10 |
| `results/scores/*.csv` | rezultat za svaki pojedini potpis | |
| `results/figures/slika_U7S11_U7S21.png` | primjer predobrade | slika 2 |
| `results/figures/odstupanje_svc07_g11_svc07_s01.png` | vizualizacija odstupanja | slika 3 |
| `results/figures/det_krivulje.png` | DET krivulje | slika 5 |
| `results/figures/odstupanje_svc32_g20_svc32_s05.png` | primjer pogreške | slika 6 |

Vrijednosti su u JSON datotekama zapisane kao udjeli (0.178 znači 17,8 %). Ključevi su: `EER_skilled`
i `EER_random` za EER kod vještih i slučajnih krivotvorina, `FAR_skilled` i `FAR_random` za FAR pri
odabranom pragu, `FRR`, `AUC_skilled`, a `mean` i `std` su prosjek i standardna devijacija.

Rezultati opisani u radu nalaze se u mapi `results` ovog repozitorija, pa ih nakon vlastitog pokretanja možeš usporediti sa svojima.

**Hoće li brojke biti iste kao u radu?** DTW daje potpuno iste brojke. Mreža daje iste brojke ako se
uči s jednom procesorskom niti, što je zadano. Ako netko postavi više niti (varijabla `TORCH_THREADS`),
rezultati mreže mogu se malo razlikovati. To je objašnjeno u odjeljku 8.6.

Rezultati mreže u radu dobiveni su na računalu ASUS Zenbook 14 (AMD Ryzen 5 7530U, Windows 11). Na drugom računalu ili
operacijskom sustavu brojke mreže mogu se razlikovati za postotni bod ili dva, dok DTW svugdje daje iste brojke.

## 6. Demonstracija

Nakon `run_all.py` pokreni:

```
streamlit run demo_app.py
```

U pregledniku se otvori aplikacija. Lijevo se bira baza, osoba i potpis (stvarni, vješta ili
slučajna krivotvorina). Aplikacija DTW-om usporedi potpis s pet referentnih potpisa te osobe, pokaže
odluku i je li ona ispravna, oboji potpis prema odstupanju od predloška i prikaže rezultate mreže i
fuzije za isti potpis. Zaustavlja se s `Ctrl+C` u PowerShellu.

Dobri primjeri za pokazati:

- SVC2004, osoba `svc07`, vješta krivotvorina `svc07_s01`: krivotvorina je ispravno odbijena.
- SVC2004, osoba `svc32`, vješta krivotvorina `svc32_s01`: krivotvorina je pogrešno prihvaćena kod svih metoda (slika 4).
- SVC2004, osoba `svc32`, vješta krivotvorina `svc32_s05`: krivotvorina je pogrešno prihvaćena (slika 6).
- SVC2004, osoba `svc32`, stvarni potpis `svc32_g20`: stvarni potpis je pogrešno odbijen.

## 7. Pojedinačne skripte

Sve se može pokretati i korak po korak, iz mape projekta:

```
python scripts/prepare_data.py
python scripts/run_dtw.py
python scripts/run_siamese.py                 # cijeli pokus
python scripts/run_siamese.py 1500 svc2004 0  # samo SVC2004, samo prvo ponavljanje
python scripts/run_fusion.py
python scripts/ablation_dtw.py
python scripts/analyze_results.py
python scripts/plot_deviation.py svc07 svc07_g11 svc07_s01
```

## 8. Građa koda

| Datoteka | Uloga |
| --- | --- |
| `src/data/loaders.py` | učitavanje baza SVC2004 i MOBISIG u zajednički oblik |
| `src/data/preprocess.py` | predobrada: vrijeme, brzina, ubrzanje, položaj, veličina, tlak |
| `src/data/split.py` | podjela osoba u 5 podjela, provjera da se skupovi ne preklapaju, raspored potpisa |
| `src/dtw.py` | DTW udaljenost i DTW verifikator |
| `src/siamese.py` | siamska mreža, učenje s trojkama, ocjena potpisa |
| `src/metrics.py` | FAR, FRR, EER i AUC |
| `src/common.py` | zajedničke pomoćne funkcije |
| `scripts/` | skripte za pojedine pokuse, tablice i slike |
| `run_all.py` | pokreće sve redom |
| `demo_app.py` | demonstracijska aplikacija |

## 9. Pravila protiv curenja podataka

- Osobe su podijeljene po identitetu: ista osoba nikad nije istodobno u skupu za učenje, validaciju i test.
  Skripta to provjerava i prekida rad ako pronađe preklapanje.
- Postavke metoda, prag odluke i težina fuzije biraju se samo na validacijskim osobama.
- Normalizacija značajki računa se samo na osobama iz skupa za učenje.
- Krivotvorine testnih osoba ne koriste se ni za učenje ni za odabir praga.
- Generatori slučajnih brojeva imaju fiksne početne vrijednosti (seed 42 za podjelu, 0, 1 i 2 za mrežu).
