# Sources

The corpus is three handbooks of the U.S. Federal Aviation Administration (FAA). They are
works of the U.S. Government and are in the **public domain** in the United States
(17 U.S.C. § 105). They may be copied and redistributed. The FAA is the source; this project
is not affiliated with or endorsed by the FAA.

The PDFs are **not** committed to this repository (each is 88–205 MB). To reproduce the corpus:

1. Download the three PDFs from the FAA "Handbooks & Manuals" pages on faa.gov (Aviation
   Maintenance Technician Handbook – General, – Airframe, – Powerplant).
2. Save them in `data/raw/` under the file names below.
3. Run `python -m scripts.download_data`. It checks each file against the SHA-256 in
   `data/checksums.json` and stops on a mismatch, which means a different printing.

| doc_id | Title (from the PDF) | Publication | File name | Size | Pages | SHA-256 |
|---|---|---|---|---|---|---|
| 30B | Aviation Maintenance Technician Handbook–General (FAA-H-8083-30B) | FAA, 2023 (PDF created 2023-07-21) | `amtg_handbook.pdf` | 92,539,602 B | 677 | `0a39c01bbc454e77a49813cf27e2ef291756fa7111d9308bc290cd0eb71616fd` |
| 31B | Aviation Maintenance Technician Handbook–Airframe (FAA-H-8083-31B) | FAA, 2023 (PDF created 2023-07-18) | `FAA-H-8083-31B_Aviation_Maintenance_Technician_Handbook.pdf` | 111,959,636 B | 1,052 | `e5adb2696b545344b42bf7bf93c113ea94ff1456e8f8f772a6b6b02e243c4f13` |
| 32B | Aviation Maintenance Technician Handbook–Powerplant (FAA-H-8083-32B) | FAA, 2023 (PDF created 2023-05-09) | `amt_powerplant_handbook.pdf` | 214,668,861 B | 500 | `7fe4ee09e6593af9307df1d1088d93be39ffa3839ad376ed975c0c952a066eb2` |

How they were obtained: the project owner downloaded them by hand from faa.gov on 2026-12-18.
Automated downloads from faa.gov were refused during setup (HTTP 403 for scripted clients, and
the handbook page URLs tried returned 404), so `configs/data.yaml` records no direct URL; see
`docs/PROGRESS.md`. Titles, dates and page counts above come from the PDF files themselves
(document title page and PDF metadata). The checksums were computed by
`python -m scripts.download_data --record`.

AC 43.13-1B (*Acceptable Methods, Techniques, and Practices – Aircraft Inspection and Repair*)
was considered as an extra source, because it is rich in specification tables. It was not
downloaded and is **not** part of the corpus.
