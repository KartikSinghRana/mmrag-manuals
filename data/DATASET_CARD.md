# Dataset card: FAA AMT handbooks corpus (944 pages)

## Summary

The corpus is 944 pages of maintenance procedures, specification tables and figures. They come
from the three U.S. FAA *Aviation Maintenance Technician Handbooks* (General 30B, Airframe 31B,
Powerplant 32B; 2023 editions). The system answers questions about these pages from text, tables
and figures, and cites what it used. Sources, checksums and how to reproduce the files are in
[SOURCES.md](SOURCES.md). The whole-book profile is in [PROFILE.md](PROFILE.md).

- **License:** public domain (works of the U.S. Government, 17 U.S.C. § 105).
- **Language:** English (U.S.), with technical vocabulary and imperial and some metric units.
- **Format:** born-digital PDFs (Adobe InDesign) with a full text layer. No OCR is needed.

## Selection

Whole chapters were chosen for procedures, advisories, tables and figures, while keeping
topic variety (DECISIONS D-013). Page numbers are physical PDF pages, 1-based.

| Doc | Chapters | PDF pages | Pages |
|---|---|---|---|
| 30B General | 1 Safety, Ground Operations & Servicing; 6 Weight & Balance; 7 Materials, Hardware & Processes; 8 Cleaning & Corrosion Control; 9 Fluid Lines & Fittings; 10 Inspection Concepts & Techniques | 22–49, 212–415 | 232 |
| 31B Airframe | 4 Metal Structural Repair; 9 Electrical System; 12 Hydraulic & Pneumatic Power; 13 Landing Gear; 14 Fuel Systems; 15 Ice & Rain Protection; 17 Fire Protection | 163–276, 417–519, 680–911, 973–992 | 469 |
| 32B Powerplant | 4 Ignition & Electrical; 7 Propellers; 8 Engine Removal & Replacement; 9 Engine Fire Protection; 10 Engine Maintenance & Operation; 11 Light-Sport Aircraft Engines | 160–230, 287–458 | 243 |
| **Total** | 19 chapters | | **944** |

## Composition (from the profile of the selected chapters)

Counts come from `python -m scripts.profile_pdfs`, which uses regular expressions over the
PyMuPDF text layer. Parsed element counts follow in the next section.

| Doc | Figure captions | "Figure x-y" references | Numbered steps (regex) | Advisories (Note/Caution/Warning) |
|---|---|---|---|---|
| 30B | 290 | 598 | 404 | 23 |
| 31B | 818 | 1,709 | 467 | 42 |
| 32B | 351 | 744 | 494 | 34 |

## Parsed element store

From `python -m scripts.parse_report` (`results/parse_report.md`), after the parse job and the
structure rules (DECISIONS D-014, `docs/PARSE_INSPECTION.md`).

| | 30B | 31B | 32B | Total |
|---|---|---|---|---|
| Pages | 232 | 469 | 243 | 944 |
| Elements | 4058 | 5997 | 3447 | 13502 |
| Figures | 231 | 773 | 332 | 1336 |
|   with caption | 230 | 773 | 327 | 1330 |
| Tables | 59 | 32 | 21 | 112 |
|   with caption | 55 | 31 | 21 | 107 |
| Table rows | 607 | 365 | 298 | 1270 |
| Captions | 286 | 804 | 348 | 1438 |
|   not linked | 5 | 0 | 0 | 5 |
| Procedures | 17 | 32 | 29 | 78 |
| Procedure steps | 100 | 167 | 183 | 450 |
| Advisories (NOTE/CAUTION/WARNING) | 11 | 32 | 22 | 65 |
|   attached to a procedure | 0 | 5 | 2 | 7 |
| Figure/table refs detected | 340 | 936 | 416 | 1692 |
|   resolved | 338 | 936 | 416 | 1690 |
|   resolved % | 99.4 | 100.0 | 100.0 | 99.9 |
| Printed page labels | 232 | 469 | 243 |  |
| Docling seconds | 212.2 | 291.1 | 124.1 |  |

## Known properties and limitations

- **Tables are numbered as figures.** The handbooks contain no "Table x-y" labels: a table
  is captioned "Figure 9-20. Flared fitting data". Retrieval and citations therefore use
  figure labels for tables too, and the reference resolver falls back from table to figure.
- **Advisories are sparse.** The selected pages hold 99 lines that start with a Note/Caution/Warning
  label. 65 are advisory blocks in the body text and became `warning` elements (NOTE 45,
  CAUTION 13, WARNING 7). The other 34 are labels drawn inside figures or tables (callouts,
  table footnotes). Many cautions are written into ordinary prose ("Never apply compound to the
  faces of the fitting…") without a label. Warning-type questions are limited to the labelled
  advisories, and each one uses a real advisory.
- **Fractions are printed as glyphs** (³⁄₁₆, 1⅛). They are normalized to ASCII ("3/16",
  "1-1/8") during parsing. The PDF text layer itself has some errors. For example, the first
  row of Figure 9-20 (30B p365) reads "1¹⁄8" for a -2 fitting, which is 1/8 inch. Gold answers
  avoid cells like this.
- **Figure text is vector text.** Labels inside figures (part numbers, callouts) are in the
  text layer and are kept as `inner_text` on figure elements. Photographs carry no text, so
  for those the VLM description is the only text.
- **Many numbered lists are not procedures** (lists of types, requirements, safeguards). A
  verb heuristic separates them (DECISIONS D-014). It can be wrong when a procedure's steps
  start with a noun.
- **Domain:** general aviation maintenance training material, not an aircraft-specific
  maintenance manual. Values are typical or example values that the handbooks themselves
  tell readers to check against the manufacturer's data.

## Runtime of the long jobs

Measured on this machine (RTX 5080 16 GB, Windows 11). Every job can be stopped and resumed
(README, "Long jobs: stop & resume"). The table is generated by
`python -m scripts.estimate_runtime --write-card` from `results/runtime_estimates.json`.

<!-- runtime-table:start -->
| Stage | Items | s/item | Est. hours | How measured |
|---|---|---|---|---|
| `describe_figures` | 1336 | 1.543 | 0.57 | real run(s): 34.4 min wall clock for 1336 items, setup included, 2026-12-18 |
| `embed_images` | 1336 | 0.128 | 0.05 | real run(s): 2.9 min wall clock for 1336 items, setup included, 2026-12-18 |
| `embed_text` | 9965 | 0.019 | 0.05 | real run(s): 3.1 min wall clock for 9965 items, setup included, 2026-12-18 |
| `parse` | 101 | 6.287 | 0.18 | real run(s): 10.6 min wall clock for 101 items, setup included, 2026-12-18 |
<!-- runtime-table:end -->
