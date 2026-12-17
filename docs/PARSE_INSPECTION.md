# Parse inspection (Phase 2)

## How the inspection was done

Each page was checked by eye. It was rendered next to the same page with the element boxes,
types, ids, heading levels and figure labels drawn on top:

```
python -m scripts.inspect_pages --random 12 --dpi 64      # seed 1234
python -m scripts.inspect_pages --pages 30B:267 30B:314 31B:829
```

The images are written to `data/parsed/inspection/` and are not committed. The counts in this
document come from `python -m scripts.parse_report` (`results/parse_report.md`).

## Random sample (seed 1234): 10 pages read in full

| Page | Content | Result |
|---|---|---|
| 32B p311 (7-25) | 2 full-width figures, captions, 2 headings, 4 paragraphs | Correct: figures 7-38 and 7-39 linked to their captions; headings at L2; two-column reading order right. |
| 31B p682 (12-3) | Prose, 4 headings (L2 and Times Bold-Italic L3), bullet list | Correct. The bullets are kept as paragraphs (unnumbered). |
| 30B p303 (7-59) | 2 figures beside the text column, 4 L3 headings | Correct. Fractions are normalized in the text ("1/32-inch increments", "3/32 inch"). |
| 30B p29 (1-8) | Red L1 "Tie-Down Procedures", L2 and L3 headings, numbered steps 1–4 | Correct: steps 1–4 grouped as one procedure (imperative verbs). |
| 32B p341 (8-14) | Prose, 2 L2 headings, figure 8-13 | Correct. |
| 30B p219 (6-8) | Weight and balance table (Figure 6-12) with a title band | Table and caption correct. **Found:** the title band was glued onto every column header, so each row was several hundred characters of repeated header. **Fixed:** full-width title rows are now kept as a table title (10 tables affected). |
| 32B p168 (4-9) | 3 figures (4-14, 4-15, 4-16), 2-item numbered list | Correct. The list ("Through the closed breaker points…") is correctly *not* a procedure. |
| 31B p979 (17-7) | Fire zone list (Class A–X), figure 17-8 | Mostly correct. The italic, non-bold subhead "Discrete Function" gets the default level L2 because its style is not in `heading_styles`. This is minor and was left as is. The fire-zone items are not split into separate paragraphs when they are not numbered in the PDF. |
| 30B p269 (7-25) | Heat-treatment table with a two-row header (Figure 7-8), 7 headings | Correct. Headers combine both rows ("Precipitation Heat-Treatment / Time of Aging"), and multi-line cells are kept ("1-2 hours or 8 hours"). |
| 31B p827 (14-4) | 2 large labelled diagrams, 2 L3 headings | Correct. The callout labels are in `inner_text` ("Heater muff", "Carburetor heat valve" …). |

Two more pages of the sample (30B p276, 32B p447) were rendered but not studied in full detail.

## Targeted checks and the fixes they led to

| Problem found | Where | Fix | Result after the fix |
|---|---|---|---|
| Docling linked stacked-table captions to the *next* table | 32B p210 (Figures 4-83, 4-84, 4-85) | Linking now prefers the caption directly below, then Docling's link, then the nearest caption | All 3 correct. A unit test reproduces this page. |
| The same region came out as both a picture and a table, and the caption went to the picture | 30B p267, p314; 31B p829 (10 cases) | IoU ≥ 0.9 means one object: the table is kept and inherits the caption and inner text | 107 of 112 tables now have a caption (was 93) |
| A table inside a composite figure was left without a caption | 30B Figure 10-1 (TCDS, 4 tables) | A table that lies inside a figure takes that figure's label | Fixed |
| Two side-by-side captions were merged into one | 31B p237, p770, p849, p850; 32B p446 | Split at the column gutter; each half's text re-read with PyMuPDF | 5 captions split. Figure 4-151, 13-71, 14-44, 14-46 and 11-19 now resolve. |
| A stray number before a caption ("65 Figure 10-37.") | 32B p391 | A short prefix before "Figure x-y." is stripped | Fixed |
| References to panels ("Figure 9-17A") did not resolve | 56 references | The resolver falls back from panel A/B/… to the parent figure | Resolved references rose from 97.6% to 99.6%. That count also included table-row text; the report now counts prose, steps and advisories only, where 1,690 of 1,692 resolve (99.9%) after all fixes. |
| Multi-page "(continued)" figures and tables shared a label | 30B Figure 10-1; 31B 4-173; 32B 10-52, 10-75 | Each later part gets `meta.continuation_of`; the resolver points to the first part | Expected behaviour, recorded |
| Numbered lists that are not procedures became steps | 31B p181 (drill bushing types), 32B p434 (light-sport requirements), 30B p350 (safeguards) | Imperative-verb test on each numbered run | The other lists are paragraphs with `list_number`. |
| Definition and explanation lists still passed the imperative test ("Open wiring-any wire…", "Charge rate (higher…)", "If the source maintains…, any variation…") | 32B p213, 31B p438, 31B p484, 30B p394–395 | A conditional opener counts only if an imperative verb follows the comma; "Term-definition" and "Term (explanation)" items and items with a copula or modal in words 2–4 are not instructions | 78 procedures with 450 steps (was 82 / 471); regression cases in `tests/test_structure.py` |
| A bulleted list set as a table had its first item taken as the header, so every row read "Avgas: …" | 30B p227, p231, p235 (weight-and-balance example values) | If the only header row matches the body in shape (same bullet, or the same value-with-unit pattern in at least half the body cells), it is treated as data and the headers are left empty | 3 tables fixed; each row now reads as its own item. Test: `test_header_row_that_is_data` |
| A step split by a page break | 31B p181–182 (step 6) | Continuation merge (lower-case start, no closing punctuation) | Fixed; `meta.continued` keeps the second box |
| Printed page labels missing (Docling puts footers in its furniture layer) | all pages | Read with PyMuPDF from the bottom margin | 944 of 944 pages have a label |

## What remains (known and accepted)

- **1 figure without a caption** (30B p299, a rotated full-page rivet chart). Its caption is
  rotated beside the picture and Docling dropped it. The 2 references to "Figure 7-35" are
  therefore unresolved (2 of 1,692).
- **5 tables without a caption.** They are small inline data blocks with no caption in the PDF
  (for example the weight-and-balance example values "Avgas 6 lb/gal", 30B p227).
- **34 advisory labels drawn inside figures or tables** (callouts reading "CAUTION",
  "WARNING SYMBOL", table footnotes "Note 1:"). They are not `warning` elements. Their text is
  still searchable through `inner_text` or the table text. All 65 advisories set in body text
  were found. This was checked against a regex over the PDF text layer of every selected page
  (scratch script `warn_gap.py`, 65 hits, 0 misses in body text).
- **Advisories in prose procedures.** Many procedures are written as unnumbered imperative
  paragraphs with inline cautions (for example 32B p313, propeller installation). Only 7 of the
  65 advisories sit inside a numbered procedure. The graph (Phase 4) therefore also links an
  advisory to its section and to the paragraphs around it, so `graph_expand` can still bring
  it in.
- **Interleaved two-column text in one paragraph** (31B p984, para-001, discharge indicators).
  Docling read across both columns, so the paragraph mixes two sentences line by line. It is
  the only case found; it is left as is and kept out of the QA gold evidence.
- **Advisories that introduce a list.** A warning ending in ":" (32B p347, "accomplish the
  following before moving the propeller:") holds only its lead-in sentence; the precautions
  are the bullet paragraphs that follow it. The graph (Phase 4) attaches those paragraphs to
  the warning so that retrieving one brings in the rest.
- **Heading levels for unlisted styles.** Headers in a font not listed in `heading_styles`
  get level 2 (for example the italic, non-bold "Discrete Function", 31B p979).
