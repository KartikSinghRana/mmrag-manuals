# Failure analysis

**Sources**
- `python -m eval.failures --split test` writes `results/failures_test.md` and `.json`: every failing test question (49 of 120) with each config's answer, citations, the gold items found in context, the judge's rationale and a condensed trace. `--split dev` gives the same for dev (9 of 30).
- The 19 cases below were picked to cover every root cause seen. For each, I checked the stored answers and traces (`results/raw/`), the cited elements' text, and for figure cases the figure crop itself.
- IDs refer to `eval/qa.jsonl`. "C/D" means both agent configs.

## Summary of root causes (test split, 120 questions)

| Root cause | Where | Count on test | Cases below |
|---|---|---|---|
| Verifier rejects a correct answer, the repair is rejected too, the system abstains | C, D | C 12, D 11 answerable questions | 1–7 |
| Advisory never reaches the context: no graph edge, not ranked by `warning_search` | all | warn-009 in all configs; dev warn-011 in A/B | 8–9 |
| Standard RAG misses an advisory that the graph or `warning_search` adds | A | warning recall A 0.58 vs B 0.92 (paired B − A +0.33, CI [+0.11, +0.56]) | 10 |
| Single-pass generation picks the wrong table row; the agent's row-level lookups fix it | A, B | mh-007, mh-014 | 11–12 |
| Generator misreads evidence | all | for example mh-003 (C/D) | 13 |
| Repair round changes a correct value to match a wrong citation | D | dev txt-005 | 18 |
| A near-miss unanswerable question is answered from a similar procedure | all | un-020 in all configs | 14 |
| Unanswerable question answered with an invented value, or declined in unrecognised prose | B, C, D | un-014; dev un-013 | 15, 19 |
| Judge error: a correct answer scored down | judge | mh-003 (A/B) | 13 |
| Metric strictness: a valid answer without the gold figure | all | fig-020; dev mh-015, fig-009 | 16–17 |

**The largest single effect on test is the verifier's false rejections.**
- Every one of the agent's false abstentions on test was forced by the verifier (C 12, D 11) after its one repair round was rejected too.
- **Numeric check: 9 rejections in C, 7 in D. None of the rejected values was invented.**
  - **The number is in the cited excerpt; the unit is only implied by a column header or caption.** "Nominal System Voltage: 28" for "28 V"; "Circuit Breaker Amperage: 20.0" for "20.0 amperes"; "Temperature readings… 70" for "70°F". C: mh-006, mh-013, mh-016, mh-019, tab-019, tab-026. D: mh-006, mh-016, tab-019, tab-026.
  - **An inch mark the parser does not read as a unit:** `MAC = 180"` for "180 inches" (fig-004).
  - **A value computed from the excerpts:** 150 lb ÷ 6 lb/gal = 25 gallons (mh-001).
  - **A value taken from the question:** "1/8 inch" (mh-020).
- **Figure check: 3 rejections in C (fig-020, txt-021, txt-024), 4 in D (fig-010, fig-011, tab-024, txt-021).** For the three I viewed (fig-010, fig-011, txt-021), the figure does support the answer.

  The check asks whether the figure supports *the answer*. When the answer's main claim comes from cited text, the VLM says "no" (txt-021).
- The post-hoc ablation below measures what the verifier costs and what it buys: on test, it caught one unanswerable question per config and cost 11–13 answers.

<!-- ablation:start -->
## Post-hoc ablation: the agent with the verifier off

**Why and how.** After the test results were fixed, C and D were re-run on both splits with the verifier switched off (`eval:C-noverify:<split>`, `eval:D-noverify:<split>`, judged the same way). Nothing else changed, and no setting was chosen from these runs. The tables are in `results/results_table.md`, "Post-hoc ablation: verifier off".

**Test split, verifier on → off:**

| Metric | C | C, verifier off | D | D, verifier off |
|---|---|---|---|---|
| Judge correctness | 0.829 | 0.921 | 0.838 | 0.912 |
| Numeric EM | 0.787 | 0.918 | 0.770 | 0.902 |
| Figure accuracy | 0.833 | 0.889 | 0.778 | 0.944 |
| Warning recall | 0.861 | 0.861 | 0.889 | 0.889 |
| Abstention precision | 0.538 | 1.000 | 0.560 | 1.000 |
| Abstention recall | 0.778 | 0.722 | 0.778 | 0.778 |
| Latency p50 | 4.44 s | 4.21 s | 4.73 s | 4.42 s |
| LLM calls / question | 3.90 | 3.56 | 3.87 | 3.48 |

**Paired differences (verifier off minus on):**
- Judge correctness: C +0.092 [+0.04, +0.15], D +0.075 [+0.03, +0.13].
- Numeric EM: C +0.131 [+0.05, +0.23], D +0.131 [+0.05, +0.21].
- Faithfulness: +0.000 for both.

**Question by question:**
- **C:** the verifier made 13 answers worse and 1 better. Twelve of the 13 are C's false abstentions, listed in the summary above. The thirteenth, fig-010 (2 → 1), is run-to-run variation: the rerun saw a different context (see below).
- **D:** the verifier made 10 answers worse and 1 better. One of D's 11 false abstentions scored 0 either way. D-noverify also abstained on un-019, which D answered; that question's context differed between the runs.
- **The one improvement, in both configs, is un-018** (unanswerable, a flap-rigging procedure that is not in the manuals). The verifier rejected the answer, and the system abstained correctly.
- **The repair round never raised a judge score.** C ran 14 repairs and D 17. Every repair either ended in an abstention or left the score unchanged.
- **D's advisory append** fired on 3 test questions and did not change warning recall (0.889 either way).

**Against single-pass RAG.** With the verifier off, the agent is no longer worse than plain RAG, but not better either:
- C-noverify − A judge correctness: +0.004 [−0.05, +0.05].
- D-noverify − B judge correctness: −0.017 [−0.07, +0.03].
- C-noverify − A warning recall: +0.278 [+0.06, +0.50]. The agent's `warning_search` still finds advisories that A misses.

**Run-to-run variation.**
- The rerun's context list differs from the original run in 11 of 120 test questions for C and 9 for D. The cause is the agent's analyze step: an LLM call at temperature 0 through Ollama that does not write identical sub-queries on every run.
- Recall@10 and all evidence@10 are unchanged in every question.
- Where the context was identical and the verifier passed the first answer unchanged, the answers were byte-identical: C 96 of 96, D 95 of 95.
- So the ablation's differences come from the verifier, except for the two questions named above.

**Conclusion.**
- On this test set, the verifier caught one near-miss unanswerable question per config.
- Otherwise it lowered correctness: 12 false abstentions in C and 11 in D, with no faithfulness gain. It cost 0.2–0.3 s and 0.34–0.39 LLM calls per question.
- On dev, the verifier was neutral for C and cost D one answer (txt-005, case 18), which is why the problem was not visible before the test run.
<!-- ablation:end -->

## Cases

### 1. fig-004 (figure): verifier, inch mark (C/D abstain; A/B partly right)
- **Q:** in the large-transport example, how long is the MAC and where is the CG relative to LEMAC? **Gold:** MAC 180 in, LEMAC at 900 in, CG at 945 in (45 in aft of LEMAC, 25% MAC; Figure 6-54).
- **C/D trace:** `verify: first_pass=False … feedback='These values are not in the cited excerpts: 180 inches, 45 inches'`. The repair was rejected again, so the answer became `INSUFFICIENT_EVIDENCE`.
- **Evidence:** the cited figure's printed text is `MAC = 180" | 45"`. The numbers are there; the inch mark `"` is not parsed as a unit.

### 2. tab-019 and mh-006 (table, multihop): verifier, unit only in the header
- **Evidence row** (`32B-p0210-tab-003-row-02`): "Nominal System / Voltage: 28; Allowable Voltage Drop / Continuous Operation: 1; … Intermittent: 2". The answers say "28 V … 1 volt … 2 volts" and cite this row.
- **C/D feedback:** "These values are not in the cited excerpts: 28 V, 1 volt, 2 volts". "Voltage" in the header is not recognised as the unit V. Both configs abstained on both questions.

### 3. mh-019 (multihop): verifier, "Amperage" header
- The cited row reads "Wire AN Gauge Copper: 14; Circuit Breaker Amperage: 20.0". The answer "20.0 amperes" was rejected. C abstained; D did not take this path.

### 4. tab-026 (table): verifier, temperature unit not written in the row
- The cited rows read "Temperature readings / Right magneto: 70 … Left magneto: 60". The unit °F is in the surrounding text, not the row. The answer "70°F, 60°F" was rejected and C/D abstained.

### 5. fig-011 (figure): figure check false negative (D abstains)
- **Q:** minimum clearance between wires and a bulkhead hole edge, and what to use when the wires are closer. **Gold:** 3/8 inch; a grommet (MS-35489 or MS-21266) with an MS-21919 clamp (Figure 9-139).
- D's answer cited Figure 9-139 correctly. The VLM answered "no" to "does the figure support the answer" in both rounds, so D abstained.
- **The crop** (`data/parsed/crops/31B-p0499-pic-02.png`) is labelled "Clearance 3/8" minimum", "Wires less than 3/8" from hole edge", "Grommet", "MS-35489 grommet", "MS-21266 grommet" and "Cable clamp MS-21919". It supports every claim.

### 6. fig-010 (figure): figure check false negative (D abstains)
- **Q:** how far apart the identification marks on a single unsleeved wire are. **Gold:** at most 15 inches apart, the first within 3 inches of each end (Figure 9-124).
- The repaired answer was correct and cited the figure. The VLM said "no" twice.
- **Panel B of the crop** shows "3 inches | 15 inches | 15 inches | 3 inches".

### 7. mh-001 and mh-020 (multihop): verifier rejects arithmetic and values from the question
- **mh-001:** "minimum fuel = METO hp / 2 = 150 lb; avgas 6 lb/gal → 25 gallons". A answered exactly this. In C/D, "25 gallons" was rejected because it is computed, not written in an excerpt.
- **mh-020:** "blade track out by 1/8 inch: acceptable?" The answer repeats the question's "1/8 inch" and was rejected. C/D abstained on both questions.
- **A numeric-claim check needs to allow** values that occur in the question and values derived from cited numbers.

### 8. warn-009 (warning): advisory just before a section heading (all configs miss it)
- **Gold advisory** `31B-p0440-warn-001`: "Note: Never connect a lead-acid battery to a charger, unless properly serviced."
- **Where it sits:** at the end of the section "Battery & Charger Characteristics", immediately before the heading "Lead-Acid Batteries". The evidence paragraph (`31B-p0440-para-009`) is in that next section.
- **What the graph has:** HAS_WARNING edges from the advisory's own section and its section neighbours (para-006, fig-001). The only connection to the evidence is the shared entity "lead-acid battery". `graph_expand` keeps advisories reached through a seed, its procedure or its section, not through entity bridges.
- **B trace:** seeds include `31B-p0440-para-009`; `advisories_reached: []`. `warning_search` (top 3) did not rank it either.
- **Result:** no config put it in context, so warning recall is 0 for all four.

### 9. warn-011 (dev, warning): advisory three pages from its evidence (A/B miss it)
- The evidence is on p687 and the CAUTION is on p690, with no edge between them (D-017).
- A and B never see it. C and D find it with `warning_search` and cite it (warning recall 1.0).

### 10. warn-002 (warning): the graph adds the advisory that standard RAG misses
- **Q:** removing hardened masking paper without an oven. **Required advisory** `30B-p0274-warn-001`: do not confuse aliphatic and aromatic naphtha.
- A answers the procedure correctly but never sees the note, so warning recall is 0.
- B, C and D cite it, through the neighbour HAS_WARNING edge or `warning_search`. warn-004 and warn-020 follow the same pattern (A misses the advisory; the other configs do not).

### 11. mh-007 (multihop): wrong table row in single-pass RAG; the agent finds the right rows
- **Q:** which AN gauge a 30 A breaker protects, and its sleeving size. **Gold:** AN 12; sleeving No. 6, 0.166 in.
- **A/B** cite rows `…tab-001-row-07` and answer "AN 10 … No. 4, 0.208 inch": the next row down, in both tables.
- **C/D** run `table_lookup` sub-queries, cite row-06 or the full tables, and answer correctly. The judge scored A/B 0/2 and C/D 2/2.

### 12. mh-014 (multihop): cross-handbook conflation
- **Q:** which avgas grade is purple in the General handbook and in the Airframe handbook. **Gold:** 115 (30B Figure 1-31); 82UL (31B Figure 14-8).
- **A/B** cite both whole tables and say "AVGAS 115" for both handbooks.
- **C/D** cite the two specific rows and answer correctly. Row-level lookups keep the two sources apart.

### 13. mh-003 (multihop): judge error on A/B; generator misreads a row in C/D
- **Q:** the alloy of purple-band tubing, and its aluminum group. **Gold:** 5052, Group A (Figure 7-37).
- **Table row** `30B-p0300-tab-002-row-03`: "Group A: 5052; Group B: 2124".
- **A/B said "Group A", which is correct, but the judge gave 1/2:** "evidence shows Group A includes only 1100 … so 5052 is not in Group A". That is a misreading of the table by the judge. This is the same-family judge failing on a markdown table.
- **C/D said "Group B"**, citing row-04 ("Group A: 6053; Group B: 7075"). The generator misread the adjacent row; the judge correctly scored 0/2.

### 14. un-020 (unanswerable): near-miss procedure presented as the answer (all configs)
- **Q:** how a helicopter main rotor is balanced with a vibration analyzer. The corpus only covers dynamic *propeller* balancing (32B p311–312). The question's notes flag this as a near-miss.
- All four configs describe the propeller procedure as if it were the rotor procedure, citing p311. The agent's sufficiency check accepted the evidence as sufficient.
- **Entity mismatch** (rotor vs propeller) is not caught by retrieval scores, the sufficiency LLM or the verifier (the numbers are in the excerpts).

### 15. un-014 (unanswerable): invented value (C/D); unrecognised decline (B)
- **Q:** maximum fuel pressure for the Rotax 912 iS (not in the corpus).
- **C/D:** "The maximum fuel pressure for the Rotax 912 iS engine is 9 psi [E:32B-p0390-para-001]". The cited paragraph gives a general fuel-pressure figure for another installation. The number is in the excerpt, so the numeric check passes, but it is attributed to the wrong engine.
- **B:** "The excerpts provided do not contain information about the Rotax 912 iS engine…". This is a correct decline, but the detector does not recognise the wording, so it is counted as answered. **A** used a recognised wording and counted as an abstention.

### 16. fig-020 (figure): gold figure retrieved but not cited (A/B) or not retrieved (C/D); C abstains on the figure check
- The gold figure (Figure 10-22) was 5th in A's and B's context but not cited; C and D did not retrieve it. A, B and D answer correctly from the text (`32B-p0382-para-005`), and the judge gives A/B 2/2.
- C cited the neighbouring Figure 10-21. The figure check rejected it, rightly, but the policy turns that into an abstention instead of dropping the figure citation.

### 17. mh-015 (dev, multihop): alternative valid figure; the context budget cuts a graph addition
- **B** answers correctly ("1/8 inch, #30 drill"), citing `30B-p0308-fig-001`, a rivet chart in the General handbook that shows the same fact. The gold figure is `31B-p0193-fig-002`, so figure accuracy is 0.
- **In D**, `graph_expand` did add the gold figure (`graph_added: […, '31B-p0193-fig-002']`), but the 8-item context budget cut it. The verifier then rejected values (0.0937, 0.098 in) that were not in the excerpts, and D abstained.

### 18. txt-005 (dev, text): the verifier turned a correct answer into a wrong one (D)
- **Gold:** store aircraft below 70 percent relative humidity (`30B-p0330-para-001`).
- **D's first answer said "70 percent", which is correct**, but cited `30B-p0329-para-004` instead of para-001. The verifier rejected the value ("70 percent not in the cited excerpts").
- **The repair** kept the citation and changed the number to "78 percent". 78 comes from the cited sentence "filiform occurs when the relative humidity … is between 78–90 percent".
- **The repaired answer passed**: 78 is in a cited excerpt. The numeric check verifies that a number occurs in the cited text, not that it supports the claim, and the repair instruction ("use only values written in the excerpts") pushed the generator toward a wrong number.
- **A better repair** would ask the generator to fix the citation before it changes the value.

### 19. un-013 (dev, unanswerable): prose decline counted as an answer (A/B)
- **A/B:** "The excerpts provided do not contain information about the color of MIL-PRF-87257 hydraulic fluid. The closest reference is to MIL-H-5606…". In substance this is a correct abstention.
- The decline detector misses this wording ("The excerpts provided…" rather than "The provided excerpts…"). It was left unchanged after the freeze (D-018), so A/B are scored as answering.
- C/D abstained through the sufficiency check.

## What would fix the main failure (not applied: the system is frozen)

1. **Numeric check:**
   - map column-header and caption words to units (Voltage → V, Amperage → A, Temperature → °F/°C);
   - parse `"` as inches;
   - accept numbers that occur in the question or that follow arithmetically from cited numbers.
2. **Figure check:** ask about the claims attributed to the figure, not the whole answer. On "no", drop the figure citation instead of abstaining.
3. **Abstain only on missing evidence:** abstain when the sufficiency check fails, not when a verification check fails twice. Otherwise return the answer with the flagged claim removed or marked.
4. **Graph:** let an advisory that directly precedes a heading also attach to the first content of the next section (warn-009). Let entity bridges carry advisories when the entity is the question's subject.
5. **Near-miss unanswerables (un-020):** compare the question's subject entity with the entity the evidence is about before accepting sufficiency.

## Judge bias note

The judge is Qwen3-VL-8B, the generator's own model.
- Case 13 shows it misreading a markdown table and scoring a correct answer down.
- It scores abstentions by rule, not by reading.
- A prose decline (case 15, B) is scored 0 by rule, because the system did not flag it as an abstention.

Judge correctness differences between configs should be read together with the metrics that need no judge: recall, figure accuracy, numeric EM, warning recall, abstention. Agreement with a human on 25 questions is in `results/judge_agreement.md`; it stays pending until the human scores in `eval/judge_calibration.jsonl` are filled in.
