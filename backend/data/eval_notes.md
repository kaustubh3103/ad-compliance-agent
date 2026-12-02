# Evaluation Notes

Final cascade system (quick check → investigator agent) on `eval_set.json`:
16 hand-written, clear cases (8 violating, 8 clean). Script: `backend/scripts/evaluate.py`.
Model: `gpt-4.1-mini` (quick check and investigator). Run date: 2026-12-03.
`eval_results.json` holds the full output of the latest run (run 3).

## Results over 3 runs

| Metric | Run 1 | Run 2 | Run 3 | Range |
|---|---|---|---|---|
| F1 | 0.933 | 0.933 | 1.0 | 0.933 – 1.0 |
| Precision | 1.0 | 1.0 | 1.0 | 1.0 – 1.0 |
| Recall | 0.875 | 0.875 | 1.0 | 0.875 – 1.0 |
| % decided by quick check alone | 37.5 | 37.5 | 37.5 | 37.5 – 37.5 |
| % issues grounded | 100.0 | 71.4 | 77.8 | 71.4 – 100.0 |
| Avg latency per case (s) | 9.39 | 8.97 | 8.59 | 8.59 – 9.39 |
| Avg tokens per case | 5731 | 5751 | 5366 | 5366 – 5751 |
| Mismatches | 1 (V5) | 1 (V6) | 0 | |

- No false positives in any run (precision 1.0): clean videos were never flagged.
- The 6 clean cases without sponsorship signals were always decided by the quick check alone
  (~2.5 s each); escalated cases take 11–16 s and ~5 tool calls.
- Run 1's grounding was recomputed from its saved results after the grounding check was fixed
  (stitched multi-segment quotes are now split and each piece checked).

## Known limitations

1. **V5 – disclosure in the wrong language (run 1).** The investigator decided the video was the
   brand's own ad, although the channel is "OutdoorOlly", not the brand "TrailPro". It also missed
   the FTC guide rule that the disclosure must be in the same language as the endorsement (p5);
   its only `search_rules` query was generic. Kept as a known failure.
2. **V6 – endorsing an untried product (run 2).** The investigator only checked the disclosure
   ("sponsored by SleepWell" at the start) and ignored "I haven't actually slept on it yet"
   (FTC guide p6). Shows the agent can stop after the first rule type it checks.
3. **Evidence is sometimes not a pure quote.** In runs 2–3, some issues mix a real quote with the
   model's own words (e.g. `'#sp #collab at 00:02 on screen and in description'`). They count as
   ungrounded by design: evidence must be word-for-word video text (the timestamp has its own field).
4. **Run-to-run variation.** Results change between runs even at temperature 0 (see the table and
   the GlowCo case in `reference_runs.md`). Numbers from a single run should not be reported alone.
5. **Summary text after human review.** When a reviewer rejects issues, the `final_report`
   summary (written before the review) can still mention them. The issue list is correct, and the
   appended "[Human review: N approved, M rejected]" note explains the decision.
6. **Quick check evidence check is strict.** It needs the evidence as one unbroken piece of video
   text, so a real quote the model stitched across segments/lines is flagged as "evidence not
   found" and escalated unnecessarily. This costs an extra investigation, never a missed violation.
7. **Small, self-written test set.** 16 clear cases written by the same people who wrote the
   prompts; borderline cases are deliberately excluded. Real videos will be harder.
