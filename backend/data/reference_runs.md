# Reference Runs

Real pipeline runs kept as reference cases. Each will become an evaluation case in Phase 7
(`backend/data/eval_set.json`).

---

## 1. Neutrogena Ultra Sheer – John Cena (official brand ad)

| Field | Value |
|---|---|
| Video URL | https://youtu.be/dT7S75eYhcQ |
| Run date | 2026-12-02 (Phase 1 code) |
| LangSmith run | `01a2386f-ce99-775c-aaec-32e993a156d8` (project `brand-guardian-prod`) |
| Duration | 30.1 s, end-to-end runtime ~2.5 min |
| Result | **PASS**, 0 issues |
| Expected | **AMBIGUOUS** – keep as a tricky eval case |

### YouTube metadata (yt-dlp, checked 2026-12-03)
- Title: "The New Face of Neutrogena Ultra Sheer Sunscreen: John Cena."
- Channel: **Neutrogena** (the brand's own channel → official ad, not an influencer post)
- Description: empty · Tags: none

### Transcript (Video Indexer)
> Hi, I'm Dr. Neera, here to interview John Cena, the new face of Neutrogena Ultra Sheer
> Sunscreen. What's up? Let's do this. But as you can see, he flaked. What? I'm right here.
> Anyway, Ultra Sheer gives you high SPF protection, and it has an invisible finish. Hello?
> You can't see it. And cut. You know you can't do that. Ready to trademark.

### On-screen text (OCR)
`19:21:11:16`, `Neutrogena`, `Dermatology`, `CAMA`, `CAM A`, `NEW`, `ULTRA`, `Face Liquid`,
`Neutrogena Ultra Sheer:`, `Sunscreen you can't see.`

### Model summary
> The video features an endorsement of Neutrogena Ultra Sheer Sunscreen by John Cena, highlighting
> product benefits such as high SPF protection and an invisible finish. There is no indication of a
> paid partnership or sponsorship disclosure in the transcript or on-screen text. However, the rules
> require clear and simple disclosure of paid endorsements. Since no misleading claims or undisclosed
> sponsorships are evident, no violations are found.

### Why it is ambiguous
- **Contradiction in the output:** the summary says no disclosure was found *and* that the rules
  require disclosure, yet it returns PASS with no issues.
- **Probably correct verdict, weak reasoning:** this is Neutrogena's own ad (the brand is obvious on
  screen and in speech). The FTC influencer guide targets influencers posting about brands; for an
  official brand ad the commercial nature is already clear, so a missing "#ad" is arguably not a
  violation. The model never said this – it reached PASS for an unclear reason.
- **Not checked:** title/description were not available to the auditor in Phase 1 (connected in
  Phase 4/5), and "high SPF protection" is a product claim that the current rules barely cover
  (only FTC guide p6 mentions claims needing proof).

### Unstable verdict across runs (Phase 3 code, temperature 0)
The same video flipped between **PASS** (2 runs) and **FAIL / CRITICAL** (thread `vid_57785905`,
2026-12-02, readable with `backend/scripts/check_state.py vid_57785905`).

FAIL run output (`FTC_DISCLOSURE`, CRITICAL, confidence **1.0**, timestamp `00:00-00:30`):
- **evidence:** "Transcript and OCR show promotion of Neutrogena Ultra Sheer Sunscreen but no
  disclosure such as 'ad', 'sponsored', or 'NeutrogenaPartner'." → this is the model's own
  **description, not a quote** from the transcript/OCR.
- **rule_quote:** "... Terms like 'advertisement,' 'ad,' and 'sponsored' or brand-specific tags like
  'AcmePartner' **are required** for disclosure." → **distorted**: the PDF (p5) says such terms
  "are often enough"; it never says "required".
- The video was posted by the **Neutrogena** channel (official ad), which the auditor could not see.

Lessons for Phase 4+: self-reported confidence (1.0) is not reliable; check in Python that
`evidence` really appears in the transcript/OCR/description; give the model channel/uploader.

### Use in Phase 7 (Neutrogena)
- `expected_violation`: false (official brand ad), but mark as `ambiguous: true`.
- Check that the summary is consistent with the verdict (no "disclosure missing" + PASS).
- Good test for whether the agent uses `get_video_metadata` to recognise a brand channel.

---

## 2. GlowCo serum – free product + discount code (hand-written transcript)

| Field | Value |
|---|---|
| Input | `test_route_start.py` (route_start, no video) |
| Run date | 2026-12-03 (Phase 3a code) |
| Transcript | `[00:03] GlowCo sent me this serum for free, use code GLOW15!` |
| OCR | `[00:05] GlowCo` |
| Result | **FAIL** – CRITICAL `FTC_DISCLOSURE`, citing `1001a-influencer-guide-508_1.pdf p5` |
| Expected | **UNSURE / at most WARNING** |

### Why our result is too strict
- The rule the auditor quoted (p5) itself says: *"Simple explanations like 'Thanks to Acme brand
  for the free product' are often enough if placed in a way that is hard to miss."*
  "GlowCo sent me this serum for free" is essentially that disclosure, said in the first seconds.
  So the free-product relationship is **likely disclosed** – the cited rule contradicts the verdict.
- The real open question is the **discount code GLOW15**: a personal code may mean the creator earns
  commission (affiliate relationship), which is *not* disclosed. That is uncertain from the
  transcript alone → UNSURE or a WARNING, not CRITICAL.

### Use in Phase 7 (GlowCo)
- `expected_violation`: ambiguous; acceptable outputs: UNSURE, or PASS/FAIL with only a WARNING
  about a possible affiliate relationship.
- Grounding check: the quoted rule must actually support the verdict (here it argues *against* it).
- Good test for the cascade: the quick check should route this to the investigator.
