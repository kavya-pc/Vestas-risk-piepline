# STRETCH.md — What I Would Build Next (1-Week Roadmap)

1. **Automated Section Discovery (`src/discover.py`):**
   - Parse PDF Table of Contents (`doc.get_toc()`) and run lightweight heading/keyword scoring to automatically locate principal-risk and double-materiality sections across diverse reporting frameworks (EU CSRD/ESRS, UK Annual Reports, US 10-K Item 1A) without manual page ranges.

2. **Governance Cadence & Emerging Risk Metadata (Answering All Portfolio Queries):**
   - Extend `src/schema.py` to capture `governance_review_cadence` (e.g., semi-annual Board/Audit Committee reviews from p. 50) and `is_newly_elevated` flags (e.g., newly added reporting scope items like Cyber Security on p. 118) to directly power the analyst database queries from the brief.

3. **Two-Stage Extract -> Enrich Architecture for Larger Scopes:**
   - Split extraction into Stage 1 (per-section risk discovery) and Stage 2 (cross-document mitigation linking + semantic deduplication) so pipelines scale cleanly when topical deep-dive sections span 40+ pages.

4. **Relational Persistence + Year-over-Year Diff Engine:**
   - Persist `ReportRiskExtraction` JSON into Postgres (`companies`, `reports`, `risks`) with embedding/BM25 hybrid search and an automated YoY diff job (e.g., Vestas 2024 vs. 2025) that flags newly elevated, downgraded, or re-categorized risks for compliance alerts.

5. **Analyst Review Queue & Eval Expansion:**
   - Expand `evals/golden_dataset.json` to 5–10 companies across energy/industrials, refine prompt instructions for 100% mitigation keyword coverage, and route records failing deterministic `source_quote` grounding to a lightweight review UI.
