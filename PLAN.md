# PLAN.md — Structured Risk Intelligence Pipeline (V1 Slice)

## 1. Product Context & Users
We are building the core extraction slice for a structured risk intelligence database serving **asset managers** (portfolio risk monitoring, peer benchmarking) and **compliance teams** (regulatory and ESG due diligence).

* **Primary V1 User:** Internal research analysts who review, verify, and approve extracted risk records before publishing them to our central database—replacing slow, inconsistent manual reading across 200+ annual reports per quarter.
* **Rough Product Surface (To Revisit in `DESIGN.md`):** Extracted records are emitted as validated JSON conforming to a relational schema (`companies`, `reports`, `risks`), designed to feed:
  * A scheduled/batch ingestion workflow for quarterly filings (exact batching and queue mechanics to be finalized after prototype cost/latency testing).
  * A queryable analyst/client UI and API supporting exact filtering, category aggregations, and page-level audit drill-downs.
  * Automated alerting (future) when newly elevated risks are detected.

## 2. V1 Optimization Target: Precision & Auditability
For this first slice (Vestas 2025 Annual Report), we optimize for **extraction correctness, schema consistency, and page-level provenance** over raw speed or minimum token cost:
* **Mitigating False Positives:** ESRS Double Materiality tables (pp. 71–74) interleave left-column environmental/social impacts (`+`/`-`) with right-column financial risks (`↓`) and financial opportunities (`↑`). V1 uses layout-aware routing (Vision for icon-dense tables, direct text for narrative/text pages) and strict schema/prompt rules to isolate actual financial and enterprise risks while minimizing leakage from opportunities (e.g., *Recyclable blades*) and immaterial/`N/A` items.
* **Verifiable Provenance:** Every extracted risk must include its section title, 1-indexed PDF page number, and a verbatim `source_quote` for automated grounding checks and analyst verification.

## 3. Key Assumptions
* **Targeted Scope in V1:** For this V1 slice, we scope the target disclosure sections from the brief (*Risk management* pp. 50–51, *Material IROs* pp. 71–74, plus supporting mitigation pages *Climate Change* pp. 85–87 out of pp. 85–92, and *Cyber Security* p. 118) rather than ingesting all ~190 pages.
* **Digital-Native PDFs:** Reports contain selectable text and vector layout structure, enabling lightweight layout inspection before invoking LLMs.
* **Single-Report Benchmark First:** Validating extraction quality and regression tests on Vestas establishes the baseline schema and eval harness before scaling to other issuers.

## 4. Explicitly Deferred (Future Work)
* **Automated Section Discovery Across Diverse Reports:** Automatically detecting risk sections in unseen corporate reports (e.g., via Table-of-Contents parsing, heading classifiers, or cross-jurisdiction templates like US 10-K Item 1A vs. EU ESRS) is deferred; V1 isolates page selection and layout routing in `src/` so automated discovery can be swapped in cleanly later.
* **Multi-Year, Governance Cadence & Cross-Company Trending:** Automated YoY diffing (2024 vs. 2025 deltas), cross-company entity resolution, and structured extraction of `newly_elevated` flags and `governance_review_cadence` metadata (e.g., quarterly Board/Audit Committee cadence on p. 50) are deferred to V2/`STRETCH.md`.
* **Production Ingestion & Serving Infrastructure:** Finalizing batch ingestion pipelines, human-in-the-loop review UI, hybrid semantic search, and alerting is deferred until after V1 validation.
