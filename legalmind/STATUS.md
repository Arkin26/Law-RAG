# Project Status

**Current phase:** All phases implemented (1–5)

**Tests:** `pytest tests/ -v` → **25 passed, 2 skipped** (~30s)

| Phase | Tests | Status |
|-------|-------|--------|
| Phase 1 — Scaffold & Infrastructure | 5/5 | Complete |
| Phase 2 — Document Models & DB | 5/5 | Complete |
| Phase 3 — PDF Ingestion Pipeline | 6/6 | Complete |
| Phase 4 — Query Pipeline & Streaming | 6/6 | Complete |
| Phase 5 — Production Readiness | 3/5 pass, 2 skipped | Complete (Docker tests opt-in) |

**Skipped (opt-in):** `test_1` and `test_2` in `test_phase5.py` — run with `RUN_DOCKER_TESTS=1` (~20–40 min first build).

**Before deploy:**
- [ ] Set real `GROQ_API_KEY` in `.env`
- [ ] Download sample legal PDFs into `storage/pdfs/sample_docs/` (optional)
- [ ] Run `RUN_DOCKER_TESTS=1 pytest tests/test_phase5.py -v` to verify Docker image
