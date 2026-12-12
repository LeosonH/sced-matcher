# Changelog
All notable changes to sced-matcher will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.3.1] - 2026-12-11
### Fixed
- A `.env` file is now read from the working folder and the folders above it. In 0.3.0 it
  was only found when it sat next to the installed package, so API keys in a project's
  `.env` were missed.

## [0.3.0] - 2026-12-11
### Changed
- Updated the bundled SCED data to **version 13.0**, as a CSV built from the official NCES
  spreadsheet. It replaces the v12 PDF, so requests are much smaller and the wheel is lighter.
- The default model is now `gemini-3.5-flash-lite`. `gemini-2.5-flash` was shut down on
  2026-12-01. Choose another with `model=` or `SCED_MATCHER_MODEL`.
- The model now answers in structured JSON, and every code is checked against the SCED list.
  Invalid answers, rate limits and server errors are retried.
- `process_dataframe()` adds `SCED_Course_Title`, `SCED_Confidence` and `SCED_Rationale`
  columns. Unmatched rows are now empty instead of `"N/A"`.
- Empty descriptions (NaN) are no longer sent as the text "nan".
- Python 3.10 or newer is required.
- Logging replaces print statements.
- Packaging moved from `setup.py` to `pyproject.toml`, with project URLs.

### Added
- Anthropic Claude and OpenAI providers, next to Gemini: `SCEDMatcher(provider="anthropic")` or
  `provider="openai"`, installed with `sced-matcher[anthropic]` or `sced-matcher[openai]`. The OpenAI
  provider also works with OpenAI-compatible servers such as Ollama, through `base_url=`.
- `SCEDMatcher(llm=...)` for any other model: a function that takes the prompts and a JSON Schema
  and returns text.
- `--provider` and `--base-url` options, and the `SCED_MATCHER_PROVIDER` variable.
- Offline keyword matching with `provider="keyword"` (`-p keyword`): no API key or model, with a
  confidence from how clearly the top code wins.
- `suggest()` and `process_dataframe(suggestions=N)` (`--suggestions N`), listing the next most
  likely codes for review.
- Better keyword ranking:
  - expands common abbreviations, numbering and grade levels
  - ranks exact title matches first
  - ranks catch-all codes and unrequested AP/IB/PLTW/CI codes lower
- `Catalog.rank()`, which takes a title and description separately.
- `SCEDMatcher.match()`, which returns a `SCEDMatch` with code, title, description,
  confidence and rationale.
- `match_many()` and parallel batch processing (`max_workers`). Duplicate courses are
  sent to the API only once.
- `load_catalog()`, with offline lookup by code (archived codes included) and keyword search.
- A `sced-matcher` command line tool with `match`, `search` and `lookup` commands.
- A test suite and CI.

### Removed
- The broken `sced_matcher/core.py` module, which had a syntax error.

## [0.2.0] - 2025-11-27
- Bundled SCED data with package (SCED version v12).

## [0.1.3] - 2025-09-11
- added dynamic link to data source

## [0.1.2] - 2025-09-10
- removed old OpenAI based implementation
- added Google Gemini implementation (more robust)

## [0.1.1] - 2025-09-08
- added compatibility with OpenAI
- added ability to match on single column table inputs