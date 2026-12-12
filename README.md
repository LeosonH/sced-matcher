# SCED Matcher

Match K-12 course names and descriptions to standardized NCES
[School Courses for the Exchange of Data (SCED)](https://nces.ed.gov/forum/sced.asp) codes.

- Ships with the official **SCED version 13.0** code list (1,791 current codes, plus archived codes).
- Uses a language model to choose the code: Google Gemini (default), Anthropic Claude, OpenAI, an
  OpenAI-compatible local server, or your own function. Every answer is checked against the official
  list, so it only returns real, current SCED codes.
- Works on single courses, pandas DataFrames, CSV files, or from the command line.
- Also matches offline by keyword, with no API key, and can list the next most likely codes for a
  person to review.

Matching needs credentials for one provider, such as a Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey).

## Installation

```bash
pip install sced-matcher                # Gemini
pip install "sced-matcher[anthropic]"   # adds Anthropic Claude
pip install "sced-matcher[openai]"      # adds OpenAI and OpenAI-compatible servers
pip install "sced-matcher[all]"         # all providers
```

Python 3.10 or newer is required.

## Quick start

```python
from sced_matcher import SCEDMatcher

matcher = SCEDMatcher(api_key="your-gemini-api-key")
# or set GEMINI_API_KEY (in the environment or a .env file) and call SCEDMatcher()

result = matcher.match("Advanced Algebra", "Quadratic, polynomial and exponential functions")
print(result.code)        # e.g. "02056"
print(result.title)       # official SCED course title
print(result.confidence)  # "high", "medium" or "low"
print(result.rationale)   # one-sentence reason
```

`match()` returns a `SCEDMatch` with `code`, `title`, `description`, `confidence` and `rationale`.
Codes are always five-digit strings, so leading zeros are kept (`"01001"`).

The older call style still works:

```python
code = matcher.get_sced_match("Advanced Algebra")
code, name, description = matcher.get_sced_match("Advanced Algebra", return_details=True)
```

## Choosing a provider

```python
SCEDMatcher()                                        # Gemini, key from GEMINI_API_KEY
SCEDMatcher(provider="anthropic")                    # Claude, key from ANTHROPIC_API_KEY
SCEDMatcher(provider="openai")                       # OpenAI, key from OPENAI_API_KEY
SCEDMatcher(provider="anthropic", model="claude-haiku-5-5")
```

| Provider | Default model | Credentials |
| --- | --- | --- |
| `gemini` (default) | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `anthropic` | `claude-opus-5-5` | `ant auth login`, or `ANTHROPIC_API_KEY` |
| `openai` | `gpt-6-luna` | `OPENAI_API_KEY` |

Set `SCED_MATCHER_PROVIDER` and `SCED_MATCHER_MODEL` to change the defaults without changing code.
The default Claude model is Anthropic's current Opus model. For large batches,
`claude-haiku-5-5` costs much less per course.

Provider notes:

- **Anthropic:** the list of all code titles, which every request repeats, is marked for prompt
  caching. On models that support them, server-side refusal fallbacks are on: if the model declines a
  request, the API retries it on Anthropic's recommended fallback model. Turn them off with
  `refusal_fallbacks=False`. Set `effort=` from `"low"` to `"max"` (default `"medium"`). For Bedrock or
  Vertex AI, pass that platform's client, e.g. `client=anthropic.AnthropicVertex(...)`.
- **OpenAI:** uses Chat Completions with strict JSON-schema output, so it also works with
  OpenAI-compatible servers. For a local model, for example with Ollama:

  ```python
  SCEDMatcher(provider="openai", base_url="http://localhost:11434/v1", model="llama4")
  ```

- **Your own function:** anything that takes a system prompt, a user prompt and a JSON Schema and
  returns the reply text:

  ```python
  def my_llm(system: str, prompt: str, schema: dict) -> str:
      ...

  matcher = SCEDMatcher(llm=my_llm)
  ```

A model that declines a request raises `RefusalError`. In batch processing, that row is left empty.

## Matching without a language model

```python
matcher = SCEDMatcher(provider="keyword")   # no API key, no network, no cost
matcher.match("Spanish 2")                  # 24053 Spanish II, confidence "high"
```

Keyword matching ranks every SCED code by the words it shares with the course name and description.
It expands common abbreviations and numbering first: "Alg II", "Pre-Calc", "AP US Hist", "Phys Ed",
"Spanish 2" (Spanish II) and "English 10" (10th grade). Catch-all codes ("—Other", "Particular
Topics", "Independent Study") and AP, IB, PLTW or concurrent-enrollment codes rank lower unless the
course name asks for them.

Confidence says how clearly the top code wins:

- **high:** the course name is the same as the SCED title.
- **medium:** the top code is well ahead of the next one.
- **low:** other codes score about as well. Check these, or send them to a language model.

It is fast and repeatable, and works well on course names close to SCED's own titles. It can't
judge content the way a language model can: "Advanced Algebra" could be Algebra II or something
else, and keywords alone can't tell.

## Suggestions for review

For any provider, `suggestions=` adds the next most likely codes by keyword, so a reviewer can
correct a match by picking from a short list:

```python
result_df = matcher.process_dataframe(df, suggestions=3)
# adds SCED_Suggestion_1..3, e.g. "03064 Regional Biology", next to SCED_Code
```

The suggestions never repeat `SCED_Code`. For one course, `matcher.suggest("Biology I", k=5)` returns
`(Course, score)` pairs, best first, without calling any API.

## DataFrames and CSV files

```python
import pandas as pd

df = pd.DataFrame({
    "Course_Name": ["Advanced Algebra", "Biology I", "World History"],
    "Course_Description": ["Advanced algebra concepts", "Introduction to biology", "World history survey"],
})

result_df = matcher.process_dataframe(df)
```

This adds `SCED_Code`, `SCED_Course_Title`, `SCED_Confidence` and `SCED_Rationale` columns (empty
where a course could not be matched). By default the first column is the course name and the second,
if there is one, the description. Choose others with `course_name_col=` and `course_desc_col=`, or pass
`course_desc_col=False` to match on names only.

Rows are matched in parallel (`max_workers=4` by default), and identical courses are sent to the API
only once.

```python
result_df = matcher.process_csv_file("input.csv", "output_with_sced.csv")
```

## Command line

```bash
sced-matcher match "AP Calculus BC"
sced-matcher match -i courses.csv -o courses_sced.csv
sced-matcher match -p anthropic "AP Calculus BC"
sced-matcher match --base-url http://localhost:11434/v1 --model llama4 "AP Calculus BC"
sced-matcher match -p keyword -s 3 -i courses.csv   # offline, with 3 suggestion columns
sced-matcher search "weight training"       # keyword search, no API key needed
sced-matcher lookup 02121 08009             # show code titles and descriptions
```

Run `sced-matcher match --help` for provider, suggestion, column, model and concurrency options.

## Code lookup and search without an API key

```python
from sced_matcher import load_catalog

catalog = load_catalog()
catalog.get("02121").title                    # "Calculus"
catalog.get("02131", include_archived=True)   # archived code, with its replacement codes
catalog.search("intro to python", k=5)        # [(Course, score), ...]
catalog.rank("Biology I", "Cells, genetics and ecology", k=5)   # title and description separately
```

## How matching works

1. The course is ranked against all SCED 13.0 codes by keyword to pick 25 close candidates (the same
   ranking as keyword mode).
2. The model sees the title of every SCED code plus the full official descriptions of those
   candidates, and answers in a fixed JSON format.
3. The chosen code is checked against the catalog. An invalid answer is retried, and rate limits and
   server errors are retried with backoff.

The list of all code titles (about 16K tokens) is the same for every request, so provider prompt
caching can reuse it across a batch.

## Configuration

| Setting | How to set it | Default |
| --- | --- | --- |
| Provider | `provider=`, `--provider`, or `SCED_MATCHER_PROVIDER` (`gemini`, `anthropic`, `openai`, `keyword`) | `gemini` |
| Suggestion columns | `suggestions=`, `--suggestions` | 0 |
| API key | `api_key=`, or the provider's environment variable | none |
| Model | `model=`, `--model`, or `SCED_MATCHER_MODEL` | the provider's default |
| Candidates sent with descriptions | `candidates=` | 25 |
| Retries | `max_retries=` | 3 |

You can also pass a configured SDK client with `client=`, for example a `google.genai.Client` for
Vertex AI.

## Updating the SCED data

When NCES publishes a new SCED version, download its spreadsheet from
<https://nces.ed.gov/forum/sced.asp> and rebuild the bundled files:

```bash
pip install -e ".[dev]"
python scripts/build_catalog.py SCEDv13File_508.xlsx --version 13
```

## License

[MPL-2.0](LICENSE.txt). The SCED code list is published by the National Center for Education
Statistics (NCES).
