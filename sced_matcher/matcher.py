"""Match course names and descriptions to SCED codes with a language model."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from .catalog import Catalog, Course, Ranked, load_catalog
from .providers import LLM, KEYWORD, GeminiProvider, RefusalError, get_provider, resolve_provider_name

logger = logging.getLogger(__name__)

DEFAULT_MODEL = GeminiProvider.default_model
"""Default model of the default (Gemini) provider."""

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_CONFIDENCE = ("high", "medium", "low")

_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {"type": "string", "description": "The chosen five-digit SCED course code."},
        "confidence": {"type": "string", "enum": list(_CONFIDENCE)},
        "rationale": {"type": "string", "description": "One sentence on why this code fits."},
    },
    "required": ["code", "confidence", "rationale"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class SCEDMatch:
    """The SCED code chosen for a course."""

    code: str
    title: str
    description: str
    confidence: str
    rationale: str

    @classmethod
    def from_course(cls, course: Course, confidence: str, rationale: str) -> "SCEDMatch":
        return cls(course.code, course.title, course.description, confidence, rationale)


class SCEDMatcher:
    """Match K-12 course names and descriptions to NCES SCED codes.

    Each course is first ranked against the bundled SCED catalog by keyword, and a
    language model then picks the best code, seeing every code's title and the full
    descriptions of the closest candidates. The answer is checked against the
    catalog, so only real, current SCED codes are returned.

    With ``provider="keyword"`` no language model is used: the top keyword match is
    returned, offline and free, with a confidence based on how clearly it wins.

    Args:
        api_key: API key for the provider. Defaults to the provider's usual
            environment variable (``GEMINI_API_KEY``, ``ANTHROPIC_API_KEY`` or
            ``OPENAI_API_KEY``); a ``.env`` file in the working directory is read too.
        model: Model name. Defaults to ``SCED_MATCHER_MODEL`` or the provider's default.
        provider: ``"gemini"`` (default), ``"anthropic"``, ``"openai"``, or ``"keyword"``
            for offline matching without a model. Defaults to ``SCED_MATCHER_PROVIDER``,
            then Gemini.
        llm: Your own provider: a callable ``llm(system, prompt, schema) -> str``, or a
            provider object from :mod:`sced_matcher.providers` built with custom options.
            Replaces ``provider``, ``api_key``, ``model`` and ``client``.
        client: An existing SDK client for the provider (``google.genai.Client``,
            ``anthropic.Anthropic``, ``openai.OpenAI``, ...).
        candidates: How many keyword-ranked candidates to send with full descriptions.
        max_retries: Retries for rate limits, server errors and invalid answers.
        catalog: A :class:`Catalog` to match against. Defaults to the bundled one.
        **provider_options: Passed to the provider, e.g. ``base_url=`` for
            OpenAI-compatible servers or ``effort=`` for Anthropic.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        provider: str | None = None,
        llm: LLM | None = None,
        client: Any = None,
        candidates: int = 25,
        max_retries: int = 3,
        catalog: Catalog | None = None,
        **provider_options: Any,
    ):
        self.catalog = catalog or load_catalog()
        self.candidates = candidates
        self.max_retries = max_retries
        settings = api_key or model or client or provider_options
        if llm is not None:
            if provider or settings:
                raise ValueError("Pass either llm= or provider settings, not both.")
        elif resolve_provider_name(provider) == KEYWORD:
            if settings:
                raise ValueError("The keyword provider takes no API key, model, client or options.")
        else:
            llm = get_provider(provider, api_key=api_key, model=model, client=client, **provider_options)
        self.llm = llm
        self.provider = KEYWORD if llm is None else getattr(llm, "name", "custom")
        self.model = getattr(llm, "model", None)
        self.client = getattr(llm, "client", None)
        self._system_instruction = _system_instruction(self.catalog) if llm is not None else ""

    # ------------------------------------------------------------------ single

    def match(self, title: str, description: str | None = None) -> SCEDMatch:
        """Return the best SCED match for one course.

        Raises:
            ValueError: if ``title`` is empty.
            RuntimeError: if no valid code came back after the retries, or (keyword
                provider) no SCED title or description shares a word with the course.
            RefusalError: if the model declined the request.
            Exception: the provider SDK's own error, for API errors that are not retried.
        """
        title = _clean_text(title)
        description = _clean_text(description)
        if not title and not description:
            raise ValueError("A course title or description is required.")

        ranked = self.catalog.rank(title, description, max(self.candidates, 2))
        if self.llm is None:
            return _keyword_match(title or description[:40], ranked)
        prompt = _user_prompt(title, description, [r.course for r in ranked[: self.candidates]])

        last_problem = "no attempts made"
        rejected = ""
        for attempt in range(self.max_retries + 1):
            try:
                text = self._generate(prompt + rejected)
            except Exception as exc:  # noqa: BLE001 - decide below whether to retry
                if _is_retryable(exc) and attempt < self.max_retries:
                    logger.warning("Request failed (%s); retrying", exc)
                    last_problem = str(exc)
                    _sleep_backoff(attempt + 1)
                    continue
                raise
            result = self._parse(text)
            if isinstance(result, SCEDMatch):
                return result
            last_problem = result
            rejected = f"\n\nA previous answer was rejected because {result}. Choose a code from the list."
            logger.warning("Invalid answer for %r: %s", title or description[:40], result)
        raise RuntimeError(f"No valid SCED code for {title or description[:40]!r}: {last_problem}")

    def suggest(self, title: str, description: str | None = None, k: int = 5) -> list[tuple[Course, float]]:
        """Return the ``k`` most likely SCED codes for a course by keyword, best first.

        Needs no API key, whatever the provider. Returns ``(course, score)`` pairs; a
        score is only meaningful compared with other scores for the same course.
        """
        title = _clean_text(title)
        description = _clean_text(description)
        return [(r.course, r.score) for r in self.catalog.rank(title, description, k)]

    def get_sced_match(self, course_input: str, return_details: bool = False):
        """Return the SCED code for a course, or ``None`` if matching fails.

        Kept for compatibility with earlier versions; :meth:`match` returns more.

        Args:
            course_input: Course name, optionally followed by ``": "`` and a description.
            return_details: If True, return a ``(code, title, description)`` tuple.
        """
        title, sep, description = str(course_input).partition(": ")
        try:
            result = self.match(title, description if sep else None)
        except Exception as exc:  # noqa: BLE001 - legacy API returns None on failure
            logger.error("Error getting SCED match: %s", exc)
            return None
        if return_details:
            return result.code, result.title, result.description
        return result.code

    # ------------------------------------------------------------------- batch

    def match_many(
        self,
        courses: Iterable[str | tuple[str, str | None]],
        *,
        max_workers: int = 4,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[SCEDMatch | None]:
        """Match many courses, in parallel, with one API call per distinct course.

        Args:
            courses: Titles, or ``(title, description)`` pairs.
            max_workers: How many requests to run at once.
            on_progress: Called as ``on_progress(done, total)`` after each distinct course.

        Returns:
            One result per input, in order; ``None`` where matching failed.
        """
        keys = []
        for item in courses:
            title, description = (item, None) if isinstance(item, str) else item
            keys.append((_clean_text(title), _clean_text(description)))
        unique = list(dict.fromkeys(keys))
        results: dict[tuple[str, str], SCEDMatch | None] = {}

        def run(key: tuple[str, str]) -> tuple[tuple[str, str], SCEDMatch | None]:
            try:
                return key, self.match(*key)
            except Exception as exc:  # noqa: BLE001 - one bad row should not stop a batch
                logger.error("Could not match %r: %s", key[0] or key[1][:40], exc)
                return key, None

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            for done, (key, result) in enumerate(pool.map(run, unique), start=1):
                results[key] = result
                if on_progress:
                    on_progress(done, len(unique))
        return [results[k] for k in keys]

    def process_dataframe(
        self,
        df,
        course_name_col: str | None = None,
        course_desc_col: str | None = None,
        *,
        suggestions: int = 0,
        max_workers: int = 4,
        on_progress: Callable[[int, int], None] | None = None,
    ):
        """Return a copy of ``df`` with SCED columns added.

        Adds ``SCED_Code``, ``SCED_Course_Title``, ``SCED_Confidence`` and
        ``SCED_Rationale``; they are empty where matching failed.

        Args:
            df: A pandas DataFrame.
            course_name_col: Column with course names (default: the first column).
            course_desc_col: Column with descriptions (default: the second column, if
                there is one). Pass ``False`` to match on names only.
            suggestions: Also add this many ``SCED_Suggestion_<n>`` columns: the next
                most likely codes by keyword (other than ``SCED_Code``), as
                ``"code title"``, for a reviewer to choose from.
        """
        if df.shape[1] < 1:
            raise ValueError("DataFrame must have at least 1 column.")
        name_col = course_name_col or df.columns[0]
        if course_desc_col is None and df.shape[1] > 1:
            desc_col = df.columns[1] if df.columns[1] != name_col else None
        else:
            desc_col = course_desc_col or None
        for col in (name_col, desc_col):
            if col is not None and col not in df.columns:
                raise KeyError(f"Column {col!r} not in DataFrame")

        descriptions = df[desc_col] if desc_col is not None else [None] * len(df)
        courses = list(zip(df[name_col], descriptions))
        results = self.match_many(courses, max_workers=max_workers, on_progress=on_progress)
        out = df.copy()
        out["SCED_Code"] = [r.code if r else None for r in results]
        out["SCED_Course_Title"] = [r.title if r else None for r in results]
        out["SCED_Confidence"] = [r.confidence if r else None for r in results]
        out["SCED_Rationale"] = [r.rationale if r else None for r in results]
        if suggestions > 0:
            columns: list[list[str | None]] = [[] for _ in range(suggestions)]
            cache: dict[tuple, list[str]] = {}
            for (name, desc), result in zip(courses, results):
                key = (_clean_text(name), _clean_text(desc), result.code if result else None)
                if key not in cache:
                    ranked = self.suggest(key[0], key[1], suggestions + 1)
                    cache[key] = [f"{c.code} {c.title}" for c, _ in ranked if c.code != key[2]][:suggestions]
                found = cache[key]
                for n, column in enumerate(columns):
                    column.append(found[n] if n < len(found) else None)
            for n, column in enumerate(columns, start=1):
                out[f"SCED_Suggestion_{n}"] = column
        return out

    def process_csv_file(self, input_file_path, output_file_path=None, **kwargs):
        """Read a CSV, add SCED columns with :meth:`process_dataframe`, and optionally save it.

        SCED codes are written as text, so leading zeros are kept.
        """
        import pandas as pd

        if not os.path.exists(input_file_path):
            raise FileNotFoundError(f"Input file '{input_file_path}' not found.")
        df = pd.read_csv(input_file_path, encoding="utf-8-sig")
        result = self.process_dataframe(df, **kwargs)
        if output_file_path:
            result.to_csv(output_file_path, index=False)
            logger.info("Results saved to %s", output_file_path)
        return result

    # ---------------------------------------------------------------- internal

    def _generate(self, prompt: str) -> str:
        return self.llm(self._system_instruction, prompt, _RESPONSE_SCHEMA)

    def _parse(self, text: str) -> SCEDMatch | str:
        """Return a match, or a string saying what was wrong with the answer."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return f"answer was not JSON: {text[:200]!r}"
        if not isinstance(data, dict):
            return f"answer was not an object: {text[:200]!r}"
        course = self.catalog.get(data.get("code", ""))
        if course is None:
            return f"{data.get('code')!r} is not a current SCED {self.catalog.version} code"
        confidence = str(data.get("confidence", "")).lower()
        if confidence not in _CONFIDENCE:
            confidence = "low"
        return SCEDMatch.from_course(course, confidence, str(data.get("rationale", "")).strip())


def _keyword_match(label: str, ranked: Sequence[Ranked]) -> SCEDMatch:
    """Turn the keyword ranking into a match, with a confidence from how clearly it wins."""
    if not ranked:
        raise RuntimeError(f"No SCED course shares a keyword with {label!r}")
    top = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    margin = 1.0 if second is None else (top.score - second.score) / top.score
    if top.exact_title and not (second and second.exact_title):
        confidence, reason = "high", "Same title as the SCED course"
    elif margin >= 0.3 or (top.title_similarity >= 0.6 and margin >= 0.15):
        confidence, reason = "medium", "Clearly the closest keyword match"
    else:
        confidence, reason = "low", "Closest keyword match, but others are close"
    if second is not None:
        reason += f"; next was {second.course.code} {second.course.title}"
    return SCEDMatch.from_course(top.course, confidence, reason + ".")


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if value != value:  # NaN from pandas
            return ""
    except (TypeError, ValueError):
        pass
    return " ".join(str(value).split())


def _system_instruction(catalog: Catalog) -> str:
    index = "\n".join(f"{c.code} | {c.title}" for c in catalog)
    return (
        "You assign NCES School Courses for the Exchange of Data (SCED) codes to K-12 courses. "
        f"Choose the single best five-digit code from SCED version {catalog.version}, listed "
        "below as code | title. Judge by the course's content and level (for example AP, IB, "
        "honors, grade level, or a numbered part of a sequence), not by matching words in the "
        "title alone. If no code fits well, use the closest general or 'Other' code in the "
        "right subject area and give low confidence. Answer only with JSON matching the schema.\n\n"
        f"SCED {catalog.version} codes:\n{index}"
    )


def _user_prompt(title: str, description: str, shortlist: Sequence[Course]) -> str:
    lines = [f"Course title: {title or '(none)'}"]
    if description:
        lines.append(f"Course description: {description}")
    if shortlist:
        lines.append(
            "\nCandidates ranked by keyword search, with official descriptions. The best code "
            "may also be another code from the full list:"
        )
        lines += [f"- {c.code} | {c.title}: {c.description}" for c in shortlist]
    return "\n".join(lines)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, RefusalError):
        return False
    # google-genai errors carry .code; anthropic and openai errors carry .status_code.
    for attr in ("status_code", "code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int):
            return status in _RETRY_STATUS
    # Network-level failures (timeouts, dropped connections) have no status code.
    if type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}:
        return True
    return type(exc).__module__.split(".")[0] in {"httpx", "httpx2", "httpcore"} or isinstance(
        exc, (ConnectionError, TimeoutError)
    )


def _sleep_backoff(attempt: int) -> None:
    time.sleep(min(30.0, 2 ** (attempt - 1)) + random.uniform(0, 0.5))
