"""The bundled SCED course catalog, with code lookup and keyword search."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

SCED_VERSION = "13.0"
_CURRENT_FILE = "data/sced_v13.csv"
_ARCHIVED_FILE = "data/sced_v13_archived.csv"

# ---------------------------------------------------------------- normalizing

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by course courses for from in into is it its of on or "
    "such that the their these they this to typically usually with students student "
    "may include includes including often "
    # Course level, not content: SCED has no separate honors or semester codes.
    "honors honor hon hnrs semester sem".split()
)
_ROMAN = {str(n): r for n, r in enumerate("i ii iii iv v vi vii viii".split(), start=1)}
_ROMAN_WORDS = {"one": "i", "two": "ii", "three": "iii", "four": "iv"}

# Common abbreviations in district course names, expanded to SCED's words.
_ABBREVIATIONS = {
    "intro": "introduction",
    "introductory": "introduction",
    "adv": "advanced",
    "calc": "calculus",
    "precalc": "pre calculus",
    "precalculus": "pre calculus",
    "trig": "trigonometry",
    "alg": "algebra",
    "geom": "geometry",
    "stats": "statistics",
    "stat": "statistics",
    "chem": "chemistry",
    "bio": "biology",
    "phys": "physics",
    "sci": "science",
    "env": "environmental",
    "enviro": "environmental",
    "environ": "environmental",
    "anat": "anatomy",
    "physio": "physiology",
    "hist": "history",
    "gov": "government",
    "govt": "government",
    "econ": "economics",
    "psych": "psychology",
    "soc": "sociology",
    "amer": "american",
    "geo": "geography",
    "eng": "english",
    "ela": "english language arts",
    "lang": "language",
    "lit": "literature",
    "comp": "composition",
    "pe": "physical education",
    "cs": "computer science",
    "compsci": "computer science",
    "prog": "programming",
    "tech": "technology",
    "mgmt": "management",
    "bus": "business",
    "acct": "accounting",
    "fin": "finance",
    "ag": "agriculture",
    "dev": "development",
    "orch": "orchestra",
    "spn": "spanish",
    "span": "spanish",
    "fr": "french",
    "ger": "german",
    "lat": "latin",
}
_GRADE_PATTERNS = [
    re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?[\s-]*grade\b"),
    re.compile(r"\bgrades?\s*(\d{1,2})\b"),
    re.compile(r"\bgr\.?\s*(\d{1,2})\b"),
]
_GENERIC_TITLE = re.compile(r"—\s*(other|independent study|workplace experience)$|^particular topics", re.I)
_GENERIC_QUERY = re.compile(r"\b(other|independent|workplace|particular|topics)\b", re.I)
# Programs that get their own codes (AP, IB, PLTW, CI = concurrent/dual enrollment).
_PROGRAMS = frozenset({"ap", "ib", "ci", "pltw"})


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("&", " and ")
    text = re.sub(r"\bu\.?\s?s\.?(?=\s|$|\W)", " us ", text)  # U.S., U. S., US
    text = re.sub(r"\bphys(?:ical)?\.?\s*ed\.?\b", " physical education ", text)
    text = re.sub(r"\bpre[\s-]+calc(?:ulus)?\b", " pre calculus ", text)
    for pattern in _GRADE_PATTERNS:
        text = pattern.sub(lambda m: f" grade{int(m.group(1))} ", text)
    return text


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    """Words of ``text``, normalized the same way for course names and SCED titles."""
    out: list[str] = []
    for token in _TOKEN_RE.findall(_normalize(text)):
        if token.isdigit():
            n = int(token)
            if 9 <= n <= 12:  # "English 10" -> 10th grade
                out.append(f"grade{n}")
                continue
            token = _ROMAN.get(token, token)  # "Spanish 2" -> Spanish II
        token = _ROMAN_WORDS.get(token, token)
        for word in _ABBREVIATIONS.get(token, token).split():
            if word not in _STOPWORDS:
                out.append(_stem(word))
    return out


# --------------------------------------------------------------------- course


@dataclass(frozen=True)
class Course:
    """One SCED course code from the catalog."""

    code: str
    title: str
    description: str
    change_status: str = ""
    archived: bool = False

    @property
    def subject_area(self) -> str:
        """The two-digit SCED course subject area (the first two digits of the code)."""
        return self.code[:2]


@dataclass(frozen=True)
class Ranked:
    """A course ranked for a query, with how closely its title matches."""

    course: Course
    score: float
    title_similarity: float  # 0-1, overlap of the query title's words with the SCED title's
    exact_title: bool  # same words in the same order, after normalizing


def normalize_code(code: object) -> str:
    """Return a SCED code as a five-digit string (``1001`` -> ``"01001"``)."""
    text = str(code).strip()
    if text.endswith(".0"):  # codes read from spreadsheets as floats
        text = text[:-2]
    if not text.isdigit() or len(text) > 5:
        raise ValueError(f"Not a SCED course code: {code!r}")
    return text.zfill(5)


def _read(path: str, archived: bool) -> list[Course]:
    with files("sced_matcher").joinpath(path).open(encoding="utf-8", newline="") as fh:
        return [
            Course(
                code=row["code"],
                title=row["title"],
                description=row["description"],
                change_status=row["change_status"],
                archived=archived,
            )
            for row in csv.DictReader(fh)
        ]


# -------------------------------------------------------------------- catalog


class Catalog:
    """SCED course codes with lookup by code and keyword ranking.

    Use :func:`load_catalog` to get the bundled catalog.
    """

    version = SCED_VERSION

    # BM25 over title (weighted) + description, plus a bonus for title overlap.
    _K1 = 1.5
    _B = 0.75
    _TITLE_WEIGHT = 3
    _TITLE_BONUS = 12.0
    _EXACT_BONUS = 10.0
    _GENERIC_FACTOR = 0.6
    _PROGRAM_FACTOR = 0.8

    def __init__(self, courses: list[Course], archived: list[Course] | None = None):
        self.courses = list(courses)
        self.archived = list(archived or [])
        self._by_code = {c.code: c for c in self.courses}
        self._archived_by_code = {c.code: c for c in self.archived}
        self._build_index()

    def __len__(self) -> int:
        return len(self.courses)

    def __iter__(self):
        return iter(self.courses)

    def __contains__(self, code: object) -> bool:
        try:
            return normalize_code(code) in self._by_code
        except ValueError:
            return False

    def get(self, code: object, include_archived: bool = False) -> Course | None:
        """Return the course for a code, or ``None`` if it is not a current code.

        With ``include_archived=True``, archived codes are returned too; their
        description names the codes that replace them.
        """
        try:
            key = normalize_code(code)
        except ValueError:
            return None
        course = self._by_code.get(key)
        if course is None and include_archived:
            course = self._archived_by_code.get(key)
        return course

    def _build_index(self) -> None:
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_len: list[int] = []
        self._title_tokens: list[tuple[str, ...]] = []
        self._title_sets: list[frozenset[str]] = []
        self._generic: list[bool] = []
        for i, course in enumerate(self.courses):
            title = _tokenize(course.title)
            tf = Counter(title * self._TITLE_WEIGHT + _tokenize(course.description))
            for term, f in tf.items():
                self._postings[term].append((i, f))
            self._doc_len.append(sum(tf.values()))
            self._title_tokens.append(tuple(title))
            self._title_sets.append(frozenset(title))
            self._generic.append(bool(_GENERIC_TITLE.search(course.title)))
        self._avg_len = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        n = len(self.courses)
        self._idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()}

    def rank(self, title: str, description: str | None = None, k: int = 10) -> list[Ranked]:
        """Rank courses for a course title and optional description, best first.

        Words in the title count double. A SCED title made of the same words as
        ``title`` (after expanding abbreviations and numbering) ranks highest.
        Catch-all codes ("—Other", "Particular Topics", ...) rank lower unless the
        title asks for them, and so do AP, IB, PLTW and concurrent-enrollment codes
        unless the title names that program.
        """
        title = title or ""
        title_tokens = _tokenize(title)
        query = Counter(title_tokens * 2 + _tokenize(description or ""))
        query_title = frozenset(title_tokens)
        query_sequence = tuple(title_tokens)
        wants_generic = bool(_GENERIC_QUERY.search(title))

        scores: dict[int, float] = defaultdict(float)
        for term, qf in query.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            weight = idf * (1 + math.log(qf))
            for i, f in self._postings[term]:
                norm = self._K1 * (1 - self._B + self._B * self._doc_len[i] / self._avg_len)
                scores[i] += weight * f * (self._K1 + 1) / (f + norm)

        ranked = []
        for i, score in scores.items():
            similarity = _dice(query_title, self._title_sets[i])
            exact = query_sequence == self._title_tokens[i]
            score += self._TITLE_BONUS * similarity
            if exact:
                score += self._EXACT_BONUS
            if self._generic[i] and not wants_generic:
                score *= self._GENERIC_FACTOR
            if (self._title_sets[i] & _PROGRAMS) - query_title:
                score *= self._PROGRAM_FACTOR  # an AP/IB/... code for a course that doesn't say so
            ranked.append(Ranked(self.courses[i], score, similarity, exact))
        ranked.sort(key=lambda r: (-r.score, r.course.code))
        return ranked[:k]

    def search(self, query: str, k: int = 10) -> list[tuple[Course, float]]:
        """Return up to ``k`` ``(course, score)`` pairs ranked by keyword relevance.

        This needs no API key. ``query`` is treated as a course title; use
        :meth:`rank` to pass a description separately.
        """
        return [(r.course, r.score) for r in self.rank(query, k=k)]


def _dice(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    """Load the SCED catalog bundled with the package (SCED version 13.0)."""
    return Catalog(_read(_CURRENT_FILE, archived=False), _read(_ARCHIVED_FILE, archived=True))
