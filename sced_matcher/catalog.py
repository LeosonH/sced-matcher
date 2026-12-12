"""The bundled SCED course catalog, with code lookup and keyword search."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

SCED_VERSION = "13.0"
_CURRENT_FILE = "data/sced_v13.csv"
_ARCHIVED_FILE = "data/sced_v13_archived.csv"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by course courses for from in into is it its of on or "
    "such that the their these they this to typically usually with students student "
    "may include includes including often".split()
)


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


def normalize_code(code: object) -> str:
    """Return a SCED code as a five-digit string (``1001`` -> ``"01001"``)."""
    text = str(code).strip()
    if text.endswith(".0"):  # codes read from spreadsheets as floats
        text = text[:-2]
    if not text.isdigit() or len(text) > 5:
        raise ValueError(f"Not a SCED course code: {code!r}")
    return text.zfill(5)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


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


class Catalog:
    """SCED course codes with lookup by code and BM25 keyword search.

    Use :func:`load_catalog` to get the bundled catalog.
    """

    version = SCED_VERSION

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

    # BM25 over title (weighted) + description.
    _K1 = 1.5
    _B = 0.75
    _TITLE_WEIGHT = 3

    def _build_index(self) -> None:
        self._doc_tf: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for course in self.courses:
            tokens = _tokenize(course.title) * self._TITLE_WEIGHT + _tokenize(course.description)
            tf = Counter(tokens)
            self._doc_tf.append(tf)
            df.update(tf.keys())
        self._doc_len = [sum(tf.values()) for tf in self._doc_tf]
        self._avg_len = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        n = len(self.courses)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[Course, float]]:
        """Return up to ``k`` courses ranked by keyword relevance to ``query``.

        This needs no API key. It is a quick, rough ranking; :class:`SCEDMatcher`
        uses it to shortlist candidates for the language model.
        """
        terms = [t for t in set(_tokenize(query)) if t in self._idf]
        if not terms:
            return []
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self._doc_tf):
            score = 0.0
            norm = self._K1 * (1 - self._B + self._B * self._doc_len[i] / self._avg_len)
            for t in terms:
                f = tf.get(t)
                if f:
                    score += self._idf[t] * f * (self._K1 + 1) / (f + norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(key=lambda s: (-s[0], self.courses[s[1]].code))
        return [(self.courses[i], score) for score, i in scores[:k]]


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    """Load the SCED catalog bundled with the package (SCED version 13.0)."""
    return Catalog(_read(_CURRENT_FILE, archived=False), _read(_ARCHIVED_FILE, archived=True))
