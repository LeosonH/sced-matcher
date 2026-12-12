import pytest

from sced_matcher import SCED_VERSION, load_catalog, normalize_code


def test_bundled_catalog_is_v13():
    catalog = load_catalog()
    assert SCED_VERSION == catalog.version == "13.0"
    assert len(catalog) > 1700
    assert all(len(c.code) == 5 and c.code.isdigit() for c in catalog)
    assert len({c.code for c in catalog}) == len(catalog)


def test_lookup_keeps_leading_zeros():
    catalog = load_catalog()
    course = catalog.get(1001)
    assert course.code == "01001"
    assert course.title.startswith("English/Language Arts I")
    assert course.subject_area == "01"
    assert "01001" in catalog and 1001 in catalog
    assert "99999" not in catalog and "abc" not in catalog


def test_archived_codes_only_on_request():
    catalog = load_catalog()
    archived = catalog.archived[0]
    assert catalog.get(archived.code) is None
    found = catalog.get(archived.code, include_archived=True)
    assert found is not None and found.archived


@pytest.mark.parametrize(
    "raw, expected", [("1001", "01001"), (1001, "01001"), ("01001", "01001"), ("1001.0", "01001")]
)
def test_normalize_code(raw, expected):
    assert normalize_code(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "123456", "1-001"])
def test_normalize_code_rejects(raw):
    with pytest.raises(ValueError):
        normalize_code(raw)


@pytest.mark.parametrize(
    "query, title_part",
    [
        ("AP Calculus BC", "AP Calculus BC"),
        ("AP English Literature and Composition", "AP English Literature"),
        ("Biology", "Biology"),
    ],
)
def test_search_finds_obvious_courses(query, title_part):
    results = load_catalog().search(query, k=5)
    assert any(title_part in c.title for c, _ in results)


def test_search_with_no_known_words():
    assert load_catalog().search("zzzz qqqq") == []
    assert load_catalog().search("") == []


# Common ways districts write course names, with the code a reviewer would expect.
DISTRICT_NAMES = [
    ("Spanish 2", "24053"),
    ("Algebra 1", "02052"),
    ("Alg II", "02056"),
    ("Geometry Honors", "02072"),
    ("Pre-Calc", "02110"),
    ("AP Calc BC", "02125"),
    ("AP Stats", "02203"),
    ("Integrated Math 1", "02062"),
    ("Biology I", "03051"),
    ("Chemistry Honors", "03101"),
    ("Earth Science", "03001"),
    ("Environmental Sci", "03003"),
    ("Anatomy & Physiology", "03053"),
    ("AP US Hist", "04104"),
    ("English 10", "01002"),
    ("ELA 11", "01003"),
    ("English IV", "01004"),
    ("Phys Ed", "08001"),
    ("Weight Training", "08009"),
]


@pytest.mark.parametrize("name, code", DISTRICT_NAMES)
def test_rank_district_names(name, code):
    assert load_catalog().rank(name, k=1)[0].course.code == code


def test_every_sced_title_ranks_itself_first():
    catalog = load_catalog()
    misses = [c for c in catalog if catalog.rank(c.title, k=1)[0].course.code != c.code]
    # The only miss allowed is a title SCED uses twice (Business Law, 04164 and 12054).
    assert all(sum(o.title == c.title for o in catalog) > 1 for c in misses)


def test_catch_all_and_program_codes_rank_lower():
    catalog = load_catalog()
    assert "Other" not in catalog.rank("Biology I", k=1)[0].course.title
    assert catalog.rank("Biology other", k=1)[0].course.title == "Biology—Other"
    top = catalog.rank("US History", k=1)[0].course.title
    assert not top.startswith(("AP ", "IB ", "CI "))


def test_exact_title_needs_same_word_order():
    catalog = load_catalog()
    ranked = catalog.rank("Mathematics—General", k=2)
    assert ranked[0].course.code == "02039" and ranked[0].exact_title
    assert not ranked[1].exact_title


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("Spanish 2", ["spanish", "ii"]),
        ("English 10", ["english", "grade10"]),
        ("English/Language Arts I (9th grade)", ["english", "language", "arts", "i", "grade9"]),
        ("Intro to CS", ["introduction", "computer", "science"]),
        ("U.S. History", ["us", "history"]),
        ("Pre-Calc Honors", ["pre", "calculus"]),
        ("Phys. Ed.", ["physical", "education"]),
    ],
)
def test_tokenize(text, tokens):
    from sced_matcher.catalog import _tokenize

    assert _tokenize(text) == tokens
