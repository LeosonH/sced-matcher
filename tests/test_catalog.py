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
