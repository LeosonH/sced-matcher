import pandas as pd
import pytest

from sced_matcher import SCEDMatcher, cli


def test_keyword_mode_needs_no_key(no_keys):
    matcher = SCEDMatcher(provider="keyword")
    assert (matcher.provider, matcher.model, matcher.llm) == ("keyword", None, None)
    result = matcher.match("Spanish 2")
    assert (result.code, result.title, result.confidence) == ("24053", "Spanish II", "high")
    assert "Same title" in result.rationale


def test_keyword_mode_from_env(no_keys, monkeypatch):
    monkeypatch.setenv("SCED_MATCHER_PROVIDER", "keyword")
    assert SCEDMatcher().provider == "keyword"


def test_keyword_confidence_levels(no_keys):
    matcher = SCEDMatcher(provider="keyword")
    assert matcher.match("English 9").confidence == "medium"
    assert matcher.match("Biology I").confidence == "low"


def test_keyword_uses_description(no_keys):
    result = SCEDMatcher(provider="keyword").match("Course 101", "limits, derivatives and integrals")
    assert result.code.startswith("02")  # a mathematics code


def test_keyword_no_shared_words(no_keys):
    with pytest.raises(RuntimeError, match="shares a keyword"):
        SCEDMatcher(provider="keyword").match("zzzz qqqq")


def test_keyword_rejects_provider_settings(no_keys):
    with pytest.raises(ValueError, match="keyword provider"):
        SCEDMatcher(provider="keyword", api_key="x")


def test_suggest(no_keys):
    suggestions = SCEDMatcher(provider="keyword").suggest("AP Calc BC", k=3)
    assert [c.code for c, _ in suggestions][0] == "02125"
    assert len(suggestions) == 3
    assert suggestions[0][1] > suggestions[1][1]


def test_suggestion_columns_exclude_the_match(no_keys):
    df = pd.DataFrame({"Course": ["Spanish 2", "zzzz", "Spanish 2"]})
    out = SCEDMatcher(provider="keyword").process_dataframe(df, suggestions=2)
    assert list(out.columns[-2:]) == ["SCED_Suggestion_1", "SCED_Suggestion_2"]
    assert out.loc[0, "SCED_Code"] == "24053"
    assert not out.loc[0, "SCED_Suggestion_1"].startswith("24053")
    assert out.loc[0, "SCED_Suggestion_1"].startswith("24052 ")
    assert out.loc[1, ["SCED_Code", "SCED_Suggestion_1"]].isna().all()
    assert list(out.loc[2]) == list(out.loc[0])


def test_suggestion_columns_with_llm(fake_client):
    answer = {"code": "02121", "confidence": "high", "rationale": "Calculus."}
    matcher = SCEDMatcher(client=fake_client(answer))
    out = matcher.process_dataframe(pd.DataFrame({"Course": ["Calculus"]}), suggestions=3)
    suggestions = list(out.loc[0, ["SCED_Suggestion_1", "SCED_Suggestion_2", "SCED_Suggestion_3"]])
    assert all(s and not s.startswith("02121") for s in suggestions)


def test_no_suggestion_columns_by_default(no_keys):
    out = SCEDMatcher(provider="keyword").process_dataframe(pd.DataFrame({"Course": ["Spanish 2"]}))
    assert not any(c.startswith("SCED_Suggestion") for c in out.columns)


def test_cli_keyword_with_suggestions(no_keys, capsys):
    assert cli.main(["match", "-p", "keyword", "-s", "2", "Spanish 2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("24053\tSpanish II\t(high)")
    assert "Other likely codes:" in out and "24052\tSpanish I" in out


def test_cli_keyword_csv(no_keys, tmp_path, capsys):
    src = tmp_path / "in.csv"
    src.write_text("Course\nAlgebra 1\nAP Stats\n", encoding="utf-8")
    dst = tmp_path / "out.csv"
    assert cli.main(["match", "-p", "keyword", "-q", "-s", "1", "-i", str(src), "-o", str(dst)]) == 0
    saved = pd.read_csv(dst, dtype=str)
    assert list(saved["SCED_Code"]) == ["02052", "02203"]
    assert "SCED_Suggestion_1" in saved.columns
