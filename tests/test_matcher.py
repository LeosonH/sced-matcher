import pandas as pd
import pytest

from sced_matcher import SCEDMatch, SCEDMatcher


class FakeAPIError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def answer(code="02121", confidence="high", rationale="Calculus course."):
    return {"code": code, "confidence": confidence, "rationale": rationale}


def test_requires_api_key(no_keys):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        SCEDMatcher()


def test_match_returns_catalog_details(fake_client):
    client = fake_client(answer("2121"))
    result = SCEDMatcher(client=client).match("Calculus", "Limits and derivatives")
    assert isinstance(result, SCEDMatch)
    assert result.code == "02121"
    assert result.title == "Calculus"
    assert result.confidence == "high"
    call = client.models.calls[0]
    assert "Course title: Calculus" in call["contents"]
    assert "Limits and derivatives" in call["contents"]
    assert "02121 | Calculus" in call["config"].system_instruction
    assert call["config"].response_mime_type == "application/json"


def test_model_from_argument_and_env(fake_client, monkeypatch):
    monkeypatch.setenv("SCED_MATCHER_MODEL", "env-model")
    assert SCEDMatcher(client=fake_client(answer())).model == "env-model"
    assert SCEDMatcher(client=fake_client(answer()), model="arg-model").model == "arg-model"


def test_invalid_code_is_retried_with_feedback(fake_client):
    client = fake_client(answer("99999"), "not json", answer("02121"))
    result = SCEDMatcher(client=client).match("Calculus")
    assert result.code == "02121"
    assert len(client.models.calls) == 3
    assert "rejected" in client.models.calls[1]["contents"]


def test_gives_up_after_retries(fake_client):
    client = fake_client(answer("99999"))
    with pytest.raises(RuntimeError, match="99999"):
        SCEDMatcher(client=client, max_retries=2).match("Calculus")
    assert len(client.models.calls) == 3


def test_retries_rate_limits_but_not_client_errors(fake_client):
    client = fake_client(FakeAPIError(429), FakeAPIError(503), answer())
    assert SCEDMatcher(client=client).match("Calculus").code == "02121"

    client = fake_client(FakeAPIError(400))
    with pytest.raises(FakeAPIError):
        SCEDMatcher(client=client).match("Calculus")
    assert len(client.models.calls) == 1


def test_empty_course_rejected(fake_client):
    with pytest.raises(ValueError):
        SCEDMatcher(client=fake_client(answer())).match("  ", None)


def test_unknown_confidence_becomes_low(fake_client):
    result = SCEDMatcher(client=fake_client(answer(confidence="very sure"))).match("Calculus")
    assert result.confidence == "low"


def test_legacy_get_sced_match(fake_client):
    matcher = SCEDMatcher(client=fake_client(answer()))
    assert matcher.get_sced_match("Calculus") == "02121"
    code, name, description = matcher.get_sced_match("Calculus: limits", return_details=True)
    assert (code, name) == ("02121", "Calculus")
    assert "Course description: limits" in matcher.client.models.calls[-1]["contents"]

    failing = SCEDMatcher(client=fake_client(FakeAPIError(400)))
    assert failing.get_sced_match("Calculus") is None


def test_process_dataframe_dedupes_and_handles_missing(fake_client):
    client = fake_client(answer())
    df = pd.DataFrame(
        {
            "Course": ["Calculus", "Calculus", "AP Calc"],
            "Description": ["Limits", "Limits", float("nan")],
        }
    )
    out = SCEDMatcher(client=client).process_dataframe(df)
    assert list(out["SCED_Code"]) == ["02121"] * 3
    assert list(out["SCED_Course_Title"]) == ["Calculus"] * 3
    assert len(client.models.calls) == 2  # duplicate row matched once
    assert all("nan" not in call["contents"] for call in client.models.calls)
    assert list(df.columns) == ["Course", "Description"]  # input untouched


def test_process_dataframe_single_column_and_failures(fake_client):
    client = fake_client(answer("99999"))
    out = SCEDMatcher(client=client, max_retries=0).process_dataframe(pd.DataFrame({"x": ["?"]}))
    assert out["SCED_Code"].isna().all()


def test_process_dataframe_names_only(fake_client):
    client = fake_client(answer())
    df = pd.DataFrame({"Course": ["Calculus"], "Teacher": ["Smith"]})
    SCEDMatcher(client=client).process_dataframe(df, course_desc_col=False)
    assert "Smith" not in client.models.calls[0]["contents"]


def test_process_dataframe_bad_column(fake_client):
    with pytest.raises(KeyError):
        SCEDMatcher(client=fake_client(answer())).process_dataframe(
            pd.DataFrame({"a": ["x"]}), course_name_col="missing"
        )


def test_process_csv_file(fake_client, tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("﻿Course Title,Course Description\nCalculus,Limits\n", encoding="utf-8")
    dst = tmp_path / "out.csv"
    SCEDMatcher(client=fake_client(answer())).process_csv_file(src, dst)
    saved = pd.read_csv(dst, dtype=str)
    assert list(saved.columns)[0] == "Course Title"
    assert saved.loc[0, "SCED_Code"] == "02121"

    with pytest.raises(FileNotFoundError):
        SCEDMatcher(client=fake_client(answer())).process_csv_file(tmp_path / "nope.csv")
