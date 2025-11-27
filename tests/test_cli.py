from sced_matcher import cli


def test_lookup(capsys):
    assert cli.main(["lookup", "1001"]) == 0
    assert "01001\tEnglish/Language Arts I" in capsys.readouterr().out


def test_lookup_unknown(capsys):
    assert cli.main(["lookup", "99999"]) == 1


def test_search(capsys):
    assert cli.main(["search", "AP Calculus BC", "-n", "3"]) == 0
    assert "AP Calculus BC" in capsys.readouterr().out


def test_match_without_key(no_keys, capsys):
    assert cli.main(["match", "Calculus"]) == 2
    assert "API key" in capsys.readouterr().err


def test_base_url_needs_openai(capsys):
    assert cli.main(["match", "Calculus", "-p", "gemini", "--base-url", "http://localhost:11434/v1"]) == 2
    assert "--base-url" in capsys.readouterr().err
