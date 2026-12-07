import json

from recoengine.cli import main


def test_cli_evaluate_table(capsys):
    assert main(["evaluate"]) == 0
    out = capsys.readouterr().out
    assert "global-mean" in out
    assert "hybrid" in out
    assert "RMSE" in out


def test_cli_evaluate_json(capsys):
    assert main(["evaluate", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 5
    assert {r["model"] for r in rows} == {
        "global-mean", "popularity", "matrix-factorisation",
        "content-based", "hybrid"}


def test_cli_recommend(capsys):
    assert main(["recommend", "--user", "0", "--n", "3"]) == 0
    out = capsys.readouterr().out
    assert "Top 3 for user 0" in out
    assert "predicted" in out
