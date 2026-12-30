import json
from urllib.parse import quote

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from furnace import api, data
from furnace.api import app
from test_store import CASE, SI, UNSEARCHED, real, tables  # noqa: F401

client = TestClient(app)


def get(path, status=200, **params):
    r = client.get(path, params=params)
    assert r.status_code == status, r.text
    return r.json()


def test_five_addresses(tables):
    assert get("/events", flag="any")["total"] == 1
    s = get(f"/samples/{CASE}")
    assert s["sample_time"] == "2016-03-01T00:10:00" and s["models"][1]["low90"] is None
    assert get("/comparisons", sample_id=CASE)["model_gap"] == 0.4351275749306103 + 0.16
    assert len(get("/neighbors", sample_id=CASE, window=24, exclude_extreme="false")["cases"]) == 1
    e = get("/evidence", start="2016-02-29T20:00", end="2016-02-29T21:00", channel=["Tp4", "Fb"])
    assert e["returned"] == 4 and e["rows"][1]["restored"] is None


def test_actual_is_hidden_until_revealed(tables):
    for path, params in [(f"/samples/{CASE}", {}), ("/comparisons", {"sample_id": CASE}), ("/neighbors", {"sample_id": CASE}),
                         ("/neighbors", {"sample_id": UNSEARCHED})]:
        for hidden in (get(path, **params), get(path, reveal="false", **params)):
            text = json.dumps(hidden)
            assert hidden["si_revealed"] is False and "si" not in hidden
            assert not any(word in text for word in (str(SI), "error", "covers"))
        shown = get(path, reveal="true", **params)
        assert shown["si_revealed"] is True and shown["si"] == SI


SAMPLE_KEYS = {"id", "time", "estimate", "low90", "high90", "verdict", "hold_rules", "hold_channels", "review_channels"}


def test_screen_never_carries_the_actual(tables):
    found = get("/screen", reveal="true")
    assert set(found) == {"start", "hours", "channels", "verdicts", "cells", "stops", "samples", "scores"}
    assert [set(s) for s in found["samples"]] == [SAMPLE_KEYS]
    assert str(SI) not in json.dumps(found)


def test_screen_files_stay_inside_the_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "SCREEN", tmp_path / "dist")
    assert "npm run build" in get("/", 503)["detail"]
    get("/assets/app.js", 404)
    assert client.get("/docs").status_code == 200

    assets = tmp_path / "dist" / "assets"
    assets.mkdir(parents=True)
    (tmp_path / "dist" / "index.html").write_text("<p>화면</p>", "utf-8")
    (assets / "app.js").write_text("1", "utf-8")
    (assets / "font.woff2").write_bytes(b"1")
    secret = tmp_path / "secret.txt"
    secret.write_text("밖", "utf-8")
    assert client.get("/").text == "<p>화면</p>"
    script = client.get("/assets/app.js")
    assert script.text == "1" and script.headers["content-type"].startswith("text/javascript")
    assert client.get("/assets/font.woff2").headers["content-type"] == "font/woff2"
    for path in ("%2e%2e/%2e%2e/secret.txt", "..%2f..%2fsecret.txt", "..%5c..%5csecret.txt", quote(str(secret), safe=""),
                 quote("/" + secret.as_posix(), safe=""), "%2e%2e/index.html", ""):
        assert client.get(f"/assets/{path}").status_code == 404, path


@pytest.mark.parametrize(
    "path, params, status",
    [
        ("/samples/S209901010000", {}, 404),
        ("/comparisons", {"sample_id": "S209901010000"}, 404),
        ("/neighbors", {"sample_id": "S209901010000"}, 404),
        ("/samples/abc", {}, 422),
        (f"/samples/{CASE}", {"reveal": "maybe"}, 422),
        ("/comparisons", {}, 422),
        ("/neighbors", {"sample_id": CASE, "window": 7}, 422),
        ("/events", {"limit": 0}, 422),
        ("/events", {"channel": "Tp4' OR 1=1 --"}, 422),
        ("/evidence", {"start": "2016-01-01"}, 422),
        ("/evidence", {"start": "2016-01-01", "end": "2016-02-01"}, 422),
        ("/evidence", {"start": "2016-01-01", "end": "2016-01-02", "channel": "Si"}, 422),
    ],
)
def test_error_codes(tables, path, params, status):
    get(path, status, **params)


def test_only_get_and_missing_table(tables):
    for path in ("/events", f"/samples/{CASE}", "/comparisons", "/neighbors", "/evidence", "/screen"):
        assert client.post(path).status_code == 405
    (tables / "1_events.parquet").unlink()
    assert str(tables) not in json.dumps(get("/events", 503))


@real
def test_case_sample_matches_the_tables():
    """대표 시료(2016-03-01 00:10)의 API 값이 결과 표의 값과 끝자리까지 같다."""
    read = lambda name: pd.read_parquet(data.OUTPUTS / f"{name}.parquet")
    table = read("3_si_verdict").query("sample_id == @CASE").set_index("model")
    si = read("0_si").set_index("sample_id")["si"][CASE]
    shown = get("/comparisons", sample_id=CASE, reveal="true")
    assert shown["si"] == si
    for found in (get(f"/samples/{CASE}"), shown):
        assert [m["model"] for m in found["models"]] == ["hgb", "ridge27"]
        for m in found["models"]:
            row = table.loc[m["model"]]
            assert all(m[k] == row[k] for k in ("estimate", "low90", "high90", "verdict", "reason", "train_years"))
            assert ",".join(m["hold_rules"]) == row["hold_rules"]
    assert all(m["error"] == m["estimate"] - si for m in shown["models"])

    cases = read("4_neighbors").query("sample_id == @CASE and window == 24 and exclude_extreme").sort_values("rank")
    found = get("/neighbors", sample_id=CASE)
    assert [c["cand_si"] for c in found["cases"]] == cases["cand_si"].tolist()
    assert [c["distance"] for c in found["cases"]] == cases["distance"].tolist()
    if len(cases):
        assert pd.Timestamp(found["query_start"]) == cases["query_start"].iloc[0]
        assert pd.Timestamp(found["query_end"]) == cases["query_end"].iloc[0]

    cells = read("2_sensor_verdict").query("channel == 'Tp4' and '2016-02-29 20:00' <= time <= '2016-03-01 00:00'")
    rows = get("/evidence", start="2016-02-29T20:00", end="2016-03-01T00:00", channel="Tp4")["rows"]
    for k in ("observed", "restored", "tolerance", "verdict", "reason"):
        assert [r[k] for r in rows] == cells[k].tolist()
