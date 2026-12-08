"""Tests for the newest feature round only: meta fusion, deep models
(LSTM autoencoder + TGN-lite GNN) and the new report views."""

# aml first: it eagerly imports torch, which is only stable before the
# heavy pandas/sklearn stack has loaded on Windows.
from aml.pipeline import Pipeline
from aml.report import generate_report

import pandas as pd
import pytest


def _run(paths, **kw):
    return Pipeline(min_events_per_entity=8, **kw).run(paths, with_models=True)


def _dense_df(n_entities: int = 20, n_events: int = 30, seed: int = 3) -> pd.DataFrame:
    """Dense synthetic unified frame: every entity has >= n_events rows."""
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_entities):
        t0 = pd.Timestamp("2024-01-01") + pd.Timedelta(days=seed)
        for i in range(n_events):
            rows.append({
                "entity_id": f"E{e:04d}",
                "counterparty_id": f"C{(e + i) % n_entities:04d}",
                "timestamp": t0 + pd.Timedelta(hours=i * 3),
                "amount": float(rng.lognormal(7, 0.6)),
                "source": ["bank", "cdr", "social"][i % 3],
                "event_type": ["transaction", "call", "post"][i % 3],
                "location": f"T{e % 8}",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# meta fusion
# ---------------------------------------------------------------------------
def test_meta_fusion_returns_ranking_and_falls_back(synthetic_dir, monkeypatch):
    paths = [str(p) for p in sorted(synthetic_dir.glob("sources/*"))]
    res = _run(paths)
    assert res.rankings

    from aml import fusion_meta
    from aml.fusion_meta import fuse_rank_meta
    meta = fuse_rank_meta(res.model_scores, res.unified)
    assert len(meta.rank) == len(res.rankings)
    assert meta.rank

    monkeypatch.setattr(fusion_meta, "_ASSET",
                        synthetic_dir / "does_not_exist.joblib")
    fusion_meta._loaded.update({"clf": None, "path": None})
    fallback = fuse_rank_meta(res.model_scores, res.unified)
    assert fallback.rank, "Borda fallback must still rank"
    assert getattr(fallback, "fallback", False)


def test_pipeline_meta_fusion_end_to_end(synthetic_dir):
    paths = [str(p) for p in sorted(synthetic_dir.glob("sources/*"))]
    res = _run(paths, fusion="meta")
    assert res.rankings
    assert all(0.0 <= r["score"] <= 1.0 for r in res.rankings)


# ---------------------------------------------------------------------------
# deep models (torch optional — skip silently if unavailable)
# ---------------------------------------------------------------------------
@pytest.fixture
def torch_ok():
    from aml.models import _torch
    torch = _torch()
    return torch is not None


def test_statml_lstm_scores_entities(dense_df, torch_ok):
    if not torch_ok:
        pytest.skip("torch not installed")
    from aml.models import fit_statml_lstm
    scores = fit_statml_lstm(dense_df, epochs=4)
    assert len(scores) == dense_df["entity_id"].nunique()
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_network_tgn_scores_entities(dense_df, torch_ok):
    if not torch_ok:
        pytest.skip("torch not installed")
    from aml.models import fit_network_tgn
    scores = fit_network_tgn(dense_df, epochs=10)
    # the graph includes counterparty nodes, not just the reporting entities
    expected = (dense_df["entity_id"].nunique()
                + dense_df["counterparty_id"].nunique())
    assert len(scores) == expected
    assert all(0.0 <= v <= 1.0 for v in scores.values())


# ---------------------------------------------------------------------------
# report views (network ego-graph, activity map, per-person drill-down)
# ---------------------------------------------------------------------------
def test_report_contains_new_views(synthetic_dir, tmp_path):
    paths = [str(p) for p in sorted(synthetic_dir.glob("sources/*"))]
    res = _run(paths)
    from aml.config import PipelineConfig
    written = generate_report(res, PipelineConfig(), tmp_path)

    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Connections between reviewed people" in md
    assert "Records by location" in md
    assert "A closer look at the people who stand out" in md

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Connections between reviewed people" in html
    assert "Records by location" in html
    assert "Read chart values" in html
    assert "Direct records and shared identifiers" in md
    assert 'alt=""' not in html

    charts = {p.name for p in (tmp_path / "charts").glob("*.png")}
    assert "network.png" in charts
    assert "map.png" in charts
    assert any(name.startswith("entity_") for name in charts)

    assert (tmp_path / "report.pdf").stat().st_size > 0


def test_entity_timeline_renders_any_eid(synthetic_dir, tmp_path):
    from aml.visuals import render_entity_timeline
    paths = [str(p) for p in sorted(synthetic_dir.glob("sources/*"))]
    res = _run(paths)
    eid = res.rankings[0]["entity_id"]
    img = render_entity_timeline(res, tmp_path, eid)
    assert img.exists() and img.stat().st_size > 0


def test_location_chart_keeps_codes_and_maps_only_explicit_coordinates():
    from types import SimpleNamespace
    from aml.visuals import location_data, location_points

    labels = [" T1 ", "T1", None, " ", "Tower 20 70", "19.0, 72.5", "91, 0"]
    res = SimpleNamespace(unified=pd.DataFrame({"location": labels, "entity_id": "A",
                                                "source": "cdr"}), rankings=[])
    table = location_data(res)
    assert table.rows[0] == ("T1", 2)
    assert "2 of 7 records have no location" in table.note
    assert [(p["label"], p["lat"], p["lon"]) for p in location_points(res)] == [
        ("19.0, 72.5", 19, 72.5)]


def test_relationship_counts_separate_direct_records_and_shared_identifiers():
    from types import SimpleNamespace
    from aml.visuals import relationship_data

    events = [
        ("A", "B", "cdr", "00:00", None), ("A", "B", "cdr", "00:01", "  "),
        ("A", "B", "bank", "00:23", "T1"), ("B", "A", "bank", "00:24", "T1"),
        ("A", "X", "bank", "01:00", None), ("B", "X", "bank", "01:00", None),
        ("A", None, "cdr", "01:00", "T2"), ("B", None, "cdr", "02:00", "T2"),
    ]
    df = pd.DataFrame(events, columns=["entity_id", "counterparty_id", "source", "timestamp", "location"])
    df["timestamp"] = "2026-01-01 " + df.timestamp
    res = SimpleNamespace(unified=df, entity_map=None,
                          rankings=[{"entity_id": x, "score": .8} for x in ("A", "B")])
    assert relationship_data(res).rows == [("A\nB", 4, 1, 2, 1)]
    assert relationship_data(res, tol_minutes=5).rows[0][2] == 0


def test_activity_counts_rows_and_marks_empty_periods():
    from aml.visuals import activity_data

    df = pd.DataFrame({"timestamp": ["2025-01-01", "2025-01-03", "bad"],
                       "source": ["bank", "bank", "cdr"], "entity_id": [None, "A", "B"]})
    counts, unit, missing = activity_data(df)
    assert (unit, missing) == ("day", 1)
    assert counts.bank.tolist() == [1, 0, 1]


@pytest.fixture
def dense_df():
    return _dense_df()
