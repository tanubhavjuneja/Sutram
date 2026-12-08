"""Regression cases from the December code review."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest

from aml import models
from aml.config import InvestigationConfig, PipelineConfig
from aml.insights import _big_lump, _same_party_call_then_transfer, build_insights
from aml.pipeline import Pipeline
from aml.report import _json, _overview_lines
from aml.service import InvestigationService


def test_import_rebuilds_all_evidence_and_repairs_an_incomplete_index(tmp_path):
    cfg = InvestigationConfig(case_root=str(tmp_path / "cases"), llm_provider="none")
    svc = InvestigationService(case_root=cfg.case_root, config=cfg)
    case = svc.create_case("Sequential imports")
    bank = tmp_path / "may.csv"
    bank.write_text("account_no,account_name,timestamp,amount\nA01,Alice,2025-05-01,41\n")
    old_note = tmp_path / "first.md"
    old_note.write_text("Alice confirmed the May deposit.")
    new_note = tmp_path / "second.md"
    new_note.write_text("June statements are ready.")
    first = svc.ingest(case.case_id, [str(bank), str(old_note)])
    assert len(first["added"]) == 2
    old_chunks = svc.build_index(svc.load_case(case.case_id)).chunks
    assert len(old_chunks) == 1
    second = svc.ingest(case.case_id, [str(new_note)])
    assert len(second["added"]) == 1

    # Simulate the empty persisted index produced by an older duplicate import.
    case = svc.load_case(case.case_id)
    svc.store.save_index(case, pd.DataFrame(), [], {})
    assert svc.ingest(case.case_id, [str(new_note)])["added"] == []

    reopened = InvestigationService(case_root=cfg.case_root, config=cfg)
    index = reopened.build_index(reopened.load_case(case.case_id))
    assert index.events["source_file"].tolist() == ["may.csv"]
    assert [c.text for c in index.chunks] == [old_note.read_text(), new_note.read_text()]
    assert index.chunks[0].chunk_id == old_chunks[0].chunk_id
    assert len({c.chunk_id for c in index.chunks}) == 2


def test_simultaneous_imports_preserve_both_sources(tmp_path):
    cfg = InvestigationConfig(case_root=str(tmp_path / "cases"), llm_provider="none")
    svc = InvestigationService(case_root=cfg.case_root, config=cfg)
    case = svc.create_case("Simultaneous imports")

    def add(label):
        path = tmp_path / f"{label}.md"
        path.write_text(f"Statement from {label}.")
        worker = InvestigationService(case_root=cfg.case_root, config=cfg)
        return worker.ingest(case.case_id, [str(path)])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(add, ["May", "June"]))
    reopened = svc.load_case(case.case_id)
    assert len(reopened.evidence) == len(svc.build_index(reopened).chunks) == 2


def test_tied_scores_never_rank_by_entity_id():
    scores = {"signal": {"A": 0, "B": 0, "C": .8, "D": .8}}
    df = pd.DataFrame({"entity_id": list("ABCD")})
    for fuse in (models.fuse_rank_borda, models.fuse_rank_average):
        ranking = {r["entity_id"]: r["score"] for r in fuse(scores, df).rank}
        assert ranking["A"] == ranking["B"] == 0
        assert ranking["C"] == ranking["D"] > 0


def test_identical_accounts_have_no_alerts_in_report(tmp_path):
    bank = tmp_path / "bank.csv"
    pd.DataFrame([{"account_no": actor, "timestamp": stamp, "amount": 100}
                  for actor in ["ACCT1", "ACCT2", "ACCT3"]
                  for stamp in pd.date_range("2025-01-01", periods=31, freq="h")]).to_csv(bank, index=False)
    res = Pipeline().run([str(bank)])
    assert len(res.rankings) == 3
    assert all(r["score"] == 0 for r in res.rankings)
    assert build_insights(res) == []
    assert _json(res, PipelineConfig())["summary"]["people_who_stand_out"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_time_matches_use_actor_and_counterparty(reverse):
    # Other actors and other recipients have closer transfers than the true one.
    rows = [("cdr", "A", "C", 0), ("cdr", "A", "C", 1),
            ("bank", "B", "C", 2), ("bank", "A", "D", 3), ("bank", "A", "C", 4)]
    df = pd.DataFrame(rows, columns=["source", "entity_id", "counterparty_id", "minute"])
    minutes = -df.minute if reverse else df.minute
    df["timestamp"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(minutes, unit="m")
    model = models.fit_time_correlation_backward if reverse else models.fit_time_correlation
    assert model(df) == {"A": pytest.approx(1 / 3)}
    assert model(df.iloc[:-1]) == {}
    if reverse:
        assert not _same_party_call_then_transfer(SimpleNamespace(unified=df), "A", 30)[0]


def test_constant_degree_network_allows_remaining_models_to_run(tmp_path):
    path = tmp_path / "bank.csv"
    pd.DataFrame([{"account_no": f"A{i}", "counterparty": f"A{(i+1)%8}",
                   "timestamp": ts, "amount": 100}
                  for i in range(8) for ts in pd.date_range("2025-01-01", periods=31, freq="h")]
                 ).to_csv(path, index=False)
    res = Pipeline().run([str(path)])
    assert "network" not in res.model_scores
    assert models.fit_oddball_signed(res.unified) == {}
    assert "benford" in res.model_scores
    assert any("network" in warning for warning in res.warnings)


def test_chain_requires_enough_ordered_debits_and_scores_endpoints():
    df = pd.DataFrame({"source": "bank", "entity_id": list("ABC"),
                       "counterparty_id": list("BCD"), "direction": "debit",
                       "amount": 12000, "timestamp": pd.date_range("2025-01-01", periods=3)})
    assert set(models.fit_chain(df, amount_x=1)) == set("ABCD")
    assert not models.fit_chain(df.iloc[::-1].assign(timestamp=df.timestamp.tolist()), amount_x=1)
    assert not models.fit_chain(df.assign(direction=["debit", "credit", "debit"]), amount_x=1)
    assert not models.fit_chain(df.assign(entity_id=["A", "B", "X"]), amount_x=1)


def test_report_requires_an_observed_quiet_period():
    dates = pd.date_range("2025-01-01", periods=25)
    df = pd.DataFrame({"entity_id": "A", "source": "bank", "timestamp": dates,
                       "amount": [100000, 80000] + [20] * 23})
    assert not _big_lump(SimpleNamespace(unified=df), "A")[0]
    df.loc[1, "amount"] = 150000  # largest payment precedes the gap
    df.loc[2:, "entity_id"] = "B"
    df.loc[20:, "entity_id"] = "A"
    assert _big_lump(SimpleNamespace(unified=df), "A")[0]


def test_unscored_run_is_identified_in_report():
    result = Pipeline().run([])
    assert "No model produced scores" in " ".join(_overview_lines(result, []))
    data = _json(result, PipelineConfig())
    assert data["sufficiency"]["network"]["status"] == "BLOCKED"
    assert "warnings" in data


def test_truth_mapping_handles_fuzzy_match_and_unmatched_name():
    from eval import map_truth_to_entities

    truth = pd.DataFrame({"name": ["Katherine Miller", "Entirely Different"]})
    registry = SimpleNamespace(entity_id_by_identifier={}, name_to_entity={"Katherine Millar": "E1"})
    mapped = map_truth_to_entities(truth, registry)
    assert list(mapped["entity_ids"]) == [{"E1"}, set()]
