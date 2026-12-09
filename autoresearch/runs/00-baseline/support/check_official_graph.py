"""Check official graph projections without changing local budget measurements."""

import copy
import json
from pathlib import Path
import sys
import tempfile

RESEARCH = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RESEARCH))
import runner  # noqa: E402


def main():
    """Exercise submission selection, source boundaries and real graph coverage."""
    fit = {"val_bpb": 2.0, "core": -3.0, "intercept": 0.1}
    with tempfile.TemporaryDirectory() as directory:
        research = Path(directory)
        (research / "graph").mkdir()
        evidence = "runs/fixture/artifacts/result.json"
        path = research / evidence
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        record = {"settings": {"rules_status": "Historical non-compliant fixture"}}
        mapping = {"run": "fixture", "budget": 14400, "status": "SCORED",
                   "status_evidence": evidence, "observed_at": "2026-10-21T10:00:00Z"}
        snapshot = {"fetched_at": "2026-10-21T11:00:00Z", "response": {"entries": []}, "submissions": {
            "sub-best": mapping | {"val_bpb": 0.7, "core": 0.3},
            "sub-worse": mapping | {"val_bpb": 0.8, "core": 0.2},
            "sub-failed": mapping | {"status": "FAILED", "val_bpb": 0.0, "core": 1.0},
            "sub-pending": mapping | {"status": "REVIEWING", "val_bpb": 0.0, "core": 1.0},
            "sub-incomplete": mapping | {"val_bpb": 0.0, "core": None},
            "sub-probe": mapping | {"budget": 600, "val_bpb": 0.0, "core": 1.0},
            "sub-invalid": mapping | {"val_bpb": True, "core": 0.4},
        }}
        board = research / "graph" / "leaderboard.json"
        board.write_text(json.dumps(snapshot))
        result = runner.official_results(research, {"fixture": record}, fit)["fixture"]
        assert result["submissionId"] == "sub-best"
        assert result["rank"] is None and result["compositeEstimated"]
        assert abs(result["composite"] - 0.6) < 1e-12
        assert result["rulesStatus"] == record["settings"]["rules_status"]
        # A listed entry wins, and only its current published composite/rank are used.
        snapshot["response"]["entries"] = [{"submissionId": "sub-worse", "rank": 2,
                                             "valBpb": 0.8, "core": 0.2, "composite": 0.9}]
        board.write_text(json.dumps(snapshot))
        result = runner.official_results(research, {"fixture": record}, fit)["fixture"]
        assert result["submissionId"] == "sub-worse" and result["composite"] == 0.9
        assert result["rank"] == 2 and not result["compositeEstimated"]
        assert result["observedAt"] == snapshot["fetched_at"]
        path.unlink()
        try:
            runner.official_results(research, {"fixture": record}, fit)
        except ValueError as error:
            assert "Missing run file" in str(error)
        else:
            raise AssertionError("Missing evidence must not produce a score")

    records = runner.read_records(RESEARCH)
    original = copy.deepcopy(records)
    graph = runner.graph_data(records, RESEARCH)
    assert records == original, "Display projections must not change the ledger"
    nodes = {node["id"]: node for node in graph["nodes"]}
    # Live coverage must follow today's snapshot rather than October 21's rank,
    # rejected submissions or assumptions that a run still has no local scores.
    snapshot = json.loads((RESEARCH / "graph/leaderboard.json").read_text())
    for entry in snapshot["response"]["entries"]:
        mapping = snapshot["submissions"].get(entry["submissionId"])
        if mapping is None:
            continue
        official = nodes[mapping["run"]]["officialResult"]
        assert official is not None
        assert official["submissionId"] == entry["submissionId"]
        assert official["rank"] == entry["rank"]
        assert official["results"]["val_bpb"]["value"] == entry["valBpb"]
        assert official["results"]["core"]["value"] == entry["core"]
    for record in records:
        assert nodes[record["id"]]["budgetResults"] == record["budget_results"]
    print("Official graph projection: PASS (selection, evidence, pending/failed, immutable local results)")


if __name__ == "__main__":
    main()
