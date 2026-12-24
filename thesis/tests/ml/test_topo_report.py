"""Verify the frozen E2-topo publication and both binding re-training decisions."""

from copy import deepcopy
import json
import re

import pytest

from experiments.e2_topo import report_e2_topo as report
from experiments.e2_topo import topo_report_render as render
from ml.eval.topo_rollout import EXPERT, SHIELDED, episode_metrics
from tools.dod import CCR07A_BUDGET_DISCLOSURE, CCR07_LIMITATION, CCR07_RUN, CCR07_VERDICTS, REPO


@pytest.fixture(scope="module")
def inputs():
    return tuple(json.loads((REPO / path).read_bytes()) for path in (CCR07_RUN, report.E0_SUMMARY))


@pytest.fixture(scope="module")
def official_summary(inputs):
    return report.make_summary(*inputs)


def test_accepts_no_retraining_required_with_valid_methodology(inputs):
    official, e0 = inputs
    run = deepcopy(official)
    experts = next(b["episodes"] for b in run["evaluations"]
                   if (b["topology"], b["n_agents"], b["regime"]) == ("topo_5way", 5, EXPERT))
    changed = {}
    # Put the five-way decision cell exactly on the success and contact boundaries.
    failure_contacts = ["simultaneous", *(["wall"] * 4), *(["robot_robot"] * 4), *([None] * 18)]
    for block in run["evaluations"]:
        identity = block["topology"], block["n_agents"], block["mode"], block["regime"]
        if identity != ("topo_5way", 5, SHIELDED, "Curriculum"):
            continue
        rows = [dict(row) for row in experts]
        if block["policy_seed"] == 0:
            for row, contact in zip(rows, failure_contacts):
                row.update(physical_success=False, finish_time=None, collision=contact is not None,
                           first_contact=contact, timeout=contact is None)
        block.update(episodes=rows, metrics=episode_metrics(rows, experts))
        changed[block["policy_seed"]] = block
    summary = report.make_summary(run, e0)
    assert summary["methodological_status"] == "PASS"
    assert summary["verdict"] == CCR07_VERDICTS[0]
    assert summary["retraining_counts"]["topo_5way"] == dict(
        episodes=250, physical_success=223, wall_or_simultaneous=5, robot_robot_or_simultaneous=5,
    )

    block = changed[0]
    block["episodes"][27].update(physical_success=False, finish_time=None, timeout=True)
    block["metrics"] = episode_metrics(block["episodes"], experts)
    assert report.make_summary(run, e0)["verdict"] == CCR07_VERDICTS[1]


def test_accepts_retraining_recommended_with_valid_methodology(inputs, official_summary):
    run, _ = inputs
    assert official_summary["provenance"] == run["provenance"]
    assert official_summary["evaluations"] == run["evaluations"]
    assert official_summary["methodological_status"] == "PASS"
    assert official_summary["verdict"] == CCR07_VERDICTS[1]
    assert official_summary["retraining_counts"] == {
        "topo_3way": dict(episodes=250, physical_success=248, wall_or_simultaneous=1, robot_robot_or_simultaneous=0),
        "topo_5way": dict(episodes=250, physical_success=185, wall_or_simultaneous=8, robot_robot_or_simultaneous=47),
    }
    assert len(official_summary["contrasts"]) == 16
    unavailable = [row for row in official_summary["four_way"] if row["n_agents"] == 2 and row["mode"] == SHIELDED]
    assert len(unavailable) == 3
    assert all(row["physical_success"] == "N/A — no frozen reference" for row in unavailable)


def test_rejects_invalid_provenance_or_inconsistent_metrics(inputs):
    official, e0 = inputs
    invalid_provenance = deepcopy(official)
    invalid_provenance["provenance"]["benchmark_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recorded run provenance"):
        report.make_summary(invalid_provenance, e0)

    invalid_order = deepcopy(official)
    invalid_order["evaluations"][-1]["episodes"].reverse()
    with pytest.raises(ValueError, match="ordered benchmark"):
        report.make_summary(invalid_order, e0)

    invalid_metrics = deepcopy(official)
    metric = invalid_metrics["evaluations"][-1]["metrics"]
    metric["physical_success"] = 1 - metric["physical_success"]
    with pytest.raises(AssertionError):
        report.make_summary(invalid_metrics, e0)

    invalid_e0 = deepcopy(e0)
    invalid_e0["cells"][0]["n_rejected"] += 1
    with pytest.raises(AssertionError):
        report.make_summary(official, invalid_e0)


def test_report_links_and_english_plot_titles_and_legends(tmp_path, official_summary):
    render.write_publication(tmp_path, official_summary)
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert official_summary["verdict"] in markdown
    assert "Prof. dr. Radu Tudor Ionescu" in markdown
    assert "N/A — no frozen reference" in markdown
    assert "35.28%" in markdown
    assert CCR07_LIMITATION in markdown
    assert CCR07A_BUDGET_DISCLOSURE in markdown
    assert json.loads((tmp_path / "summary.json").read_bytes()) == official_summary
    links = set(re.findall(r"\]\(([^)]+)\)", markdown))
    outputs = {path.name for path in tmp_path.iterdir() if path.name != "report.md"}
    local_links = {link for link in links if not link.startswith("../")}
    assert local_links == outputs
    for link in links - local_links:
        assert ((REPO / report.OUTPUT).parent / link.removeprefix("../")).is_file()
    for suffix, signature in ((".png", b"\x89PNG\r\n\x1a\n"), (".pdf", b"%PDF-")):
        plots = list(tmp_path.glob(f"*{suffix}"))
        assert {path.stem for path in plots} == {render.SUCCESS_FIGURE, render.CONTRAST_FIGURE}
        assert all(path.read_bytes().startswith(signature) for path in plots)

    success = render._success_figure(official_summary)
    contrasts = render._contrast_figure(official_summary)
    assert success.texts[0].get_text() == "Physical success across junction topologies"
    assert contrasts.texts[0].get_text() == "Paired effects on out-of-distribution physical success"
    assert [ax.get_title() for ax in success.axes] == [
        "Passthrough · N = 2", "Passthrough · N = 5", "Aegis Z1 Follow · N = 2", "Aegis Z1 Follow · N = 5",
    ]
    assert [ax.get_title() for ax in contrasts.axes] == ["Curriculum − Uniform", "Curriculum − Anti"]
    assert [label.get_text() for label in success.legends[0].get_texts()] == ["Curriculum", "Uniform", "Anti"]
    assert [label.get_text() for label in contrasts.legends[0].get_texts()] == ["Mean and 95% interval"]
