"""Project docs are filled in: no template placeholders, README lists the commands."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_claude_md_has_no_placeholders():
    text = (ROOT / "CLAUDE.md").read_text()
    assert re.findall(r"<[^<>\n]+>", text) == []


def test_readme_has_commands_table():
    readme = ROOT / "README.md"
    assert readme.exists()
    text = readme.read_text()
    assert re.search(r"^\|.*\|\s*$\n^\|\s*:?-{3,}", text, re.MULTILINE), "no markdown table"
    assert "fantasygolf" in text


def test_design_documents_season_simulation_contract():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(
        r"^## [^\n]*`fantasygolf\.season_simulation`[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.season_simulation"
    section = match.group(1)
    names = (
        "simulate_season",
        "finish_event",
        "EventDraws",
        "EventSpec",
        "Cut",
        "unsupported_format",
        "actual_field",
    )
    for name in names:
        assert name in section, f"season simulation section does not document {name}"


def test_design_documents_roster_contract():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(
        r"^## [^\n]*`fantasygolf\.roster`[^\n]*\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert match, "docs/design.md has no section for fantasygolf.roster"
    section = match.group(1)
    for name in ("apply_action", "begin_playoffs", "RosterState", "Action", "UnresolvedRule"):
        assert name in section, f"roster section does not document {name}"


def test_design_documents_weekly_choice_contract():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(
        r"^## [^\n]*`fantasygolf\.weekly_choice`[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.weekly_choice"
    section = match.group(1)
    names = ("fit_choice", "predict_choices", "sample_fields", "compare_participation", "NO_START")
    for name in names:
        assert name in section, f"weekly choice section does not document {name}"


def test_design_documents_pl_forecast_contract():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(
        r"^## [^\n]*`fantasygolf\.pl_forecast`[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.pl_forecast"
    section = match.group(1)
    for name in ("simulate_pl", "EventDraws", "EventSetup", "ORDERING_VERSION", "settle_event"):
        assert name in section, f"pl_forecast section does not document {name}"


def test_design_documents_prize_forecast_gate():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(
        r"^## [^\n]*`fantasygolf\.prize_forecast`[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.prize_forecast"
    section = match.group(1)
    for name in ("evaluate_prizes", "PrizeResult", "supported", "hypothetical", "points_only"):
        assert name in section, f"prize_forecast section does not document {name}"
    readme = (ROOT / "README.md").read_text()
    assert "points_only" in readme and "hypothetical" in readme, "README names the prize modes"
