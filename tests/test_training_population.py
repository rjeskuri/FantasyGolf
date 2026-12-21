"""Offline reconstruction and replay of a fictional archived population."""

import hashlib
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from fantasygolf import research
from fantasygolf.baseline_features import build_features, event_coverage
from fantasygolf.baseline_models import ForecastScope, forecast
from fantasygolf.research_inputs import load_inputs
from test_research_cli import schedule_entry
from test_research_inputs import write_csv, write_json, write_workbook

PROFILE = "archived-v1"
SOURCES = "archived-sources.json"
CARDS = "manual/historical_tour_cards.csv"
COLLEGE = "manual/college_class_matches.csv"
FORM = "manual/entry_form.xlsx"
DB = "fantasygolf.duckdb"
URL = "https://golf.example.test"
CAPTURE = "2020-10-01T12:00:00Z"
EARLY = "2019-12-10T12:00:00Z"
LATE = "2019-12-30T12:00:00Z"
TARGET = 2020
ALDER, BIRCH, FEEDER, CARD, LATER, WITHDREW = (
    f"pgatour:{number}" for number in range(82001, 82007)
)
NAMES = dict(
    zip(
        (ALDER, BIRCH, FEEDER, CARD, LATER, WITHDREW),
        ("Amos Alder", "Bert Birch", "Fenn Frost", "Cyril Cloud", "Lyle Lark", "Wynn West"),
        strict=True,
    )
)
FILLERS = [f"pgatour:{number}" for number in range(82101, 82120)]
NAMES.update({player: f"Fixture Golfer {n}" for n, player in enumerate(FILLERS, 1)})
GROUPS = {1: [BIRCH, ALDER], **{n: [player] for n, player in enumerate(FILLERS, 2)}}
CARD_HEADER = ["season", "known_on", "route", "list_rank", "name", "url", "player_id"]
COLLEGE_HEADER = ["class_year", "known_by", "rank", "name", "url", "player_id"]
REFERENCE = Path(__file__).parent / "fixtures" / "training_population"
ESTIMATORS = ("shared_core", "shared_pathways", "interactions", "separate")


def edition(year, *, second=False):
    # Each edition has a new series. Neither candidate has an advantage from prior starts
    # at this series in the symmetric event-model control.
    return f"R{year}{140 + 2 * (year - 2011) + int(second):03}"


SCOPE = [
    {"event_id": edition(TARGET), "start_date": "2020-02-05", "purse": 100, "weight": 1.0},
    {
        "event_id": edition(TARGET, second=True),
        "start_date": "2020-03-05",
        "purse": 300,
        "weight": 1.0,
    },
]


def card(year, known_on, player):
    return (year, known_on, "kft", 9, NAMES[player], f"{URL}/cards/{year}", player)


def college(year, known_by, rank):
    return (year, known_by, rank, NAMES[FEEDER], f"{URL}/college/{year}", FEEDER)


def recording(root, path, data, downloaded=CAPTURE):
    write_json(root / path, {"url": f"{URL}/{path}", "downloaded": downloaded, "data": data})


def write_feeder(root, year, *, school=False):
    events = [schedule_entry(f"H{year}801", "Fixture Ferry Open", year, "Dec 1 - 2", 50, "")]
    if school:
        events.append(schedule_entry(f"R{year}802", "PGA TOUR Q-School", year, "Dec 7 - 8", 50, ""))
    recording(root, f"raw/developmental/schedule-{year}.json", events)
    for event in events:
        event_id = event["tournamentId"]
        qschool = event_id.startswith("R")
        players = FILLERS.copy()
        players.insert(3 if qschool else 1, FEEDER)
        rows = []
        for place, player in enumerate(players, 1):
            tied = {4: "T4", 5: "T4"} if qschool else {2: "T2", 3: "T2"}
            rows.append(
                {
                    "id": player.split(":")[1],
                    "name": NAMES[player],
                    "position": tied.get(place, str(place)),
                    "rounds": [69, 71],
                }
            )
        rows.append(
            {
                "id": WITHDREW.split(":")[1],
                "name": NAMES[WITHDREW],
                "position": "WD",
                "rounds": ["-", "-"],
            }
        )
        recording(
            root,
            f"raw/developmental/{event_id}.json",
            {"id": event_id, "players": rows},
            f"{year}-12-{'20' if qschool else '03'}T12:00:00Z",
        )


def archived_inputs(root, *, pathway=False):
    root.mkdir()
    with duckdb.connect(str(root / DB)) as con:
        con.execute(
            "CREATE TABLE players (player_id TEXT, full_name TEXT, country TEXT, "
            "birth_date DATE, turned_pro INTEGER)"
        )
        con.execute("CREATE SCHEMA pga_archive")
        con.execute(
            "CREATE TABLE pga_archive.tournament_results (season BIGINT, event_id TEXT, "
            '"Player" TEXT, "Position" TEXT, player_id TEXT, money_usd DOUBLE, '
            "check_status TEXT)"
        )
        con.execute(
            "CREATE TABLE season_stats (player_id TEXT, season_label INTEGER, "
            "stat_id TEXT, measure TEXT, value DOUBLE)"
        )
        con.executemany("INSERT INTO players VALUES (?, ?, 'XYZ', NULL, NULL)", NAMES.items())
        for year in range(2011, TARGET + 1):
            prices = {2019: (100, 300), 2020: (1000, 2000)}
            if pathway:
                prices.update({2011: (30, 70), 2012: (20, 80), 2013: (100, 300)})
            a, b = prices.get(year, (100, 100))
            first = edition(year)
            second = f"R{year}014" if pathway and year == 2013 else edition(year, second=True)
            events = [
                schedule_entry(first, "Fixture Spring Open", year, "Feb 5 - 8", a, "500 pts"),
                schedule_entry(second, "Fixture Spring Classic", year, "Mar 5 - 8", b, "500 pts"),
                schedule_entry(
                    f"R{year}027", "Fixture Playoff", year, "Aug 5 - 8", 500, "2000 pts"
                ),
            ]
            payments = [(first, ALDER, "1", a), (second, BIRCH, "1", b)]
            if pathway and year == 2013:
                fall = "R2013189"
                events.append(
                    schedule_entry(fall, "Fixture Fall Open", year, "Oct 3 - 6", 500, "500 pts")
                )
                payments.extend(
                    [(first, WITHDREW, "WD", 0), (first, LATER, "DNS", 0), (fall, LATER, "1", 500)]
                )
            if pathway and year == 2015:
                # One sound board and one sibling that pays only half its purse.
                payments[1] = (second, BIRCH, "1", b / 2)
            con.executemany(
                "INSERT INTO pga_archive.tournament_results VALUES (?, ?, ?, ?, ?, ?, "
                "'winner and payout match')",
                [
                    (year, event, NAMES[player], place, player, paid)
                    for event, player, place, paid in payments
                ],
            )
            con.executemany(
                "INSERT INTO season_stats VALUES (?, ?, '02675', ?, ?)",
                [
                    (player, year, measure, value)
                    for player in (ALDER, BIRCH)
                    for measure, value in [("AVG", 0.25), ("MEASURED ROUNDS", 40)]
                ],
            )
            recording(root, f"raw/analytics-schedules/{year}.json", events)
    write_workbook(root / FORM, {n: [NAMES[p] for p in players] for n, players in GROUPS.items()})
    award = (
        card(2015, "2014-11-01T12:00:00Z", CARD)
        if pathway
        else card(
            2020,
            "2019-11-01T12:00:00Z",
            CARD,
        )
    )
    ranking = (
        college(2018, "2018-12-10T12:00:00Z", 6)
        if pathway
        else college(
            2019,
            "2019-12-21T12:00:00Z",
            6,
        )
    )
    write_csv(root / CARDS, CARD_HEADER, [award])
    write_csv(root / COLLEGE, COLLEGE_HEADER, [ranking])
    if pathway:
        write_feeder(root, 2018)
    write_feeder(root, 2019, school=True)
    required = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    write_json(root / SOURCES, {"required": required})
    return root


def panel(root, cutoff=EARLY):
    bundle = load_inputs(root, input_profile=PROFILE, decision_date=cutoff[:10])
    return bundle, build_features(bundle, decision_at=cutoff, target_season=TARGET)


def at(frame, year, player):
    return frame.set_index(["year", "player_id"], verify_integrity=True).loc[(year, player)]


def run_spec(root, method, *, run_id=None, **options):
    return {
        "run_id": run_id or method,
        "input_root": root.name,
        "input_profile": PROFILE,
        "target_season": TARGET,
        "cutoff": EARLY,
        "method": method,
        "seed": 11,
        "scope": {"events": SCOPE},
        **options,
    }


def research_run(tmp_path, spec):
    path = tmp_path / "run.json"
    write_json(path, spec)
    return research.run(path, tmp_path / "runs", offline=True)


def test_dated_feeder_only_members_and_non_earners(tmp_path):
    root = archived_inputs(tmp_path / "data", pathway=True)
    _, early = panel(root)
    _, late = panel(root, LATE)

    # Fenn has no PGA starts, skill seasons, card or form entry. A preceding feeder result
    # is sufficient for training membership, but 2019 payouts cannot confer membership.
    feeder = at(early.features, 2019, FEEDER)
    assert feeder["cohort"] == "limited with feeder"
    assert feeder["known_graduate"] == 0
    assert feeder["kft_starts"] == 1
    assert feeder["kft_finish"] == pytest.approx(18 / 19)  # T2 of 20 scored finishers
    zero = at(early.labels, 2019, FEEDER)
    assert zero[["points", "share_bps", "starts"]].tolist() == [0, 0, 0]
    assert pd.isna(zero["conditional_bps"])
    assert bool(at(early.evidence, 2020, FEEDER)["lag1_share_bps"])

    # A pre-ranking KFT card supplies membership independently of an absent class rank.
    old_card = at(early.features, 2015, CARD)
    assert old_card["known_graduate"] == 1
    assert old_card["cohort"] == "limited with feeder"
    assert not bool(at(early.evidence, 2015, CARD)["graduate_strength"])
    assert pd.isna(at(early.labels, 2015, CARD)["points"])

    assert feeder["college_strength"] == pytest.approx(0.8)  # rank 6, (26 - 6) / 25
    before = at(early.features, 2020, FEEDER)
    after = at(late.features, 2020, FEEDER)
    assert before["college_strength"] == after["college_strength"] == pytest.approx(0.8 * 0.65)
    assert not bool(at(early.evidence, 2020, FEEDER)["pga_qschool"])
    assert after["pga_qschool"] == 1
    assert after["q_card"] == 1
    assert after["q_finish"] == pytest.approx(16 / 19)  # T4 of 20 scored finishers
    other = at(late.features, 2020, FILLERS[-1])
    assert other["pga_qschool"] == 1
    assert other["q_card"] == 0


def test_earlier_seasons_supply_lags_without_future_outcomes(tmp_path):
    root = archived_inputs(tmp_path / "data", pathway=True)
    inputs, before = panel(root)
    assert before.features["year"].min() == before.labels["year"].min() == 2014
    opening = at(before.features, 2014, ALDER)
    third = 3000  # 2011: 30 / 100 of the budget
    second = 2000  # 2012: 20 / 100
    first = 10_000 * 100 / (100 + 0.75 * 300)  # 2013: major weight and no fall board
    assert opening["lag1_share_bps"] == pytest.approx(first)
    assert opening["lag2_share_bps"] == pytest.approx(second)
    assert opening["rolling_share_bps"] == pytest.approx((4 * first + 2 * second + third) / 7)
    assert at(before.features, 2014, WITHDREW)["lag1_starts"] == 1
    assert LATER not in set(before.features["player_id"])  # DNS plus a post-playoff win

    audit = event_coverage(inputs, season=2013).set_index("event_id")
    assert set(audit.index) == {edition(2013), "R2013014"}
    assert audit["eligible"].all() and audit["field_complete"].all()
    assert audit.loc["R2013014", ["weight", "paid_total"]].tolist() == [0.75, 300]
    field = inputs.labels["fields"]
    assert set(field.loc[field["event_id"].eq(edition(2013)), "player_id"]) == {ALDER, WITHDREW}
    partial = event_coverage(inputs, season=2015).set_index("event_id")
    assert bool(partial.at[edition(2015), "eligible"])
    assert not bool(partial.at[edition(2015, second=True), "reconciled"])
    assert pd.isna(at(before.labels, 2015, ALDER)["share_bps"])
    assert not bool(at(before.evidence, 2016, ALDER)["lag1_share_bps"])
    assert pd.isna(at(before.features, 2016, ALDER)["lag1_share_bps"])

    spec = run_spec(root, "event-base-v1", run_id="before-late-inputs")
    first_run = research_run(tmp_path, spec)
    with duckdb.connect(str(root / DB)) as con:
        # Give the 2020 winner's money to a new player without altering the board total.
        con.execute(
            'UPDATE pga_archive.tournament_results SET "Player" = ?, player_id = ? '
            "WHERE event_id = ?",
            [NAMES[LATER], LATER, edition(TARGET)],
        )
    write_csv(
        root / CARDS,
        CARD_HEADER,
        [
            card(2015, "2014-11-01T12:00:00Z", CARD),
            card(2020, "2019-12-20T12:00:00Z", LATER),
        ],
    )
    write_csv(
        root / COLLEGE,
        COLLEGE_HEADER,
        [
            college(2018, "2018-12-10T12:00:00Z", 6),
            college(2019, "2019-12-20T12:00:00Z", 1),
        ],
    )
    _, replay = panel(root)
    pd.testing.assert_frame_equal(before.features, replay.features)
    pd.testing.assert_frame_equal(before.evidence, replay.evidence)
    pd.testing.assert_frame_equal(
        before.labels.query("year < 2020"), replay.labels.query("year < 2020")
    )
    rerun = research_run(tmp_path, {**spec, "run_id": "same-cutoff-new-inputs"})
    assert rerun["hashes"]["inputs"] != first_run["hashes"]["inputs"]
    for file in ("forecasts.csv", "picks.csv"):
        assert rerun["outputs"][file] == first_run["outputs"][file]
    values = pd.read_csv(tmp_path / "runs" / spec["run_id"] / "forecasts.csv")
    assert values["expected_points"].gt(0).all()  # equality of two empty forecasts cannot pass

    _, after = panel(root, LATE)
    assert at(after.features, 2020, FEEDER)["college_strength"] == pytest.approx(1.0)
    assert at(after.features, 2020, LATER)["known_graduate"] == 1


@pytest.mark.parametrize(
    "missing",
    [
        "raw/developmental/schedule-2019.json",
        "raw/analytics-schedules/2013.json",
        "manual/tour_graduates.csv",
    ],
    ids=["developmental-calendar", "historical-pga-calendar", "graduate-list"],
)
def test_archived_profile_rejects_omitted_historical_source(tmp_path, missing):
    root = archived_inputs(tmp_path / "data")
    sources = root / SOURCES
    declaration = json.loads(sources.read_text(encoding="utf-8"))
    if missing == "manual/tour_graduates.csv":
        write_csv(
            root / missing,
            ["season", "known_on", "player_id", "name", "class_rank", "url"],
            [(2020, "2019-11-03T12:00:00Z", LATER, NAMES[LATER], 4, f"{URL}/graduates/2020")],
        )
        declaration["required"].append(missing)
        # The standalone list has no companion board to establish expected coverage.
        declaration["expected_sources"] = [missing]
        write_json(sources, declaration)

    spec = run_spec(root, "earnings-lag1", run_id="complete")
    assert missing in research_run(tmp_path, spec)["source_hashes"]
    # The calendars still have corresponding feeder finals or archived PGA payouts.
    (root / missing).unlink()
    declaration["required"].remove(missing)
    write_json(sources, declaration)

    with pytest.raises(ValueError):
        research_run(tmp_path, {**spec, "run_id": "missing"})
    assert not (tmp_path / "runs" / "missing" / "manifest.json").exists()


def test_archived_profile_accepts_unobserved_early_skill_and_payout_years(tmp_path):
    root = archived_inputs(tmp_path / "data")
    with duckdb.connect(str(root / DB)) as con:
        con.execute("DELETE FROM season_stats WHERE season_label < 2013")
        con.execute("DELETE FROM pga_archive.tournament_results WHERE season < 2012")
    unobserved = "raw/analytics-schedules/2011.json"
    (root / unobserved).unlink()
    declaration = json.loads((root / SOURCES).read_text(encoding="utf-8"))
    declaration["required"].remove(unobserved)
    write_json(root / SOURCES, declaration)

    _, features = panel(root)
    opening = at(features.features, 2014, ALDER)
    assert opening["ranked_seasons"] == 1  # only the 2013 skill season
    assert opening[["lag1_share_bps", "lag2_share_bps"]].tolist() == [5000, 5000]
    assert pd.isna(opening["rolling_share_bps"])
    assert not bool(at(features.evidence, 2014, ALDER)["rolling_share_bps"])


@pytest.mark.parametrize("late_conflict", [False, True], ids=["new-name", "namesake"])
def test_late_feeder_name_cannot_relink_an_earlier_raw_college_class(tmp_path, late_conflict):
    root = archived_inputs(tmp_path / "data", pathway=True)
    raw_classes = "manual/college_classes.csv"
    directory_name = "Frederick Frost"
    with duckdb.connect(str(root / DB)) as con:
        con.execute(
            "UPDATE players SET full_name = ? WHERE player_id = ?", [directory_name, FEEDER]
        )
    form = {n: [NAMES[player] for player in players] for n, players in GROUPS.items()}
    form[1].append(directory_name)
    write_workbook(root / FORM, form)
    class_name = NAMES[FEEDER] if late_conflict else "Fred Frost"
    write_csv(
        root / raw_classes,
        COLLEGE_HEADER[:-1],
        [
            (2018, "2018-12-10T12:00:00Z", 6, class_name, f"{URL}/college/2018"),
            (2018, "2018-12-10T12:00:00Z", 17, NAMES[FILLERS[-1]], f"{URL}/college/2018"),
        ],
    )
    (root / COLLEGE).unlink()
    declaration = json.loads((root / SOURCES).read_text(encoding="utf-8"))
    declaration["required"].remove(COLLEGE)
    declaration["required"].append(raw_classes)
    write_json(root / SOURCES, declaration)

    _, before = panel(root)
    assert at(before.features, 2019, FILLERS[-1])["college_strength"] == pytest.approx(9 / 25)
    if late_conflict:
        # The December 2018 feeder board is the only timely source of this name.
        assert at(before.features, 2019, FEEDER)["college_strength"] == pytest.approx(0.8)
    else:
        assert pd.isna(at(before.features, 2019, FEEDER)["college_strength"])
    spec = run_spec(root, "incumbent-v1", run_id="before", season_estimator="shared_pathways")
    first = research_run(tmp_path, spec)
    forecasts = pd.read_csv(tmp_path / "runs" / "before" / "forecasts.csv").set_index("player_id")
    assert pd.notna(forecasts.at[FEEDER, "expected_points"])

    # A name on the December 20, 2019 capture either introduces the alias or adds a namesake.
    late_board = root / "raw/developmental/R2019802.json"
    capture = json.loads(late_board.read_text(encoding="utf-8"))
    late_player = FILLERS[0] if late_conflict else FEEDER
    for row in capture["data"]["players"]:
        if row["id"] == late_player.split(":")[1]:
            row["name"] = class_name
    write_json(late_board, capture)

    _, after = panel(root)
    replay = research_run(tmp_path, {**spec, "run_id": "after"})
    pd.testing.assert_frame_equal(after.features, before.features)
    pd.testing.assert_frame_equal(after.evidence, before.evidence)
    assert replay["outputs"]["forecasts.csv"] == first["outputs"]["forecasts.csv"]


def test_january_qschool_capture_is_unavailable_at_december_cutoff(tmp_path):
    root = archived_inputs(tmp_path / "data")
    _, december = panel(root, LATE)
    assert at(december.features, TARGET, FEEDER)["q_card"] == 1

    final = root / "raw/developmental/R2019802.json"
    capture = json.loads(final.read_text(encoding="utf-8"))
    capture["downloaded"] = "2020-01-02T12:00:00Z"
    write_json(final, capture)

    _, january = panel(root, LATE)
    golfer = at(january.features, TARGET, FEEDER)
    assert golfer["kft_starts"] == 1
    assert golfer[["pga_qschool", "q_card", "q_finish"]].isna().all()


def test_registration_and_missing_source_do_not_mix_populations(tmp_path):
    root = archived_inputs(tmp_path / "data")
    required = json.loads((root / SOURCES).read_text(encoding="utf-8"))["required"]
    hashes = {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in [SOURCES, *required]
    }
    inputs, _ = panel(root)
    assert inputs.inventory.set_index("path")["sha256"].to_dict().items() >= hashes.items()
    file_coverage = inputs.coverage.loc[inputs.coverage["kind"].eq("file")].set_index("source")
    assert file_coverage.loc[list(hashes), "status"].eq("present").all()
    assert file_coverage.loc[CARDS, "rows"] == file_coverage.loc[COLLEGE, "rows"] == 1
    assert file_coverage.loc["raw/developmental/R2019802.json", "rows"] == 20

    lag = run_spec(root, "earnings-lag1")
    challenger = run_spec(root, "pooled-share-v1")
    archive = research_run(tmp_path, lag)
    assert archive["input_profile"] == PROFILE
    assert archive["timing"] == "diagnostic"  # historical files captured after the decision
    assert archive["source_hashes"].items() >= hashes.items()
    with pytest.raises(ValueError, match="diagnostic|preseason|provenance"):
        research_run(tmp_path, {**lag, "run_id": "claimed-preseason", "timing": "preseason"})
    assert archive["comparison_key"] == research_run(tmp_path, challenger)["comparison_key"]
    fit_file = tmp_path / "runs" / challenger["run_id"] / "pooled-evidence.json"
    fit = json.loads(fit_file.read_text(encoding="utf-8"))
    assert fit["training_seasons"] == list(range(2014, TARGET))
    assert fit["training_rows"] == 12  # two known rows in each of the six fit seasons

    portable = {**lag, "run_id": "portable", "timing": "diagnostic"}
    del portable["input_profile"]
    original = research_run(tmp_path, portable)
    old_key = {
        "season": TARGET,
        "events": SCOPE,
        "groups": sorted(
            (group, player) for group, players in GROUPS.items() for player in players
        ),
        "scoring": "KFGL points = money x scope weight at each scope event; a missed cut pays 0",
        "availability": "candidates: the entry-form names that resolve to a player_id",
        "cutoff": EARLY,
    }
    encoded = json.dumps(old_key, sort_keys=True, separators=(",", ":")).encode()
    assert original["comparison_key"] == hashlib.sha256(encoded).hexdigest()
    assert original["comparison_key"] != archive["comparison_key"]

    path = tmp_path / "comparison.json"
    write_json(path, [lag, challenger])
    report = research.evaluate_runs(path, tmp_path / "runs", tmp_path / "pairs", offline=True)
    assert [(run["method"], run["scored"]) for run in report["runs"]] == [
        ("earnings-lag1", True),
        ("pooled-share-v1", True),
    ]
    write_json(path, [portable, challenger])
    with pytest.raises(ValueError, match="comparison_key|population|profile"):
        research.evaluate_runs(path, tmp_path / "runs", tmp_path / "mixed", offline=True)

    # A fresh archived run must fail even though the same root can run the portable profile.
    probe = {**lag, "run_id": "missing-source"}
    for relative in hashes:
        source = root / relative
        backup = source.with_suffix(source.suffix + ".held")
        source.rename(backup)
        try:
            with pytest.raises(ValueError) as problem:
                research_run(tmp_path, probe)
            assert relative in str(problem.value)
            assert not (tmp_path / "runs" / probe["run_id"] / "manifest.json").exists()
        finally:
            backup.rename(source)

    # A required positive link points to an ID absent from DuckDB. The identical name is
    # still resolvable there, so a name fallback would incorrectly hide the broken link.
    award = card(2020, "2019-11-01T12:00:00Z", CARD)
    write_csv(root / CARDS, CARD_HEADER, [(*award[:-1], "pgatour:89999")])
    with pytest.raises(ValueError) as problem:
        research_run(tmp_path, probe)
    assert CARDS in str(problem.value) and "pgatour:89999" in str(problem.value)
    assert not (tmp_path / "runs" / probe["run_id"] / "manifest.json").exists()
    assert research_run(tmp_path, portable) == original

    write_csv(root / CARDS, CARD_HEADER, [award])
    with (root / CARDS).open("ab") as source:
        source.write(b"\n")  # the same parsed rows, different source bytes
    revised = research_run(tmp_path, {**lag, "run_id": "same-rows-new-bytes"})
    assert (
        revised["source_hashes"][CARDS] == hashlib.sha256((root / CARDS).read_bytes()).hexdigest()
    )
    assert revised["hashes"]["inputs"] != archive["hashes"]["inputs"]
    assert revised["comparison_key"] != archive["comparison_key"]
    for file in ("forecasts.csv", "picks.csv"):
        assert revised["outputs"][file] == archive["outputs"][file]


def test_registered_archived_incumbent_keeps_automatic_selection_for_replay(tmp_path):
    root = archived_inputs(tmp_path / "data")
    spec = run_spec(root, "incumbent-v1", input_root=str(root))
    path, registry = tmp_path / "run.json", tmp_path / "runs"
    write_json(path, spec)
    directory = research.register_run(spec, registry)
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["outputs"] == {}

    completed = research.run(path, registry, offline=True)
    # The symmetric reference fixture ties the season fits, selecting shared_core.
    assert completed.get("selected_estimator") == "shared_core"
    assert completed["outputs"].keys() == {"forecasts.csv", "picks.csv"}
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8")) == completed
    assert research.run(path, registry, offline=True) == completed

    ledger = tmp_path / "ledger"
    summary = research.reproduce(path, registry, REFERENCE, ledger, offline=True)
    assert summary["discrepancies"] == 0
    rows = pd.read_csv(ledger / "ledger.csv")
    selection = rows.loc[rows["kind"].eq("selection")]
    assert selection[["reference", "reproduced", "status"]].values.tolist() == [
        ["shared_core", "shared_core", "match"],
    ]


def test_matched_archived_forecast_and_pick_controls(tmp_path):
    root = archived_inputs(tmp_path / "data")
    fixed = [
        run_spec(root, "incumbent-v1", run_id=f"fixed-{fit}", season_estimator=fit)
        for fit in ESTIMATORS
    ]
    selected = run_spec(root, "incumbent-v1", run_id="selected")
    specs = (
        [
            run_spec(root, method)
            for method in ("earnings-lag1", "earnings-rolling", "event-base-v1")
        ]
        + fixed
        + [selected]
    )
    path = tmp_path / "reproduce.json"
    write_json(path, specs)
    registry, ledger = tmp_path / "runs", tmp_path / "ledger"
    summary = research.reproduce(path, registry, REFERENCE, ledger, offline=True)
    assert summary["discrepancies"] == 0
    assert summary["forecast_rows"] == 2 * len(specs)
    assert summary["pick_rows"] == len(specs)
    assert summary["uncompared_columns"] == []
    columns = {run["run_id"]: run["reference_column"] for run in summary["runs"]}
    assert columns == {
        "earnings-lag1": "lag1_share_bps_forecast_purse_bps",
        "earnings-rolling": "rolling_share_bps_forecast_purse_bps",
        "event-base-v1": "event_base_forecast_points",
        **{f"fixed-{fit}": f"{fit}_forecast_purse_bps" for fit in ESTIMATORS},
        "selected": "shared_core_forecast_purse_bps",
    }
    entries = pd.read_csv(ledger / "ledger.csv")
    selection = entries.loc[entries["kind"].eq("selection")]
    assert selection[["run_id", "reference", "reproduced", "status"]].values.tolist() == [
        ["selected", "shared_core", "shared_core", "match"],
    ]

    totals = {
        "earnings-lag1": (100, 300),
        "earnings-rolling": (1000 / 7, 1800 / 7),
        "event-base-v1": (200, 200),
        **{f"fixed-{fit}": (200, 200) for fit in ESTIMATORS},
        "selected": (200, 200),
    }
    for name, (alder_points, birch_points) in totals.items():
        forecasts = pd.read_csv(registry / name / "forecasts.csv").set_index("player_id")
        assert forecasts.loc[[ALDER, BIRCH], "expected_points"].tolist() == pytest.approx(
            [alder_points, birch_points],
            rel=1e-6,
        )
        picks = pd.read_csv(registry / name / "picks.csv").set_index("group")
        assert list(picks.index) == list(range(1, 21))
        assert picks.at[1, "player_id"] == (BIRCH if birch_points > alder_points else ALDER)

    # Each training player starts one of two indistinguishable regular editions per year and
    # receives the whole purse when entered. Both estimators therefore fit intercepts only.
    # The scope's prices are last year's 100 and 300, not the settled 2020 purses of 1000 and 2000.
    inputs, features = panel(root)
    events = forecast(
        features,
        method="event-base-v1",
        fit_before="2020-01-01",
        seed=11,
        inputs=inputs,
        scope=ForecastScope((ALDER, BIRCH), pd.DataFrame(SCOPE)),
    ).events
    assert len(events) == 4
    for row in events.itertuples():
        assert row.p_start == pytest.approx(0.5, rel=1e-6)
        assert row.conditional_share == pytest.approx(1.0, rel=1e-6)
        assert row.expected_points == pytest.approx(50 if row.event_id == edition(2020) else 150)

    # The fixed shared_pathways predictions and picks equal shared_core on this data. A wrong
    # frozen selection still fails its own check. The estimator must select without the reference.
    bad_reference = tmp_path / "changed-reference"
    bad_reference.mkdir()
    reference_name = "kfgl_form_player_forecasts.csv"
    picks_name = "kfgl_form_picks.csv"
    (bad_reference / reference_name).write_bytes((REFERENCE / reference_name).read_bytes())
    picks = pd.read_csv(REFERENCE / picks_name)
    picks["season_model_selected_before_draft"] = picks["method"].eq("shared_pathways")
    picks.to_csv(bad_reference / picks_name, index=False)
    changed = research.reproduce(
        path, registry, bad_reference, tmp_path / "bad-ledger", offline=True
    )
    assert changed["discrepancies"] == 1
    ledger_rows = pd.read_csv(tmp_path / "bad-ledger" / "ledger.csv")
    bad_rows = ledger_rows.loc[ledger_rows["status"].ne("match")]
    assert bad_rows[["run_id", "kind", "reference", "reproduced", "status"]].values.tolist() == [
        ["selected", "selection", "shared_pathways", "shared_core", "discrepancy"],
    ]
