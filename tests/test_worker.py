"""Tests for the curation worker.  Everything runs against copies.

The three fixtures are byte-for-byte copies of live files (``tests/fixtures``),
turned into marked files by :func:`make_pending` and, where the test needs them,
appended with synthetic articles that exercise one trim rule each.  Nothing here
reads or writes ``D:\\temp\\McTrader\\Sentiment`` except one read-only test that
checks the schema against the whole live corpus.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import config
import curation
import deepseek_client
import relevance
import service
import sentiment_worker
import store
import llama_client
import validate

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
FIXTURES = TESTS / "fixtures"
LIVE = Path(r"D:\temp\McTrader\Sentiment")
NOW = datetime(2026, 10, 19, 2, 0, tzinfo=timezone.utc)
TODAY = NOW.date()


# ── helpers ──────────────────────────────────────────────────────────────────


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8-sig"))


def article(index: int, published: str, title: str, summary: str, *, site: str = "Test Wire") -> dict:
    """A schema-shaped article, for the appends that exercise the trimmer."""
    return {
        "index": index,
        "status": "KEPT",
        "published": published,
        "site": site,
        "url": f"https://example.test/{index}/{abs(hash(title)) % 10000}",
        "title": title,
        "authority": 3,
        "rerank_score": 2.0,
        "vendor_summary": summary,
        "local_summary": "",
    }


def make_pending(
    fixture_name: str,
    directory: Path,
    *,
    appends: tuple[dict, ...] = (),
) -> Path:
    """A marked file built from a real one: local fields pending, articles appended."""
    payload = fixture(fixture_name)
    payload["local_sentiment_score"] = None
    payload["local_sentiment_status"] = "pending"
    for entry in payload["scores"]:
        if entry.get("role") == "local":
            entry.update(score=None, status="pending", reason="", evidence=[], as_of="", basis="")
    payload["comparison"] = "vs production: not comparable"
    payload["articles"].extend(appends)
    target = directory / f"{payload['symbol']}.us.new.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_lines(sandbox) -> list[str]:
    lines: list[str] = []
    for path in sorted(sandbox.logs.glob("*.log")):
        lines.extend(path.read_text(encoding="utf-8").splitlines())
    return lines


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A worker whose state, logs and data directory are all inside tmp_path."""
    data = tmp_path / "sentiment"
    state = tmp_path / "state"
    logs = tmp_path / "logs"
    for directory in (data, state, logs):
        directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "SENTIMENT_DIR", data)
    monkeypatch.setattr(config, "STATE_DIR", state)
    monkeypatch.setattr(config, "LOG_DIR", logs)
    monkeypatch.setattr(config, "LOCK_PATH", state / "worker.lock")
    monkeypatch.setattr(config, "FAILURES_PATH", state / "failures.json")
    # The cloud fallback is off unless a test turns it on: the sandbox key file
    # does not exist, and an operator's machine-wide key must not leak in.
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(config, "DEEPSEEK_KEY_FILE", state / "deepseek.key")
    monkeypatch.setattr(store, "now_utc", lambda: NOW)
    monkeypatch.setattr(sentiment_worker, "mctrader_is_up", lambda timeout=None: True)
    return SimpleNamespace(data=data, state=state, logs=logs)


def fake_model(score_for=lambda title: 5.0, model: str = "test-model"):
    """A deterministic stand-in for llama-server: no HTTP, same contract."""

    def score_article(article, *, model=model, timeout=None):
        return {
            "score": score_for(str(article.get("title") or "")),
            "raw": 0.0,
            "label": "neutral",
            "confidence": "high",
            "elapsed_ms": 1.0,
            "cached_tokens": 0,
        }

    return score_article


def configure_cloud(sandbox, key: str = "sk-test") -> None:
    """Give the sandbox a key file, which is what turns the fallback on."""
    (sandbox.state / "deepseek.key").write_text(key + "\n", encoding="utf-8")


def fake_cloud(score_for=lambda title: 7.0, calls=None):
    """A deterministic stand-in for DeepSeek, with the real client's contract."""

    def score_article(article, *, model, timeout=None, api_key=None):
        assert api_key == "sk-test", "the worker passed no key to the fallback"
        if calls is not None:
            calls.append(str(article.get("title") or ""))
        return {
            "score": score_for(str(article.get("title") or "")),
            "raw": 0.33,
            "label": "positive",
            "confidence": "high",
            "elapsed_ms": 12.0,
            "cached_tokens": 0,
            "reply": "positive|0.33|high",
            "model": model,
        }

    return score_article


def finished_payload(sandbox, name: str = "BAC.us.json") -> dict:
    return json.loads((sandbox.data / name).read_text(encoding="utf-8"))


def local_score(payload: dict) -> dict:
    return next(entry for entry in payload["scores"] if entry.get("role") == "local")


# ── the marker convention ────────────────────────────────────────────────────


def test_marker_convention():
    assert config.PENDING_SUFFIX == ".new.json"
    assert config.finished_name("BAC.us.new.json") == "BAC.us.json"
    assert config.finished_name("BRK_B.us.new.json") == "BRK_B.us.json"
    assert config.finished_name("unrelated.json") == "unrelated.json"
    assert config.is_pending("BAC.US.NEW.JSON")
    assert not config.is_pending("BAC.json")


def test_a_sanitised_symbol_still_matches_its_filename():
    assert sentiment_worker._symbol_matches_file("BAC", "BAC")
    assert sentiment_worker._symbol_matches_file("BRK/B", "BRK_B")
    assert sentiment_worker._symbol_matches_file("PBR-A", "PBR-A")
    assert not sentiment_worker._symbol_matches_file("BAC", "ABBV")
    assert not sentiment_worker._symbol_matches_file("", "BAC")


# ── the schema ───────────────────────────────────────────────────────────────


def test_every_live_file_matches_the_schema():
    """The schema has to describe the files the pipeline has finished, not an idea.

    Pending files are excluded because they have not been scored yet - the producer writes a
    placeholder score - and Failed files are excluded because they are the recorded evidence
    that a file did NOT validate. Judging either would make this test a report on whatever
    landed in the folder most recently rather than on the schema the pipeline promises.
    """
    if not LIVE.is_dir():
        pytest.skip("the live sentiment directory is not present")
    files = sorted(
        path
        for path in LIVE.glob("*.json")
        if not config.is_pending(path.name) and not config.is_failed(path.name)
    )
    assert files, "no live files to check"
    problems = []
    for path in files:
        try:
            validate.validate_file(path)
        except validate.SchemaError as exc:
            problems.append(f"{path.name}: {exc}")
    assert not problems, "\n".join(problems[:5])


def test_schema_refuses_an_extra_field_at_every_level():
    payload = fixture("BAC.json")
    validate.validate(payload)

    extra_root = json.loads(json.dumps(payload))
    extra_root["surprise"] = 1
    with pytest.raises(validate.SchemaError, match="surprise"):
        validate.validate(extra_root)

    extra_score = json.loads(json.dumps(payload))
    extra_score["scores"][1]["surprise"] = 1
    with pytest.raises(validate.SchemaError, match="surprise"):
        validate.validate(extra_score)

    extra_article = json.loads(json.dumps(payload))
    extra_article["articles"][0]["surprise"] = 1
    with pytest.raises(validate.SchemaError, match="surprise"):
        validate.validate(extra_article)


def test_schema_refuses_a_score_off_the_scale():
    payload = fixture("BAC.json")
    payload["local_sentiment_score"] = 11.5
    with pytest.raises(validate.SchemaError):
        validate.validate(payload)


# ── the trim ─────────────────────────────────────────────────────────────────


def test_trim_drops_old_undated_and_off_topic():
    payload = fixture("BAC.json")
    payload["articles"].extend(
        [
            article(901, "2026-05-01", "Bank of America names a new treasurer",
                    "Bank of America Corporation named a new treasurer."),
            article(902, "undated", "Bank of America branch opening",
                    "Bank of America opened a branch."),
            article(903, "2026-10-10", "Citigroup beats third-quarter estimates",
                    "Citigroup reported trading revenue above expectations."),
        ]
    )
    trimmed = curation.trim(payload, today=TODAY)

    assert trimmed.cutoff.isoformat() == "2026-07-19"
    kept_urls = {item["url"] for item in trimmed.kept}
    old_urls = {item["url"] for item in trimmed.old}
    undated_urls = {item["url"] for item in trimmed.undated}
    dropped = {item["url"] for item, _why in trimmed.irrelevant}

    assert payload["articles"][-3]["url"] in old_urls, "a five-month-old story survives"
    assert payload["articles"][-2]["url"] in undated_urls, "an undated story survives"
    assert payload["articles"][-1]["url"] in dropped, "a competitor story survives"
    assert not (kept_urls & (old_urls | undated_urls | dropped))
    assert trimmed.total == len(payload["articles"])
    assert "not about the company" in trimmed.summary()


def test_trim_keeps_an_in_window_company_story():
    payload = fixture("BAC.json")
    payload["articles"].append(
        article(904, "2026-09-30", "Bank of America raises its dividend",
                "Bank of America Corporation raised its quarterly dividend.")
    )
    trimmed = curation.trim(payload, today=TODAY)
    assert payload["articles"][-1]["url"] in {item["url"] for item in trimmed.kept}


@pytest.mark.parametrize(
    "symbol, company, title, summary, expected",
    [
        ("BAC", "Bank of America Corporation",
         "BofA sees net interest income growing", "The bank said NII would grow.", False),
        ("BAC", "Bank of America Corporation",
         "Bank of America wins a ruling", "Bank of America Corporation won.", True),
        ("TGT", "Target Corporation",
         "Analysts cut their price target on the retailer", "The price target fell.", False),
        ("TGT", "Target Corporation",
         "Target raises its full-year outlook", "Target Corporation raised guidance.", True),
        ("XOM", "Exxon Mobil Corp",
         "Oil majors rally as crude climbs", "The sector gained on crude prices.", False),
        ("XOM", "Exxon Mobil Corp",
         "Exxon Mobil lifts refining margins", "Exxon Mobil Corp said margins rose.", True),
        ("MO", "Altria Group",
         "Altria's growth engine is losing ground", "Altria reported slower growth.", True),
        ("COST", "Costco Wholesale Corp",
         "Costco beats on membership income", "Costco Wholesale Corp beat estimates.", True),
        ("CRL", "Charles River Laboratories International, Inc.",
         "Charles River Laboratories cuts guidance", "Charles River Laboratories cut its outlook.", True),
        ("PBR-A", "Petroleo Brasileiro S.A. - Petrobras",
         "Petrobras lifts production", "Petrobras reported higher output.", False),
        ("PBR-A", "Petroleo Brasileiro S.A. - Petrobras",
         "PBR.A holders approve payout", "Holders of PBR.A approved the payout.", True),
    ],
)
def test_relevance_is_strict_but_not_blind(symbol, company, title, summary, expected):
    is_about, why = relevance.assess(
        {"title": title, "vendor_summary": summary}, symbol=symbol, company=company
    )
    assert is_about is expected, why


def test_score_targets_is_the_newest_fifteen():
    payload = fixture("ABBV.json")
    trimmed = curation.trim(payload, today=TODAY)
    targets = curation.score_targets(trimmed)
    assert len(targets) <= config.MAX_ARTICLES_SCORED
    dates = [curation.parse_published(item["published"]) for item in targets]
    assert dates == sorted(dates, reverse=True)
    assert all(item["url"] for item in targets)


# ── the reading ──────────────────────────────────────────────────────────────


def build_reading_payload(score: float = 4.5):
    payload = fixture("BAC.json")
    trimmed = curation.trim(payload, today=TODAY)
    targets = curation.score_targets(trimmed)
    verdicts = {
        int(item["index"]): {"score": score, "label": "neutral", "confidence": "high"}
        for item in targets
    }
    pairs = [(item, verdicts[int(item["index"])]) for item in targets]
    local_now, utc_now = curation.now_strings(NOW)
    reading = curation.Reading(
        score=score,
        status="ok",
        model="test-model",
        reason=curation.reason_text(
            symbol="BAC", company="Bank of America Corporation", model="test-model",
            scored=pairs, kept=len(trimmed.kept),
        ),
        evidence=curation.evidence_lines(
            pairs, symbol="BAC", company="Bank of America Corporation"
        ),
        as_of=TODAY.isoformat(),
        attempts=len(targets),
    )
    updated = curation.apply_reading(
        payload, reading=reading, trim=trimmed, verdicts=verdicts,
        now_local=local_now, now_utc=utc_now, stamp="2026-10-19T02:00:00Z",
        targets=len(targets),
    )
    return payload, updated, trimmed, targets


def test_reading_updates_only_the_local_fields():
    before, after, trimmed, targets = build_reading_payload(4.5)
    production_before = next(e for e in before["scores"] if e["role"] == "production")
    production_after = next(e for e in after["scores"] if e["role"] == "production")
    local = next(e for e in after["scores"] if e["role"] == "local")

    # untouched
    assert production_after == production_before
    assert after["sentiment_score"] == before["sentiment_score"] == 3.0
    assert after["sentiment_status"] == before["sentiment_status"]
    assert after["search"] == before["search"]
    assert after["query"] == before["query"]
    assert after["qualification"] == before["qualification"]

    # updated
    assert local["label"] == "Local — test-model"
    assert local["score"] == 4.5
    assert local["status"] == "ok"
    assert local["basis"] == "llama_local"
    assert local["as_of"] == "2026-10-19"
    assert len(local["reason"].split()) > 20, "the reason should be a paragraph"
    assert len(local["evidence"]) <= config.MAX_EVIDENCE_LINES
    for line in local["evidence"]:
        fields = line.split(" | ")
        assert len(fields) == 4, line
        assert fields[0][:4].isdigit() or fields[0] == "undated"
        assert fields[3].startswith("http")
    assert after["local_sentiment_score"] == 4.5
    assert after["local_sentiment_status"] == "ok"
    assert after["comparison"] == "vs production: +1.5"

    # articles: only the survivors, original fields intact, in their order
    assert [item["index"] for item in after["articles"]] == [item["index"] for item in trimmed.kept]
    assert len(after["articles"]) < len(before["articles"])
    original = {item["index"]: item for item in before["articles"]}
    scored_indices = {int(item["index"]) for item in targets}
    for item in after["articles"]:
        for key in ("index", "status", "published", "site", "url", "title", "authority",
                    "rerank_score", "vendor_summary"):
            assert item[key] == original[item["index"]][key], key
        if item["index"] in scored_indices:
            assert item["local_summary"].startswith("4.5/10 — "), item["index"]
        else:
            # kept, but outside the newest fifteen: no score is invented for it
            assert item["local_summary"] == original[item["index"]]["local_summary"]

    # notes are appended, never replaced
    assert after["notes"][: len(before["notes"])] == before["notes"]
    assert len(after["notes"]) > len(before["notes"])
    assert any("older than 3 months" in line for line in after["notes"])
    assert any("not touched" in line for line in after["notes"])

    # stamps
    assert after["generated_utc"].endswith("Z")
    assert after["generated_local"].endswith("+1100")

    validate.validate(after)


def test_production_guard_catches_a_moved_headline():
    before, after, _trimmed, _targets = build_reading_payload()
    assert curation.production_is_untouched(before, after) is None
    after["sentiment_score"] = 9.0
    assert "sentiment_score changed" in curation.production_is_untouched(before, after)


@pytest.mark.parametrize(
    "production, local, expected",
    [
        (3.0, 3.0, "vs production: equal"),
        (3.0, 4.5, "vs production: +1.5"),
        (7.0, 6.0, "vs production: -1"),
        (7, 9, "vs production: +2"),
        (None, 4.0, "vs production: not comparable"),
        (4.0, None, "vs production: not comparable"),
    ],
)
def test_comparison_matches_the_existing_format(production, local, expected):
    assert curation.comparison_line(production, local) == expected


def test_no_view_when_nothing_survives():
    payload = fixture("ADBE.json")
    trimmed = curation.trim(payload, today=TODAY)
    assert trimmed.kept == []
    reason = curation.no_view_reason(symbol="ADBE", company="Adobe Inc", trim=trimmed)
    assert "no articles" in reason.lower()


# ── the commit ───────────────────────────────────────────────────────────────


def test_commit_replaces_the_file_and_clears_the_marker(sandbox):
    pending = make_pending("BAC.json", sandbox.data)
    finished = pending.with_name(config.finished_name(pending.name))
    text = json.dumps(fixture("BAC.json"), ensure_ascii=False, indent=2) + "\n"

    store.commit(
        pending, finished, text,
        expected=store.fingerprint(pending),
        validate_text=lambda path: validate.validate_file(path),
    )
    assert finished.is_file()
    assert not pending.exists()
    assert json.loads(finished.read_text(encoding="utf-8"))["symbol"] == "BAC"


def test_commit_validates_the_bytes_before_replacing(sandbox):
    pending = make_pending("BAC.json", sandbox.data)
    finished = pending.with_name(config.finished_name(pending.name))
    before = digest(pending)

    def refuses(_path):
        raise validate.SchemaError("pretend the payload is wrong")

    with pytest.raises(validate.SchemaError):
        store.commit(pending, finished, "{}\n", expected=store.fingerprint(pending),
                     validate_text=refuses)
    assert digest(pending) == before, "the marked file changed despite a failed validation"
    assert not finished.exists()


def test_commit_refuses_a_file_that_changed_underneath(sandbox):
    pending = make_pending("BAC.json", sandbox.data)
    finished = pending.with_name(config.finished_name(pending.name))
    expected = store.fingerprint(pending)
    pending.write_text(pending.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(store.ChangedUnderneath):
        store.commit(pending, finished, "{}\n", expected=expected,
                     validate_text=lambda _path: None)
    assert pending.exists()
    assert not finished.exists()


# ── the lock ─────────────────────────────────────────────────────────────────


def test_lock_is_single_instance(tmp_path):
    path = tmp_path / "worker.lock"
    with store.instance_lock(path):
        with pytest.raises(store.LockBusy):
            with store.instance_lock(path):
                pass
    assert not path.exists(), "a clean exit must not leave the lock behind"


def test_lock_does_not_survive_a_crash(tmp_path):
    """A process killed while holding the lock must not block the next tick."""
    path = tmp_path / "worker-crash.lock"
    script = (
        "import sys, os\n"
        f"sys.path.insert(0, r'{ROOT}')\n"
        "import config, store\n"
        "from pathlib import Path\n"
        "config.LOCK_PATH = Path(sys.argv[1])\n"
        "with store.instance_lock():\n"
        "    os._exit(0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert path.exists(), "the crash should have left the file behind"

    with store.instance_lock(path):
        pass  # the OS dropped the byte lock when the process died
    assert not path.exists()


# ── end to end ───────────────────────────────────────────────────────────────


def test_a_failing_file_is_left_as_failed_unchanged(sandbox, monkeypatch):
    pending = make_pending("BAC.json", sandbox.data)
    before = digest(pending)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")

    def broken(article, *, model, timeout=None):
        raise llama_client.LlamaError("no content in the reply; the model reasoned instead")

    monkeypatch.setattr(llama_client, "score_article", broken)

    code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_FAILED
    # Out of the pending set, still in the folder, and byte-identical to what arrived.
    renamed = sandbox.data / "BAC.us.Failed.json"
    assert renamed.is_file(), "a file that cannot be scored is left under the Failed state"
    assert not pending.exists()
    assert digest(renamed) == before, "the Failed file keeps the bytes it had"
    assert not (sandbox.data / "BAC.json").exists()
    assert any("FAILED" in line for line in log_lines(sandbox))
    journal = store.load_failures(sandbox.state / "failures.json")
    assert journal["BAC"]["attempts"] == 1
    assert "no content" in journal["BAC"]["last_error"]


def test_a_corrupt_marked_file_is_left_as_failed(sandbox, monkeypatch):
    payload = fixture("BAC.json")
    payload["surprise"] = "not in the schema"
    pending = sandbox.data / "BAC.us.new.json"
    pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    before = digest(pending)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", fake_model())

    code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_FAILED
    renamed = sandbox.data / "BAC.us.Failed.json"
    assert renamed.is_file()
    assert not pending.exists()
    assert digest(renamed) == before
    assert any("surprise" in line and "FAILED" in line for line in log_lines(sandbox))


def test_full_pass_finishes_every_marked_file(sandbox, monkeypatch):
    make_pending("BAC.json", sandbox.data, appends=(
        article(901, "2026-05-01", "Bank of America names a new treasurer",
                "Bank of America Corporation named a new treasurer."),
    ))
    make_pending("ABBV.json", sandbox.data)
    make_pending("ADBE.json", sandbox.data)  # no articles at all
    pending = sorted(sandbox.data.glob("*.us.new.json"))

    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", fake_model(lambda title: 4.0))

    code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_OK
    assert not list(sandbox.data.glob("*.us.new.json")), "a marker survived"
    assert len(list(sandbox.data.glob("*.json"))) == 3
    for path in pending:
        finished = path.with_name(config.finished_name(path.name))
        payload = json.loads(finished.read_text(encoding="utf-8"))
        validate.validate(payload)
        assert payload["local_sentiment_status"] in {"ok", "no view"}
        if payload["symbol"] == "ADBE":
            assert payload["local_sentiment_score"] is None
            assert payload["local_sentiment_status"] == "no view"
            notes = " ".join(payload["notes"])
            assert "No mean is recorded" in notes
            assert "is the mean" not in notes
            assert "read the whole file" not in notes
        else:
            assert payload["local_sentiment_score"] == 4.0
            assert payload["local_sentiment_status"] == "ok"
            assert payload["scores"][0]["role"] == "production"
            assert payload["scores"][0]["score"] == fixture(config.symbol_of(path.name) + ".json")["scores"][0]["score"]

    lines = log_lines(sandbox)
    # A poll line per pass and a "processing" line per file are new; the outcome
    # lines are what this test is about.
    assert any(" poll files=3" in line for line in lines), lines
    assert sum(" processing " in line for line in lines) == 3, lines
    outcomes = [line for line in lines if " kept=" in line]
    assert len(outcomes) == 3, lines
    for line in outcomes:
        assert " kept=" in line and " dropped=" in line and "score=" in line


def test_dry_run_writes_nothing(sandbox, monkeypatch):
    pending = make_pending("BAC.json", sandbox.data)
    before = digest(pending)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", fake_model())

    code = sentiment_worker.run(directory=sandbox.data, force=True, dry_run=True)

    assert code == sentiment_worker.EXIT_OK
    assert digest(pending) == before
    assert not (sandbox.data / "BAC.json").exists()
    assert any("dry_run=true" in line for line in log_lines(sandbox))


def test_a_pass_with_no_files_still_says_it_polled(sandbox):
    """The scheduled task's window is hidden, so silence was indistinguishable
    from a dead worker. One "poll files=0" line per pass is the heartbeat."""
    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    lines = log_lines(sandbox)
    assert len(lines) == 1 and "poll files=0" in lines[0], lines


def test_mctrader_down_does_nothing_at_all(sandbox, monkeypatch):
    make_pending("BAC.json", sandbox.data)
    monkeypatch.setattr(sentiment_worker, "mctrader_is_up", lambda timeout=None: False)
    monkeypatch.setattr(llama_client, "score_article", fake_model())

    assert sentiment_worker.run(directory=sandbox.data) == sentiment_worker.EXIT_OK
    assert not list(sandbox.logs.glob("*.log")), "a down API must not write a log line"
    assert (sandbox.data / "BAC.us.new.json").exists()


def test_llama_down_queues_the_files_and_says_so_once(sandbox, monkeypatch):
    pending = make_pending("BAC.json", sandbox.data)
    before = digest(pending)

    def down(timeout=None):
        raise llama_client.LlamaDown("connection refused")

    monkeypatch.setattr(llama_client, "model_name", down)

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert digest(pending) == before, "a down llama-server must not touch a marked file"
    notices = [line for line in log_lines(sandbox) if "llama_unavailable" in line]
    assert len(notices) == 1
    assert "pending=1" in notices[0]

    # The notice is throttled: a second tick within the hour adds no second one.
    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert len([l for l in log_lines(sandbox) if "llama_unavailable" in l]) == 1


def test_a_llama_that_dies_mid_file_aborts_the_whole_pass(sandbox, monkeypatch):
    """A server that stopped answering will fail every remaining article too.

    The file in flight keeps its bytes, the files behind it are never started,
    and the failure is not recorded as a bad file: it is a pass-level abort.
    """
    first = make_pending("BAC.json", sandbox.data)
    second = make_pending("ABBV.json", sandbox.data)
    before_first = digest(first)
    before_second = digest(second)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")

    def dies(article, *, model, timeout=None):
        raise llama_client.LlamaDown("connection reset")

    monkeypatch.setattr(llama_client, "score_article", dies)

    code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_OK, "a down server is not a failed file"
    assert digest(first) == before_first, "the file in flight must keep its bytes"
    assert digest(second) == before_second, "a file behind it must not be started"
    assert not list(sandbox.data.glob("*.Failed.json"))
    lines = log_lines(sandbox)
    assert any("aborted" in line and "llama-server stopped answering" in line for line in lines), lines
    assert any("llama_unavailable" in line for line in lines), lines
    assert not any(" FAILED " in line for line in lines), lines


def test_a_local_reading_never_calls_the_fallback(sandbox, monkeypatch):
    """A working local server is always preferred, key or no key."""
    configure_cloud(sandbox)
    make_pending("BAC.json", sandbox.data)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", fake_model(score_for=lambda title: 6.0))

    def refuse(*args, **kwargs):
        raise AssertionError("the cloud was called while the local model was up")

    monkeypatch.setattr(deepseek_client, "score_article", refuse)

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    payload = finished_payload(sandbox)
    entry = local_score(payload)
    assert entry["basis"] == "llama_local"
    assert entry["label"] == "Local — test-model"
    assert entry["score"] == 6.0
    assert "Cloud fallback" not in entry["reason"]
    assert not any("fallback local down" in line for line in log_lines(sandbox))


def test_a_down_local_server_hands_the_whole_file_to_the_cloud(sandbox, monkeypatch):
    """No local model: the fallback reads the file and says so everywhere."""
    configure_cloud(sandbox)
    make_pending("BAC.json", sandbox.data)

    def down(timeout=None):
        raise llama_client.LlamaDown("connection refused")

    monkeypatch.setattr(llama_client, "model_name", down)
    monkeypatch.setattr(deepseek_client, "score_article", fake_cloud())

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK

    payload = finished_payload(sandbox)
    entry = local_score(payload)
    assert entry["basis"] == "deepseek_cloud"
    assert entry["label"] == "Local (cloud fallback) — deepseek-flash"
    assert entry["score"] == 7.0
    assert entry["reason"].startswith("Cloud fallback:")
    assert "handed whole to deepseek-flash" in entry["reason"]
    assert any("fallback reading" in note for note in payload["notes"])
    assert any("was given the whole file" in note for note in payload["notes"])
    assert payload["local_sentiment_score"] == 7.0

    lines = log_lines(sandbox)
    assert any("fallback local down" in line and "deepseek-flash" in line for line in lines), lines
    assert any("engine=deepseek" in line for line in lines), lines
    assert not any("llama_unavailable" in line for line in lines), lines


def test_a_cloud_pass_with_no_articles_does_not_claim_a_reading(sandbox, monkeypatch):
    """An empty file finished by the fallback has no reading to describe."""
    configure_cloud(sandbox)
    pending = make_pending("ADBE.json", sandbox.data)          # no articles at all

    def down(timeout=None):
        raise llama_client.LlamaDown("connection refused")

    monkeypatch.setattr(llama_client, "model_name", down)

    def refuse(*args, **kwargs):
        raise AssertionError("the cloud was called for a file with nothing to read")

    monkeypatch.setattr(deepseek_client, "score_article", refuse)

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert not pending.exists()

    payload = finished_payload(sandbox, "ADBE.us.json")
    entry = local_score(payload)
    assert entry["score"] is None
    assert entry["status"] == "no view"
    assert entry["label"] == "Local (cloud fallback) — deepseek-flash"
    assert entry["basis"] == "deepseek_cloud"
    assert entry["reason"].startswith("Cloud fallback:")
    assert "nothing to read" in entry["reason"]
    assert "handed whole to" not in entry["reason"]
    assert "read whole by" not in entry["reason"]

    notes = " ".join(payload["notes"])
    assert "no reading was formed" in notes
    assert "is the mean" not in notes
    assert "read the whole file" not in notes
    assert any(
        "engine=deepseek" in line and "model=\"deepseek-flash\"" in line
        for line in log_lines(sandbox)
    )


def test_a_cloud_pass_with_everything_trimmed_does_not_claim_a_reading(sandbox, monkeypatch):
    """The other no-view path: articles exist, but none survives the trim."""
    configure_cloud(sandbox)
    pending = make_pending("BAC.json", sandbox.data)
    payload = json.loads(pending.read_text(encoding="utf-8"))
    payload["articles"] = [
        article(
            1,
            "2020-01-01",
            "Bank of America old news",
            "Bank of America Corporation news from too long ago to score.",
        )
    ]
    pending.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def down(timeout=None):
        raise llama_client.LlamaDown("connection refused")

    monkeypatch.setattr(llama_client, "model_name", down)

    def refuse(*args, **kwargs):
        raise AssertionError("the cloud was called after every article was trimmed")

    monkeypatch.setattr(deepseek_client, "score_article", refuse)

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert not pending.exists()

    finished = finished_payload(sandbox)
    entry = local_score(finished)
    assert entry["score"] is None
    assert entry["status"] == "no view"
    assert entry["label"] == "Local (cloud fallback) — deepseek-flash"
    assert entry["basis"] == "deepseek_cloud"
    assert entry["reason"].startswith("Cloud fallback:")
    assert "Nothing survived the trim" in entry["reason"]
    assert "handed whole to" not in entry["reason"]
    assert "read whole by" not in entry["reason"]

    notes = " ".join(finished["notes"])
    assert "no reading was formed" in notes
    assert "No mean is recorded" in notes
    assert "is the mean" not in notes
    assert "read the whole file" not in notes
    assert any(
        "engine=deepseek" in line and "model=\"deepseek-flash\"" in line
        for line in log_lines(sandbox)
    )


def test_a_local_death_mid_file_rescores_every_article_in_the_cloud(sandbox, monkeypatch):
    """A partial local file is discarded, not completed by another model."""
    configure_cloud(sandbox)
    pending = make_pending("BAC.json", sandbox.data)
    expected = curation.score_targets(curation.trim(fixture("BAC.json"), today=TODAY))
    assert len(expected) > 1, "the fixture must have more than one target"
    answered = {"n": 0}

    def dies_after_one(article, *, model, timeout=None):
        answered["n"] += 1
        if answered["n"] > 1:
            raise llama_client.LlamaDown("connection reset")
        return fake_model()(article, model=model)

    cloud_calls: list[str] = []
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", dies_after_one)
    monkeypatch.setattr(deepseek_client, "score_article", fake_cloud(calls=cloud_calls))

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert not pending.exists()
    assert len(cloud_calls) == len(expected), "the cloud must read the whole file, not the remainder"
    entry = local_score(finished_payload(sandbox))
    assert entry["basis"] == "deepseek_cloud"
    assert entry["score"] == 7.0
    assert any(
        "fallback" in line and "stopped answering" in line for line in log_lines(sandbox)
    )


def test_both_engines_down_keeps_the_files_queued(sandbox, monkeypatch):
    """A cloud failure is a pass abort, not fifteen bad articles."""
    configure_cloud(sandbox)
    pending = make_pending("BAC.json", sandbox.data)
    before = digest(pending)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")

    def local_dies(article, *, model, timeout=None):
        raise llama_client.LlamaDown("connection reset")

    def cloud_dies(article, *, model, timeout=None, api_key=None):
        raise deepseek_client.DeepSeekDown("HTTP 402: insufficient balance")

    monkeypatch.setattr(llama_client, "score_article", local_dies)
    monkeypatch.setattr(deepseek_client, "score_article", cloud_dies)

    code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_OK
    assert digest(pending) == before
    assert not list(sandbox.data.glob("*.Failed.json"))
    lines = log_lines(sandbox)
    assert any(
        "BAC.us.new.json fallback" in line and "engine=deepseek-flash" in line
        for line in lines
    ), lines
    assert any(
        "aborted" in line and "DeepSeek stopped answering" in line for line in lines
    ), lines
    assert any("llama_unavailable" in line for line in lines), lines


def test_the_fallback_switch_restores_local_only_behaviour(sandbox, monkeypatch):
    configure_cloud(sandbox)
    monkeypatch.setattr(config, "DEEPSEEK_FALLBACK_ENABLED", False)
    pending = make_pending("BAC.json", sandbox.data)

    def down(timeout=None):
        raise llama_client.LlamaDown("connection refused")

    monkeypatch.setattr(llama_client, "model_name", down)

    def refuse(*args, **kwargs):
        raise AssertionError("a disabled fallback was called")

    monkeypatch.setattr(deepseek_client, "score_article", refuse)

    assert sentiment_worker.run(directory=sandbox.data, force=True) == sentiment_worker.EXIT_OK
    assert pending.exists()
    lines = log_lines(sandbox)
    assert any("llama_unavailable" in line for line in lines), lines
    assert not any("fallback" in line for line in lines if "FAILED" not in line), lines


def test_check_reports_the_fallback_without_calling_it(sandbox, monkeypatch, capsys):
    configure_cloud(sandbox)
    monkeypatch.setattr(sentiment_worker, "llama_is_up", lambda: (False, "connection refused"))

    assert sentiment_worker.check(sandbox.data) == sentiment_worker.EXIT_OK
    printed = capsys.readouterr().out
    assert "deepseek  : ready, deepseek-flash at https://api.deepseek.com/chat/completions" in printed
    assert "llama.cpp : DOWN" in printed


class TestServiceFallbackGate:
    """The service must keep making passes when only the fallback is available.

    The worker itself prefers local and falls back correctly, but the service
    used to refuse to call ``run()`` at all while llama-server was down - which
    would have made the whole fallback unreachable in the installed service.
    """

    def supervisor(self, monkeypatch, *, local_up: bool, cloud_up: bool, cloud_detail="deepseek-flash at x"):
        supervisor = service.Supervisor("test", 300)

        def llama_up(worker):
            return (True, "test-model") if local_up else (False, "connection refused")

        def cloud(worker=None):
            return (cloud_up, cloud_detail)

        monkeypatch.setattr(supervisor, "_llama_up", llama_up)
        monkeypatch.setattr(supervisor, "_cloud_up", lambda: cloud())
        return supervisor

    def test_local_is_the_first_choice_even_when_the_fallback_is_ready(self, monkeypatch):
        supervisor = self.supervisor(monkeypatch, local_up=True, cloud_up=True)

        assert supervisor._mode(object()) == ("local", "test-model", "")

    def test_a_down_local_server_selects_the_configured_fallback(self, monkeypatch):
        supervisor = self.supervisor(monkeypatch, local_up=False, cloud_up=True)

        assert supervisor._mode(object()) == ("cloud", "connection refused", "deepseek-flash at x")

    def test_both_down_selects_the_waiting_mode(self, monkeypatch):
        supervisor = self.supervisor(
            monkeypatch, local_up=False, cloud_up=False, cloud_detail="no key"
        )

        assert supervisor._mode(object()) == ("none", "connection refused", "no key")

    def test_an_unreadable_fallback_config_is_not_a_crash(self, monkeypatch):
        supervisor = service.Supervisor("test", 300)

        def broken():
            raise OSError("config on a disconnected drive")

        monkeypatch.setattr(deepseek_client, "readiness", broken)
        ready, detail = supervisor._cloud_up()

        assert not ready
        assert "OSError" in detail and "disconnected drive" in detail

    def test_the_service_runs_a_pass_when_only_the_fallback_is_up(self, sandbox, monkeypatch):
        configure_cloud(sandbox)
        supervisor = service.Supervisor("test", 300)
        calls: list[bool] = []

        class FakeWorker:
            def llama_is_up(self):
                return False, "connection refused"

            def run(self, should_stop=None):
                calls.append(True)
                supervisor.stop_event.set()          # one pass is enough
                return 0

        lines: list[str] = []
        monkeypatch.setattr(supervisor, "_import_worker", lambda: FakeWorker())
        monkeypatch.setattr(supervisor, "_pending_names", lambda: set())
        monkeypatch.setattr(service, "log", lines.append)
        monkeypatch.setattr(service.os, "chdir", lambda path: None)

        supervisor.run()

        assert calls == [True], "the fallback was configured but no pass ran"
        assert any("using the DeepSeek fallback" in line for line in lines), lines

    def test_the_service_waits_without_running_when_both_are_down(self, sandbox, monkeypatch):
        supervisor = service.Supervisor("test", 300)
        calls: list[bool] = []

        class FakeWorker:
            def llama_is_up(self):
                return False, "connection refused"

            def run(self, should_stop=None):          # pragma: no cover - must not run
                calls.append(True)
                return 0

        def mode(worker):
            supervisor.stop_event.set()
            return "none", "connection refused", "no key"

        lines: list[str] = []
        monkeypatch.setattr(supervisor, "_import_worker", lambda: FakeWorker())
        monkeypatch.setattr(supervisor, "_pending_names", lambda: set())
        monkeypatch.setattr(supervisor, "_mode", mode)
        monkeypatch.setattr(service, "log", lines.append)
        monkeypatch.setattr(service.os, "chdir", lambda path: None)

        supervisor.run()

        assert calls == []
        assert any("no DeepSeek fallback" in line for line in lines), lines


def test_a_second_instance_stands_down(sandbox, monkeypatch):
    make_pending("BAC.json", sandbox.data)
    monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
    monkeypatch.setattr(llama_client, "score_article", fake_model())

    with store.instance_lock(sandbox.state / "worker.lock"):
        code = sentiment_worker.run(directory=sandbox.data, force=True)

    assert code == sentiment_worker.EXIT_OK
    assert (sandbox.data / "BAC.us.new.json").exists(), "a second tick processed the file"
    # The poll line is written before the lock is taken, so "no log at all" is no
    # longer the test: the test is that nothing was PROCESSED.
    assert not any(" processing " in line for line in log_lines(sandbox))


def test_a_file_being_written_is_never_claimed():
    """The three states, and the one that must never be read.

    The collector writes <SYMBOL>.pending.json while appending, then renames to .new.json
    when complete. Reading a .pending file would score a partial article list, so it is
    excluded by suffix rather than by age or a lock.
    """
    assert config.is_writing("BAC.us.pending.json")
    assert not config.is_pending("BAC.us.pending.json"), "a partially written file was claimed"
    assert config.is_pending("BAC.us.new.json")
    assert config.finished_name("BAC.us.new.json") == "BAC.us.json"
    assert not config.is_pending("BAC.json"), "a finished file was claimed again"
    # And the run itself leaves a .pending file alone.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        partial = directory / "BAC.us.pending.json"
        partial.write_text('{"symbol": "BAC"', encoding="utf-8")  # deliberately truncated
        code = sentiment_worker.run(directory=directory, force=True)
        assert code == sentiment_worker.EXIT_OK
        assert partial.exists(), "a .pending file was touched"
        assert not (directory / "BAC.us.json").exists(), "a .pending file was processed"


def test_australian_files_are_scored_before_american_ones(sandbox):
    """Market order in the queue: .au first, then .us, then anything else.

    The ASX closes before the US opens, so an Australian file has less runway than an
    American one and must not sit behind a deep .us backlog.
    """
    assert config.country_priority("BHP.au.new.json") < config.country_priority("BHP.us.new.json")
    assert config.country_priority("XYZ.uk.new.json") > config.country_priority("BHP.us.new.json")
    assert config.country_priority("BHP.us.new.json") < config.country_priority("XYZ.uk.new.json")

    # And the store's listing applies it.
    import store
    for name in ("AAA.us.new.json", "ZZZ.au.new.json", "MMM.uk.new.json"):
        (sandbox.data / name).write_text("{}", encoding="utf-8")
    listed = [p.name for p in store.discover(sandbox.data)]
    assert listed[0].endswith(".au.new.json"), listed
    assert listed[-1].endswith(".uk.new.json"), listed

class TestFreshWork:
    """Pending is work. A file that cannot be processed leaves the queue by being renamed."""

    @staticmethod
    def failure(name: str, when: datetime) -> dict:
        return {
            "symbol": name.split(".")[0],
            "file": name,
            "attempts": 1309,
            "last_error": "does not match schema.json",
            "last_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    def _failures(self, *entries) -> dict:
        return {entry["symbol"]: entry for entry in entries}

    def test_a_pending_file_is_work_even_after_a_failure(self, tmp_path):
        # Renaming a Failed file back is the operator saying "score this again". A failure
        # recorded before that rename used to veto it, which left the file unprocessable
        # with no way back short of touching it.
        path = tmp_path / "APX.au.new.json"
        path.write_text("{}", encoding="utf-8")
        when = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

        fresh = sentiment_worker.fresh_work([path], self._failures(self.failure(path.name, when)))

        assert fresh == [path]

    def test_an_empty_queue_is_no_work(self):
        assert sentiment_worker.fresh_work([], {}) == []

    def test_a_new_file_is_work(self, tmp_path):
        path = tmp_path / "NEW.us.new.json"
        path.write_text("{}", encoding="utf-8")

        fresh = sentiment_worker.fresh_work([path], {})

        assert fresh == [path]

    def test_a_file_rewritten_since_it_failed_is_work(self, tmp_path):
        path = tmp_path / "APX.au.new.json"
        path.write_text("{}", encoding="utf-8")
        # The failure predates the file: something rewrote it, so it is worth a model.
        old = datetime.fromtimestamp(path.stat().st_mtime - 600, tz=timezone.utc)

        fresh = sentiment_worker.fresh_work([path], self._failures(self.failure(path.name, old)))

        assert fresh == [path]

    def test_a_failure_from_another_name_does_not_shadow_a_new_file(self, tmp_path):
        path = tmp_path / "APX.au.new.json"
        path.write_text("{}", encoding="utf-8")
        stale = datetime.fromtimestamp(path.stat().st_mtime - 600, tz=timezone.utc)

        fresh = sentiment_worker.fresh_work(
            [path], self._failures(self.failure("NXT.au.new.json", stale))
        )

        assert fresh == [path]

class TestFailedNaming:
    """A file that cannot be processed is left as <Symbol>.<market>.Failed.json."""

    def test_the_name_replaces_the_state_with_failed(self):
        assert config.failed_name("BHP.au.new.json") == "BHP.au.Failed.json"
        assert config.failed_name("MVLL.us.pending.json") == "MVLL.us.Failed.json"

    def test_a_failed_file_is_no_longer_pending(self):
        assert config.is_failed("BHP.au.Failed.json") is True
        assert config.is_failed("BHP.au.new.json") is False
        assert config.is_pending("BHP.au.Failed.json") is False

    def test_the_rename_leaves_it_in_the_folder_and_logs_it(self, tmp_path):
        path = tmp_path / "MVLL.us.new.json"
        path.write_text("{}", encoding="utf-8")

        sentiment_worker.mark_failed(path, "not valid JSON", log_dir=tmp_path)

        renamed = tmp_path / "MVLL.us.Failed.json"
        assert renamed.is_file(), "the file should still be in the folder, under Failed"
        assert not path.exists()
        log_text = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.log"))
        assert "MVLL.us.new.json -> MVLL.us.Failed.json" in log_text
        assert "not valid JSON" in log_text

    def test_a_missing_file_does_not_raise(self, tmp_path):
        # Lost between discovery and the failure: the pass must survive it.
        sentiment_worker.mark_failed(tmp_path / "GONE.us.new.json", "nope", log_dir=tmp_path)

class TestStopMidFile:
    """A stop gives the file in flight a grace window, then abandons what is left of it."""

    def test_a_file_that_finishes_within_the_grace_is_written(self, sandbox, monkeypatch):
        # The common case: the file is a few articles from done, so stopping would throw the
        # scoring away. The grace lets it land, and only then does the pass end.
        pending = make_pending("BAC.json", sandbox.data)
        monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
        monkeypatch.setattr(llama_client, "score_article", fake_model())

        outcome = sentiment_worker.process_file(
            pending,
            model="test-model",
            now=store.now_utc(),
            should_stop=lambda: True,
        )

        assert outcome.ok, "a stop must not turn a finished file into a failure"
        finished = sandbox.data / config.finished_name(pending.name)
        assert finished.is_file(), "the finished file is written"
        assert not pending.exists(), "and the marked name is gone"

    def test_a_file_that_outlasts_the_grace_is_abandoned(self, sandbox, monkeypatch):
        pending = make_pending("BAC.json", sandbox.data)
        before = digest(pending)
        monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
        monkeypatch.setattr(llama_client, "score_article", fake_model())
        monkeypatch.setattr(config, "STOP_GRACE_S", 0.0)   # the grace has run out

        with pytest.raises(sentiment_worker.FileStopped):
            sentiment_worker.process_file(
                pending,
                model="test-model",
                now=store.now_utc(),
                should_stop=lambda: True,
            )

        assert pending.exists(), "an abandoned file stays exactly where it was"
        assert digest(pending) == before
        assert not (sandbox.data / "BAC.json").exists()

    def test_a_stop_mid_pass_abandons_the_file_and_ends_the_pass(self, sandbox, monkeypatch):
        pending = make_pending("BAC.json", sandbox.data)
        monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
        monkeypatch.setattr(llama_client, "score_article", fake_model())
        monkeypatch.setattr(config, "STOP_GRACE_S", 0.0)
        checks = {"count": 0}

        def stop() -> bool:
            checks["count"] += 1
            return checks["count"] > 1      # the loop's own check passes, the article's stops

        sentiment_worker.run(directory=sandbox.data, force=True, should_stop=stop)

        assert pending.exists()
        assert not (sandbox.data / "BAC.json").exists()
        assert any("stopped by request" in line for line in log_lines(sandbox))


class TestStaleLocalReading:
    """A pending file's local reading is overwritten, so a stale value must not block it."""

    def test_a_zero_local_score_is_overwritten_rather_than_rejected(self, sandbox, monkeypatch):
        payload = fixture("BAC.json")
        payload["local_sentiment_score"] = 0
        payload["local_sentiment_status"] = "ok"
        pending = sandbox.data / "BAC.us.new.json"
        pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        monkeypatch.setattr(llama_client, "model_name", lambda timeout=None: "test-model")
        monkeypatch.setattr(llama_client, "score_article", fake_model())

        code = sentiment_worker.run(directory=sandbox.data, force=True)

        assert code == sentiment_worker.EXIT_OK
        finished = sandbox.data / "BAC.us.json"
        assert finished.is_file(), "the pass should write the file, not mark it Failed"
        assert not (sandbox.data / "BAC.us.Failed.json").exists()
        written = json.loads(finished.read_text(encoding="utf-8"))
        assert written["local_sentiment_score"] != 0, "the stale score is replaced"
