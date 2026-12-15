"""
Unit tests for PruneQuest Run Management (UX Release B).
Tests RunManager discovery, inspection, sorting/filtering, comparison, logs, and RunLock.
"""

import os
import json
import tempfile
import subprocess
import sys
from pathlib import Path
import pytest
from prunequest.runs import RunManager, RunLock, RunLockError
from prunequest.events.models import EventCategory
from tests.fixtures.runs import create_mock_run


def test_run_manager_discovery_and_filtering():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create 3 distinct runs
        create_mock_run(tmpdir, "run_1", model_id="Qwen/Qwen2.5-0.5B-Instruct", status="completed", compression_pct=10.0, timestamp="2026-11-11T10:00:00Z")
        create_mock_run(tmpdir, "run_2", model_id="meta-llama/Llama-3.2-1B-Instruct", status="interrupted", compression_pct=25.0, timestamp="2026-11-11T11:00:00Z")
        create_mock_run(tmpdir, "run_3", model_id="Qwen/Qwen2.5-Math-1.5B-Instruct", status="completed", compression_pct=15.0, timestamp="2026-11-11T12:00:00Z")

        all_runs = RunManager.list_runs(runs_root=tmpdir, sort="newest")
        assert len(all_runs) == 3
        # Check sorting by newest
        assert all_runs[0].run_id == "run_3"
        assert all_runs[2].run_id == "run_1"

        # Check sorting by compression
        comp_sorted = RunManager.list_runs(runs_root=tmpdir, sort="compression")
        assert comp_sorted[0].run_id == "run_2"  # 25%
        assert comp_sorted[1].run_id == "run_3"  # 15%
        assert comp_sorted[2].run_id == "run_1"  # 10%

        # Check filtering by status
        interrupted_runs = RunManager.list_runs(runs_root=tmpdir, status="interrupted")
        assert len(interrupted_runs) == 1
        assert interrupted_runs[0].run_id == "run_2"

        # Check filtering by model
        qwen_runs = RunManager.list_runs(runs_root=tmpdir, model="qwen")
        assert len(qwen_runs) == 2


def test_run_manager_get_run_details():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "test_inspect_run", compression_pct=18.72, retention_pct=99.21)

        # Inspect via run_id
        details = RunManager.get_run("test_inspect_run", runs_root=tmpdir)
        assert details.run_id == "test_inspect_run"
        assert details.compression_pct == 18.72
        assert details.accuracy_retention_pct == 99.21
        assert details.reload_verified is True
        assert details.schema_version == 2

        # Inspect via absolute path
        details_path = RunManager.get_run(run_dir)
        assert details_path.run_id == "test_inspect_run"


def test_results_only_run_resolves_by_listed_id(tmp_path):
    run_dir = tmp_path / "archive"
    run_dir.mkdir()
    results = {"run_id": "recorded-57", "parameters_pruned_pct": 18.5}
    (run_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")

    [summary] = RunManager.list_runs(runs_root=str(tmp_path))
    assert summary.run_id == "recorded-57"
    details = RunManager.get_run(summary.run_id, runs_root=str(tmp_path))
    assert details.run_dir == str(run_dir)
    assert details.run_id == summary.run_id
    assert details.compression_pct == 18.5


def test_manifest_id_takes_precedence_over_stale_results_id(tmp_path):
    run_dir = tmp_path / "archive"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text('{"run_id": "current"}', encoding="utf-8")
    (run_dir / "results.json").write_text('{"run_id": "stale"}', encoding="utf-8")

    assert RunManager.resolve_run_dir("current", runs_root=str(tmp_path)) == str(run_dir)
    with pytest.raises(FileNotFoundError):
        RunManager.resolve_run_dir("stale", runs_root=str(tmp_path))


def test_manifest_match_wins_over_results_only_copy(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    original = tmp_path / "original"
    archive.mkdir()
    original.mkdir()
    (archive / "results.json").write_text('{"run_id": "shared"}', encoding="utf-8")
    (original / "manifest.json").write_text('{"run_id": "shared"}', encoding="utf-8")
    monkeypatch.setattr(os, "listdir", lambda path: ["archive", "original"])

    assert RunManager.resolve_run_dir("shared", runs_root=str(tmp_path)) == str(original)


def test_run_manager_compare_runs():
    with tempfile.TemporaryDirectory() as tmpdir:
        create_mock_run(tmpdir, "run_gsm_1", benchmark="gsm8k", compression_pct=10.0, retention_pct=99.0)
        create_mock_run(tmpdir, "run_gsm_2", benchmark="gsm8k", compression_pct=15.0, retention_pct=98.5)
        create_mock_run(tmpdir, "run_arc_1", benchmark="arc_easy", compression_pct=20.0, retention_pct=97.0)

        # Compare compatible runs
        cmp_compat = RunManager.compare_runs("run_gsm_1", "run_gsm_2", runs_root=tmpdir)
        assert cmp_compat.is_compatible is True
        assert len(cmp_compat.compatibility_notes) == 0
        assert cmp_compat.compression_diff_pct == 5.0  # 15 - 10

        # Compare incompatible runs (different benchmarks)
        cmp_incompat = RunManager.compare_runs("run_gsm_1", "run_arc_1", runs_root=tmpdir)
        assert cmp_incompat.is_compatible is False
        assert any("Incompatible benchmarks" in note for note in cmp_incompat.compatibility_notes)


def test_run_manager_logs():
    with tempfile.TemporaryDirectory() as tmpdir:
        create_mock_run(tmpdir, "run_logs_test")

        logs = RunManager.get_run_logs("run_logs_test", runs_root=tmpdir)
        assert len(logs) == 3

        # Filter by phase
        val_logs = RunManager.get_run_logs("run_logs_test", phase="validation", runs_root=tmpdir)
        assert len(val_logs) == 1
        assert val_logs[0].event_type == EventCategory.CANDIDATE_ACCEPTED


def test_run_lock_rejects_a_second_holder(tmp_path):
    lock = RunLock(str(tmp_path))
    with lock:
        with pytest.raises(RunLockError, match="already locked"):
            RunLock(str(tmp_path)).acquire()

        contender = (
            "import sys; from prunequest.runs import RunLock; "
            "RunLock(sys.argv[1]).acquire()"
        )
        result = _run_lock_subprocess(contender, tmp_path)
        assert result.returncode != 0
        assert "RunLockError" in result.stderr
    assert not Path(lock.lock_file).exists()


def test_run_lock_recovers_after_a_process_exits_without_releasing(tmp_path):
    holder = (
        "import os, sys; from prunequest.runs import RunLock; "
        "lock = RunLock(sys.argv[1]); lock.acquire(); os._exit(0)"
    )
    result = _run_lock_subprocess(holder, tmp_path)
    assert result.returncode == 0, result.stderr

    lock = RunLock(str(tmp_path))
    assert Path(lock.lock_file).exists()
    with lock:
        assert json.loads(Path(lock.lock_file).read_text())["pid"] == os.getpid()


def test_run_lock_respects_live_legacy_lock(tmp_path, monkeypatch):
    lock = RunLock(str(tmp_path))
    metadata = Path(lock.lock_file)
    metadata.write_text(json.dumps({"pid": 42}))
    monkeypatch.setattr("prunequest.runs.manager.psutil.pid_exists", lambda pid: pid == 42)

    with pytest.raises(RunLockError, match="active process PID 42"):
        lock.acquire()
    assert json.loads(metadata.read_text()) == {"pid": 42}

    metadata.write_text(json.dumps({"pid": 43}))
    with lock:
        assert json.loads(metadata.read_text())["pid"] == os.getpid()


def _run_lock_subprocess(script, run_dir):
    source_dir = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(
        [sys.executable, "-c", script, str(run_dir)],
        env={**os.environ, "PYTHONPATH": str(source_dir)},
        capture_output=True,
        text=True,
        timeout=60,
    )
