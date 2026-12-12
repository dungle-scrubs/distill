"""Batch selection, truncation, child job IDs and progress output."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import distill
from distill import pipeline
from distill import youtube as youtube_module
from distill.errors import DistillError
from distill.job_store import JobStore, validate_job_id
from distill.run_command import CommandResult

PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLQHpFq3RA7fEJ0z3DABwTPvwre0Vu6OBH"
VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

SRC_ROOT = Path(distill.__file__).resolve().parent.parent
"""Where the package lives, so a subprocess can import it without installing it."""


def a_directory_of_videos(root: Path, count: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (root / f"video{index:03d}.mp4").write_bytes(b"not a real video")
    return root


def stub_children(monkeypatch: pytest.MonkeyPatch, name: str) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def stub(args: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        seen.append(args)
        return {"manifest_path": "stubbed", "cached": False}

    monkeypatch.setattr(pipeline, name, stub)
    return seen


def a_record(root: Path, job_id: str) -> dict[str, Any] | None:
    record = JobStore.open(root).read(job_id)
    return None if record is None else record.to_dict()


@pytest.mark.parametrize(
    ("label", "path"),
    [
        ("missing", None),
        ("empty", ""),
        ("blank", "   "),
        ("not text", 42),
    ],
    ids=["missing", "empty", "blank", "not-text"],
)
def test_a_directory_batch_without_a_usable_path_starts_no_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, label: str, path: Any
) -> None:
    root = tmp_path / "output"
    children = stub_children(monkeypatch, "process_local_video")
    args: dict[str, Any] = {
        "output_dir": str(root),
        "job_id": "distill-no-path",
    }
    if label != "missing":
        args["path"] = path

    with pytest.raises(DistillError) as failure:
        pipeline.process_video_directory(args)

    assert failure.value.code == "E_BAD_SOURCE"
    assert failure.value.stage == "source"
    assert children == [], "a batch with no path started a child"
    # No run happened, so no record of one was left behind.
    assert a_record(root, "distill-no-path") is None


def test_a_directory_batch_named_by_a_dot_scans_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    working = tmp_path / "working"
    a_directory_of_videos(working, 2)
    root = tmp_path / "output"
    children = stub_children(monkeypatch, "process_local_video")

    monkeypatch.chdir(working)
    result = pipeline.process_video_directory(
        {"path": ".", "output_dir": str(root), "job_id": "distill-dot"}
    )

    assert result["video_count"] == 2
    assert len(children) == 2


def test_the_tool_handler_refuses_a_missing_path_the_same_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "output"
    stub_children(monkeypatch, "process_local_video")

    with pytest.raises(DistillError) as failure:
        pipeline.call_registered_tool(
            "process_video_directory", {"output_dir": str(root), "job_id": "distill-tool-no-path"}
        )

    assert failure.value.code == "E_BAD_SOURCE"


@pytest.mark.parametrize(
    ("count", "limit", "selected", "truncated"),
    [(52, None, 50, True), (52, 52, 52, False), (52, 5, 5, True), (2, 5, 2, False)],
)
def test_directory_limits(monkeypatch, tmp_path, count, limit, selected, truncated):
    videos = a_directory_of_videos(tmp_path / "videos", count)
    children = stub_children(monkeypatch, "process_local_video")
    args = {"path": str(videos), "output_dir": str(tmp_path / "output")}
    if limit is not None:
        args["max_items"] = limit

    result = pipeline.process_video_directory(args)

    assert result["video_count"] == result["processed_count"] == len(children) == selected
    assert result["matched_count"] == count
    assert result["max_items"] == (limit or pipeline.DEFAULT_DIRECTORY_MAX_ITEMS)
    assert result["truncated"] is truncated
    assert result["error_count"] == 0


@pytest.mark.parametrize(
    ("count", "limit", "selected", "truncated"),
    [(26, None, 25, True), (4, 3, 3, True), (3, 3, 3, False), (2, 3, 2, False)],
)
def test_playlist_limits(monkeypatch, tmp_path, count, limit, selected, truncated):
    asked = []

    def listing(_url: str, requested: int, *_extra: Any) -> list[str]:
        asked.append(requested)
        return [f"{VIDEO_URL}&list=entry{i}" for i in range(min(count, requested))]

    monkeypatch.setattr(pipeline, "youtube_playlist_urls", listing)
    children = stub_children(monkeypatch, "process_youtube_video")
    args = {"url": PLAYLIST_URL, "output_dir": str(tmp_path / "output")}
    if limit is not None:
        args["max_items"] = limit

    result = pipeline.process_youtube_playlist(args)

    assert result["max_items"] == (limit or pipeline.DEFAULT_PLAYLIST_MAX_ITEMS)
    assert asked == [result["max_items"] + 1]
    assert result["video_count"] == result["processed_count"] == len(children) == selected
    assert result["truncated"] is truncated
    assert result["error_count"] == 0


def test_the_playlist_listing_is_bounded_at_the_yt_dlp_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: Any) -> CommandResult:
        argv.append(list(command))
        return CommandResult(
            tool="yt-dlp",
            argv=tuple(command),
            returncode=0,
            stdout="\n".join(f"https://example.test/{index}" for index in range(3)) + "\n",
            stderr="",
            stdout_truncated=False,
            stderr_truncated=False,
            duration_sec=0.1,
        )

    monkeypatch.setattr(youtube_module, "run", fake_run)

    urls = youtube_module.youtube_playlist_urls(PLAYLIST_URL, 2)

    assert urls == ["https://example.test/0", "https://example.test/1"]
    assert len(argv) == 1
    command = argv[0]
    assert "--playlist-items" in command
    assert command[command.index("--playlist-items") + 1] == "1:2"


def test_a_parent_identifier_whose_longest_child_fits_starts_its_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    videos = a_directory_of_videos(tmp_path / "videos", 9)
    root = tmp_path / "output"
    children = stub_children(monkeypatch, "process_local_video")
    parent_id = "a" * 126

    result = pipeline.process_video_directory(
        {"path": str(videos), "output_dir": str(root), "job_id": parent_id}
    )

    assert result["processed_count"] == 9
    assert [child["job_id"] for child in children] == [
        f"{parent_id}-{index}" for index in range(1, 10)
    ]
    assert max(len(child["job_id"]) for child in children) == 128


def test_a_parent_identifier_whose_longest_child_does_not_fit_starts_no_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    videos = a_directory_of_videos(tmp_path / "videos", 10)
    root = tmp_path / "output"
    children = stub_children(monkeypatch, "process_local_video")
    parent_id = "a" * 126

    with pytest.raises(DistillError) as failure:
        pipeline.process_video_directory(
            {"path": str(videos), "output_dir": str(root), "job_id": parent_id}
        )

    assert failure.value.code == "E_BAD_JOB_ID"
    assert children == [], "the batch started a child it could not record"
    record = a_record(root, parent_id)
    assert record is not None
    assert record["status"] == "failed"
    assert record["error"]["code"] == "E_BAD_JOB_ID"


def test_a_parent_identifier_one_character_longer_starts_no_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    videos = a_directory_of_videos(tmp_path / "videos", 1)
    root = tmp_path / "output"
    children = stub_children(monkeypatch, "process_local_video")
    parent_id = "a" * 127

    with pytest.raises(DistillError) as failure:
        pipeline.process_video_directory(
            {"path": str(videos), "output_dir": str(root), "job_id": parent_id}
        )

    assert failure.value.code == "E_BAD_JOB_ID"
    assert children == []


def test_the_identifier_domain_is_the_one_the_batch_checks_against() -> None:
    assert validate_job_id("a" * 126 + "-9") == "a" * 126 + "-9"
    with pytest.raises(DistillError) as failure:
        validate_job_id("a" * 126 + "-10")
    assert failure.value.code == "E_BAD_JOB_ID"


def test_a_batch_with_a_closed_error_channel_keeps_stdout_a_json_document(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config = home / "config"
    config.mkdir(parents=True)
    videos = tmp_path / "videos"
    videos.mkdir()
    # The output root has to be under the home the child process is given:
    # that is where Distill publishes bundles, and a root outside it is
    # refused before the batch starts.
    root = home / "cache"
    job_id = "distill-closed-stderr"

    command = [
        sys.executable,
        "-m",
        "distill.cli",
        "process-video-directory",
        str(videos),
        "--output-dir",
        str(root),
        "--job-id",
        job_id,
    ]
    environment = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(SRC_ROOT),
        "DISTILL_CONFIG_DIR": str(config),
    }

    completed = subprocess.run(
        ["/bin/sh", "-c", 'exec "$@" 2>&-', "sh", *command],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(tmp_path),
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    # One JSON document, and no progress record on stdout to break it.
    payload = json.loads(completed.stdout)
    assert payload["processed_count"] == 0
    assert "distill.progress" not in completed.stdout
    # The progress the caller can no longer see is still recorded.
    record = a_record(root, job_id)
    assert record is not None
    assert record["stage"] == "directory_scan"
    assert record["stage_status"] == "completed"


@pytest.mark.parametrize("closed", [False, True])
def test_a_progress_note_survives_a_missing_error_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, closed: bool
) -> None:
    root = tmp_path / "output"
    store = JobStore.open(root)
    store.start("distill-no-stderr", "process_video_directory")
    seen: list[Any] = []
    emitter = pipeline.job_progress_emitter(store, "distill-no-stderr", observer=seen.append)

    with (tmp_path / "stream").open("w") as stream:
        pass
    monkeypatch.setattr(sys, "stderr", stream if closed else None)
    from distill.progress import ProgressEvent

    emitter(
        ProgressEvent(
            sequence=1,
            mechanism="directory_scan",
            status="running",
            overall_percent=0.0,
            timestamp=0.0,
        )
    )

    record = a_record(root, "distill-no-stderr")
    assert record is not None
    assert record["stage"] == "directory_scan"
    assert record["stage_status"] == "running"
    assert len(seen) == 1
