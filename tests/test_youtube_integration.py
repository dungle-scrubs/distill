from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import lease_is_held
from runtime_fakes import configure_run
from test_local_integration import fake_transcribe, make_short_screencast

from distill import acquisition, media_inspect, source_identity, youtube
from distill import pipeline as distill_session
from distill import source as distill_source
from distill.acquisition import AcquiredSource, AcquisitionLease
from distill.artifacts import Provenance
from distill.errors import DistillError
from distill.local_vision import LocalVisionProbe
from distill.progress import ProgressReporter
from distill.source import SourceInfo
from distill.source_identity import youtube_lock_key as remote_lock_key
from distill.youtube import YouTubeMetadata


def test_mocked_youtube_integration_passes_through_shared_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "youtube.mp4"
    make_short_screencast(video)
    lock_key = remote_lock_key("abcdefghijk")

    def fake_resolve(
        _provider: object,
        request: Any,
        downloader: object = None,
        metadata: object = None,
    ) -> SourceInfo:
        _ = (downloader, metadata)
        return SourceInfo(
            source_type="youtube",
            resolved_path=video,
            duration_sec=1.0,
            source_fingerprint="abcdefghijk",
            source_hash=f"youtube-{request.options.opts_hash('youtube')}",
            warnings=[],
            provenance=Provenance(
                canonical_url="https://www.youtube.com/watch?v=abcdefghijk",
                duration_sec=1.0,
                processed_at="2026-07-29T14:20:00Z",
            ),
            remote_source_id="abcdefghijk",
            remote_lock_key=lock_key,
        )

    monkeypatch.setattr(
        distill_source.YouTubeSourceProvider,
        "resolve",
        fake_resolve,
    )
    configure_run(monkeypatch, transcribe=fake_transcribe)
    monkeypatch.setattr(
        youtube,
        "youtube_metadata",
        lambda _url, *extra: YouTubeMetadata("abcdefghijk", "", []),
    )

    response = distill_session.process_youtube_video(
        {
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "output_dir": str(tmp_path / "cache"),
            "ocr": False,
            "redact_secrets": False,
            "caption_frames": False,
            "max_keyframes": 3,
            "max_static_window_sec": 1,
        }
    )

    assert Path(response["transcript_path"]).exists()
    assert response["frames"]
    assert response["cached"] is False


def test_cache_hit_skips_youtube_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "youtube.mp4"
    make_short_screencast(video)
    video_id = "abcdefghijk"
    fingerprint = hashlib.sha256(video_id.encode()).hexdigest()
    lock_key = remote_lock_key(video_id)
    download_calls = {"count": 0}

    def fake_resolve(
        _provider: object,
        request: Any,
        downloader: object = None,
        metadata: object = None,
    ) -> SourceInfo:
        _ = (downloader, metadata)
        download_calls["count"] += 1
        return SourceInfo(
            source_type="youtube",
            resolved_path=video,
            duration_sec=1.0,
            source_fingerprint=fingerprint,
            source_hash=source_identity.bundle_key(
                fingerprint, request.options.opts_hash("youtube")
            ),
            warnings=[],
            provenance=Provenance(
                canonical_url=f"https://www.youtube.com/watch?v={video_id}",
                duration_sec=1.0,
                processed_at="2026-07-29T14:20:00Z",
            ),
            remote_source_id=video_id,
            remote_lock_key=lock_key,
        )

    monkeypatch.setattr(distill_source.YouTubeSourceProvider, "resolve", fake_resolve)
    configure_run(monkeypatch, transcribe=fake_transcribe)
    monkeypatch.setattr(
        youtube,
        "youtube_metadata",
        lambda _url, *extra: YouTubeMetadata(video_id, "", []),
    )

    args = {
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "output_dir": str(tmp_path / "cache"),
        "ocr": False,
        "redact_secrets": False,
        "caption_frames": False,
        "max_keyframes": 3,
        "max_static_window_sec": 1,
    }

    first = distill_session.process_youtube_video(args)
    assert first["cached"] is False
    assert download_calls["count"] == 1

    second = distill_session.process_youtube_video(args)
    assert second["cached"] is True
    assert download_calls["count"] == 1


def test_successful_youtube_run_with_local_vision_warning_finishes_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "youtube.mp4"
    make_short_screencast(video)
    reporters: list[ProgressReporter] = []
    video_id = "abcdefghijk"

    class FakeDownloader:
        def __init__(
            self,
            output_root: Path,
            *,
            lock_wait_sec: float = 0.0,
            **downloader_args: Any,
        ) -> None:
            # The budget the run named reaches the downloader (D-044), so a
            # stand-in for one takes it too - taking a different shape here is
            # how the suite stopped noticing that production passed none. The
            # remaining constructor args (stage, download_args, ...) name how
            # the tool would be invoked; a stand-in that runs no tool accepts
            # and ignores them.
            self.lock_wait_sec = lock_wait_sec
            self.lock_path = output_root / "_youtube_locks" / "abcdefghijk.lock"
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)

        def acquire(
            self,
            _url: str,
            lock_key: str,
            progress: ProgressReporter | None = None,
        ) -> AcquiredSource:
            if progress:
                progress.update("youtube_download", percent=55.0)
                progress.complete("youtube_download", detail={"path": str(video)})
            # A real lease, taken the way the real downloader takes it: a
            # stand-in holding no lock would say nothing about when the run
            # gives the source back.
            lease = AcquisitionLease.take(lock_key, self.lock_path)
            assert lease is not None
            return AcquiredSource(path=video, lease=lease)

    def fake_probe(_config: object) -> LocalVisionProbe:
        return LocalVisionProbe(
            available=False,
            backend="rapid-mlx",
            model="qwen3-vl:8b",
            base_url="http://127.0.0.1:8000/v1",
            code="local_vision_rapid_mlx_unavailable",
            message="Rapid-MLX unavailable in test",
            detail={},
        )

    def make_reporter(**_kwargs: object) -> ProgressReporter:
        reporter = ProgressReporter()
        reporters.append(reporter)
        return reporter

    monkeypatch.setattr(distill_session, "ProgressReporter", make_reporter)
    monkeypatch.setattr(acquisition, "YtDlpDownloader", FakeDownloader)
    monkeypatch.setattr(
        youtube,
        "youtube_metadata",
        lambda _url, *extra: YouTubeMetadata(video_id, "", []),
    )
    monkeypatch.setattr(acquisition, "check_disk_floor", lambda _path: None)
    monkeypatch.setattr(media_inspect, "probe_duration", lambda _path: (1.0, []))
    monkeypatch.setattr("distill.source._probe_endpoint", fake_probe)
    # R-36: transcription is the pipeline reading the acquired media, so the
    # lease must still be held while it runs. Observing it here rather than
    # after the run is what distinguishes "held for the read lifetime" from
    # "released at some point".
    lock_path = tmp_path / "cache" / "_youtube_locks" / "abcdefghijk.lock"
    held_during_read: list[bool] = []

    def transcribe_under_the_lease(*args: Any, **kwargs: Any) -> Any:
        held_during_read.append(lease_is_held("abcdefghijk", lock_path))
        return fake_transcribe(*args, **kwargs)

    configure_run(monkeypatch, transcribe=transcribe_under_the_lease)

    response = distill_session.process_youtube_video(
        {
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "output_dir": str(tmp_path / "cache"),
            "ocr": False,
            "redact_secrets": False,
            "caption_frames": True,
            "force_reprocess": True,
            "max_keyframes": 3,
            "max_static_window_sec": 1,
        }
    )

    assert response["cached"] is False
    assert Path(response["manifest_path"]).exists()
    assert held_during_read == [True]
    # ... and released once the run has no further use for the media.
    assert not lease_is_held("abcdefghijk", lock_path)
    assert any(
        warning["code"] == "local_vision_rapid_mlx_unavailable" for warning in response["warnings"]
    )
    assert response["progress"]["overall_percent"] == 100.0
    assert response["progress"]["mechanisms"]["youtube_download"]["status"] == "completed"
    assert response["progress"]["mechanisms"]["bundle_publish"]["status"] == "completed"
    assert response["progress"]["mechanisms"]["bundle_publish"]["detail"]["generation"] == "g1"

    manifest = json.loads(Path(response["manifest_path"]).read_text())
    assert manifest["progress"]["overall_percent"] == 100.0
    assert manifest["progress"]["mechanisms"]["youtube_download"]["status"] == "completed"
    assert "path" not in manifest["progress"]["mechanisms"]["youtube_download"]["detail"]
    assert manifest["progress"]["mechanisms"]["bundle_publish"]["status"] == "completed"
    portable_manifest = {
        key: value
        for key, value in manifest.items()
        if key not in {"source_resolved_path", "warnings"}
    }
    assert str(tmp_path) not in json.dumps(portable_manifest)
    assert reporters[0].states["youtube_download"].status == "completed"
    assert reporters[0].states["bundle_publish"].detail["generation"] == "g1"

    manifest["progress"] = {
        "overall_percent": 83.6,
        "mechanisms": {
            "youtube_download": {
                "status": "running",
                "percent": 0.0,
                "weight": 15.0,
                "detail": {},
            },
            "bundle_publish": {
                "status": "running",
                "percent": 0.0,
                "weight": 3.0,
                "detail": {"generation": None},
            },
        },
    }
    Path(response["manifest_path"]).write_text(json.dumps(manifest, indent=2) + "\n")

    cached = distill_session.process_youtube_video(
        {
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "output_dir": str(tmp_path / "cache"),
            "ocr": False,
            "redact_secrets": False,
            "caption_frames": True,
            "max_keyframes": 3,
            "max_static_window_sec": 1,
        }
    )
    cached_manifest = json.loads(Path(cached["manifest_path"]).read_text())

    assert cached["cached"] is True
    assert cached["progress"]["overall_percent"] == 100.0
    assert cached["progress"]["mechanisms"]["youtube_download"]["status"] == "skipped_or_cached"
    assert cached["progress"]["mechanisms"]["bundle_publish"]["status"] == "skipped_or_cached"
    assert cached_manifest["progress"]["overall_percent"] == 100.0
    assert (
        cached_manifest["progress"]["mechanisms"]["youtube_download"]["status"]
        == "skipped_or_cached"
    )


# `test_concurrent_youtube_calls_for_same_video_share_lock_key` lived here and
# was classified a *defect* under R-07: it called `remote_lock_key` twice in one
# thread and asserted a pure hash is stable, which exercises no concurrency at
# all while reading as if it covered two runs meeting. Real mutual exclusion is
# the kernel's, and it is proved by two real processes in
# `tests/test_bundle_locking.py` (bundle lock) and
# `tests/test_source_acquisition.py` (acquisition lease).


def test_youtube_playlist_uses_playlist_output_subdirectory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    url = "https://www.youtube.com/playlist?list=PLQHpFq3RA7fEJ0z3DABwTPvwre0Vu6OBH"
    child_urls = ["https://www.youtube.com/watch?v=one", "https://www.youtube.com/watch?v=two"]
    seen_child_args: list[dict[str, object]] = []

    monkeypatch.setattr(
        distill_session,
        "youtube_playlist_urls",
        lambda _url, _max_items, *extra: child_urls,
    )

    def fake_process_youtube_video(args: dict[str, object], **_budget: float) -> dict[str, object]:
        # A playlist item is handed the batch lock budget (D-044), which this
        # double has no use for and must still accept.
        seen_child_args.append(args)
        return {
            "markdown_path": str(Path(str(args["output_dir"])) / "hash" / "g1" / "video.md"),
            "transcript_path": str(
                Path(str(args["output_dir"])) / "hash" / "g1" / "transcript.json"
            ),
            "manifest_path": str(Path(str(args["output_dir"])) / "hash" / "_manifest.json"),
            "frames": [],
            "duration_sec": 1.0,
            "frame_count": 0,
            "source_hash": "hash",
            "source_resolved_path": "source.mp4",
            "cached": False,
            "pipeline_version": 1,
            "distill_version": "test",
            "job_id": str(args["job_id"]),
            "summary": "Processed 1.0s video with 0 keyframes",
            "warnings": [],
        }

    monkeypatch.setattr(distill_session, "process_youtube_video", fake_process_youtube_video)

    response = distill_session.process_youtube_playlist(
        {
            "url": url,
            "output_dir": str(tmp_path),
            "job_id": "playlist-job",
        }
    )

    expected_playlist_root = tmp_path / "playlists" / "PLQHpFq3RA7fEJ0z3DABwTPvwre0Vu6OBH"
    assert Path(response["playlist_output_dir"]) == expected_playlist_root
    assert Path(response["playlist_summary_path"]) == expected_playlist_root / "playlist.json"
    assert Path(response["playlist_summary_path"]).exists()
    assert [Path(str(args["output_dir"])) for args in seen_child_args] == [
        expected_playlist_root,
        expected_playlist_root,
    ]
    assert [args["job_id"] for args in seen_child_args] == ["playlist-job-1", "playlist-job-2"]


def test_the_playlist_summary_does_not_write_through_a_symlink(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FAILS FIRST (finding 2-codex, R-16): the last unchecked write in the tree.

    The playlist summary was the one durable write left on a bare `write_text`.
    A link pre-created at `playlist.json` is followed, so the summary is written
    over whatever the link names - and R-16 says there is one symlink refusal in
    Distill, which a write that never asks for it does not have.
    """
    url = "https://www.youtube.com/playlist?list=PLQHpFq3RA7fEJ0z3DABwTPvwre0Vu6OBH"
    monkeypatch.setattr(distill_session, "youtube_playlist_urls", lambda _url, _max, *extra: [])
    output_root = tmp_path / "out"
    output_root.mkdir()
    victim = tmp_path / "user-notes.md"
    victim.write_text("notes the user wrote\n")
    playlist_root = output_root / "playlists" / "PLQHpFq3RA7fEJ0z3DABwTPvwre0Vu6OBH"
    playlist_root.mkdir(parents=True)
    (playlist_root / "playlist.json").symlink_to(victim)

    with pytest.raises(DistillError) as exc:
        distill_session.process_youtube_playlist(
            {"url": url, "output_dir": str(output_root), "job_id": "playlist-job"}
        )

    assert exc.value.code == "E_BAD_OUTPUT_DIR"
    assert victim.read_text() == "notes the user wrote\n"


@pytest.mark.network
def test_youtube_network_smoke_is_skippable() -> None:
    if os.environ.get("DISTILL_RUN_NETWORK_TESTS") != "1":
        pytest.skip("set DISTILL_RUN_NETWORK_TESTS=1 to run YouTube network smoke")
    pytest.fail("network smoke needs an explicit allowed fixture URL before running")
