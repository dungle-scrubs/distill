"""Source resolution and output-root validation for Distill.

SourceResolver coordinates local media inspection, remote acquisition, endpoint
selection, and cache lookup. Identity algorithms live in source_identity;
media inspection lives in media_inspect; acquisition owns the lease and download.
This module owns source resolution and output-root validation.

The cache is consulted before any capability is demanded (R-49). A tool that
exists only to *produce* a **bundle** - yt-dlp to acquire a remote source,
ffprobe to read a duration - is not a tool a run needs in order to *serve* one
that is already published, so resolution derives the **bundle key** from inputs
it already has (the video id in the URL; the local file's own bytes) and asks
the store first. What the reorder leaves alone is **source fingerprint**
derivation: the same fingerprint functions are fed from cache-safe inputs, so
the fingerprint this version computes for a given video id or file is the one it
always computed, and reordering the lookup re-keys nothing.

It does not promise that a **bundle** an earlier Distill wrote is still found.
The **pipeline version** is in the **options hash** and so in every **bundle
key**, so raising it re-keys every bundle deliberately - that is how stale
output stops being served (D-015), and serving a bundle an older pipeline
produced as this version's output would reverse the mechanism.

A miss is where the capability rules apply, unweakened - an absent **required
capability** is still a **fatal error** (ADR-0002).

Acquiring a remote source is staging, validation and promotion, in that order
(R-35). The download lands in a staging directory unique to the run; the media
file it produced is selected deterministically (R-37) and validated as the
expected media; only then is it promoted onto the immutable path with a single
`os.replace`. Nothing writes into the promoted path, and nothing clears it: the
previously promoted media stays readable until a proven replacement takes its
place atomically, so a download that dies mid-transfer costs a retry rather than
the only good copy.

The **acquisition lease** is held for the media file's whole read lifetime, not
only for the download (R-36). Two runs of one video under different options
share a **lock key** and not a **bundle key**, so a lease that ended with the
download would leave the second run free to write over media the first is still
reading. `acquire` therefore hands the lease back to its caller inside an
`AcquiredSource`, and the caller releases it when it is finished reading - see
`pipeline.process_resolved_source`.

Exclusion is the kernel's, via `flock` on a descriptor the lease keeps open for
as long as it is held. A filesystem that cannot take that lock is a filesystem
on which Distill cannot tell one run from two, so acquisition fails closed with
`E_LOCK_UNSUPPORTED` rather than falling back to a weaker scheme.

It does not write final bundle artifacts, own bundle-level locking (that is
keyed by **bundle key** and belongs to the bundle store; the lease here is keyed
by **lock key** and answers only "is another run fetching this source?"), decide
what a **generation** contains, or install anything.
"""

from __future__ import annotations

import logging
import os
import stat
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from . import acquisition, media_inspect, source_identity, x_twitter, youtube
from .artifacts import Provenance, RedactionState, document_carries_a_reading
from .bundle_store import (
    SINGLE_SOURCE_LOCK_WAIT_SEC,
    BundleSnapshot,
    BundleStore,
)
from .errors import DistillError, WarningRecord, errno_name, warning
from .links import RelatedLink, extract_relevant_links
from .local_vision import LocalVisionConfig, LocalVisionProbe
from .options import DistillOptions
from .progress import ProgressReporter
from .redact_secrets import redact_text
from .vision_chain import CandidateKey, ResolvedRun, candidate_keys, is_servable, resolve_chain

LOGGER = logging.getLogger(__name__)

SourcePathKind = Literal["file", "directory", "other", "absent"]
"""What a caller found at a path a user named. See `source_path_kind`.

Four answers and not a boolean, because the two callers want different kinds -
a video is a regular file, a batch is a directory - and neither wants the third
thing a path can be. There is deliberately no "unreadable" member: a path that
could not be asked about is not a kind of answer, it is the absence of one.
"""

SENSITIVE_COMPONENTS = {
    ".ssh",
    ".gnupg",
    ".aws",
    ".config/1password",
    "library/keychains",
}


@dataclass(frozen=True)
class SourceInfo:
    source_type: str
    resolved_path: Path
    duration_sec: float
    source_fingerprint: str
    source_hash: str
    warnings: list[WarningRecord]
    provenance: Provenance | None = None
    remote_source_id: str | None = None
    """The id the remote kind names its media by - a YouTube video id, or an
    X status id. Used for the artifact filename and cache diagnostics, never
    for identity: the **source fingerprint** is the identity, and where each
    kind's id comes from is its client's to say (ADR-0008)."""
    remote_lock_key: str | None = None
    vision_warning: WarningRecord | None = None
    resolved_options: DistillOptions | None = None
    """The options as the **endpoint chain** walk settled them, if it ran.

    <!-- P3-D-015 --> The **bundle key** on this object was derived from these,
    so anything else derived from the run's original options describes a
    different bundle. The **manifest** is the one that matters: built from the
    options a run carries, it would otherwise record whichever endpoint the
    chain listed first while the key names the one that answered.

    `None` for a resolution that never walked a chain - a cached YouTube hit
    read straight from a manifest - where the caller's own options are already
    the right ones.
    """
    related_links: list[RelatedLink] | None = None
    """The **related links** this source's metadata named, as carriers (R-21).

    Carriers and not documents, because every sink they reach - the **render**,
    the **manifest**, the caller's response - is a sink R-20 is stated about,
    and a document handed to one has bypassed the check that a document is all
    it can perform (finding 5). Serializing them is the sink's job.
    """
    # Present only for a source this run acquired. A cache hit reads no media
    # and holds no lease; a local source has nothing to lease.
    acquisition_lease: acquisition.AcquisitionLease | None = None


def _processed_at_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class SourceRequest:
    """One source resolution, with one capture time and one lock-wait budget.

    `lock_wait_sec` is the caller's decision (D-044). Acquisition is where a
    second run of one video meets the first: two runs of the same source share
    a lock key before they contend for a bundle key, so the budget must travel
    with the request. `processed_at` is captured once on that same request and
    passed into provenance construction.
    """

    value: str
    options: DistillOptions
    output_root: Path | None = None
    progress: ProgressReporter | None = None
    lock_wait_sec: float = SINGLE_SOURCE_LOCK_WAIT_SEC
    processed_at: str = field(default_factory=_processed_at_utc)


@dataclass(frozen=True)
class SourceResolution:
    source: SourceInfo
    output_root: Path | None
    progress: ProgressReporter | None = None


def servable_duration(output_root: Path, bundle_key: str, options: DistillOptions) -> float | None:
    """The duration of the **bundle** `bundle_key` names, if it is servable.

    The question a cache lookup asks before it decides a tool need not run, and
    it is `BundleStore.load_active` that answers it for the reason
    `YouTubeSourceProvider.cached` gives: a **manifest** naming a **generation**
    retention deleted is a promise rather than evidence (D-041).

    The duration is what makes this worth asking. A run that serves an **active
    generation** produces nothing and reads no media, so the only thing the
    probe still supplied was a number the manifest already records - and the
    **options hash** contains `max_duration_sec`, so a bundle found under this
    **bundle key** was published by a run that already accepted that duration
    against this cap (R-47). Re-probing to re-decide a settled question is
    exactly the tool a cache hit should not need (R-49).
    """
    snapshot = BundleStore.open(output_root).load_active(bundle_key)
    if snapshot is None or not snapshot_is_servable(snapshot, options):
        return None
    return media_inspect.manifest_duration(snapshot.manifest)


def _probe_endpoint(endpoint: LocalVisionConfig) -> LocalVisionProbe:
    """Whether this **vision endpoint** can serve this run.

    A module-level seam rather than an import at the call site, so a test can
    replace it without a live server and without reaching into
    `local_vision`'s internals. Imported lazily because `local_vision` pulls in
    the vision client, and source resolution is reached by runs that never
    caption a frame.
    """
    from .local_vision import probe_local_vision

    return probe_local_vision(endpoint)


def _chain_for(options: DistillOptions) -> tuple[LocalVisionConfig, ...]:
    """The **endpoint chain** these options name, however they were built.

    A config that names no chain still names an endpoint. `DistillOptions`
    resolved by `configuration` carries the one-entry chain the resolver
    derived, but one constructed directly does not - and treating an empty chain
    as the whole answer would exhaust immediately, re-keying a run that has a
    perfectly good endpoint configured the old way.

    Named once because two questions need it: which endpoint to walk, and which
    **candidate key** a run already holding an answer is on. Those must see the
    same chain or the second would describe a run that never existed.
    """
    return options.local_vision_endpoints or (options.local_vision_config(),)


def candidate_in_hand(options: DistillOptions, source_type: str) -> CandidateKey | None:
    """Which **candidate key** a run carrying these options is already on.

    A `ResolvedRun` is produced by a walk and then discarded: what survives into
    a run is the options the walk settled, which carry the **vision mode** and
    the endpoint but not the *position* in the chain. An operator comparing
    where a run started with where it ended needs that position on both sides,
    so it is recovered here rather than carried - by re-deriving the candidates
    and finding the one whose **options hash** this run's options produce.

    Re-derived rather than matched on the endpoint's address, because address is
    not identity (ADR-0004) and `candidate_keys` is the one place that knows how
    a candidate is built. Matching on the hash asks that one place.

    `None` when no candidate matches, which is not a run this module produced -
    options assembled by hand, or a chain edited since the walk. The caller is
    told rather than given a position that would be a guess.
    """
    opts_hash = options.opts_hash(source_type)
    for candidate in candidate_keys(options, _chain_for(options), source_type):
        if candidate.opts_hash == opts_hash:
            return candidate
    return None


def _resolved_for(
    options: DistillOptions,
    fingerprint: str,
    source_type: str,
    output_root: Path | None,
) -> ResolvedRun:
    """Walk the **endpoint chain** and settle which bundle this run is about.

    <!-- D-033 --> Here rather than in the pipeline, because a candidate key is
    an **options hash** but whether one is *cached* is a question about
    `source_identity.bundle_key(fingerprint, opts_hash)` - and the fingerprint only exists once
    resolution is under way. Resolving earlier would look tidier and could only
    ever probe, never serve a hit, which is the cache-before-network property
    the walk exists to guarantee.

    A caller that named no **output root** has no store to ask, so every
    candidate reads as absent and the walk goes straight to probing.
    """
    return resolve_chain(
        options,
        _chain_for(options),
        source_type,
        cached=lambda opts_hash: (
            None
            if output_root is None
            else servable_interpretation_count(
                output_root, source_identity.bundle_key(fingerprint, opts_hash)
            )
        ),
        probe=_probe_endpoint,
        # The clock that arms `PROBE_CEILING_SEC`. `resolve_chain` enforces its
        # shared ceiling only when a caller supplies one, which is what lets
        # tests about *selection* ignore time - and left production walking with
        # no ceiling at all, so a four-entry chain of unreachable endpoints cost
        # four connect timeouts end to end, which is the multiplication
        # P3-D-020 exists to refuse. Monotonic, because what is being bounded is
        # an elapsed duration and a wall clock corrected mid-walk would either
        # cut it short or never end it.
        now=time.monotonic,
    )


@dataclass(frozen=True)
class ChainRevalidation:
    """A second walk of the **endpoint chain**, and the **bundle key** it names.

    The key travels with the resolution because the two are one answer: an
    `opts_hash` is what the walk settled on and `source_identity.bundle_key(fingerprint,
    opts_hash)` is the bundle it describes, and a caller that derived the second
    half itself would be a second place that knows how a bundle key is built.
    """

    resolution: ResolvedRun
    bundle_key: str


def revalidate_chain(
    options: DistillOptions,
    fingerprint: str,
    source_type: str,
    output_root: Path | None,
) -> ChainRevalidation:
    """Walk the chain again, for a run whose answer has aged under a lock.

    <!-- D-004 --> The walk that settled a run's **bundle key** happens during
    source resolution, before the run has queued for that key. A run that then
    waits out a contended lock arrives at its own work holding an availability
    answer older than the wait, and the memo that answer came from has a life
    measured in the same minutes - so the worst case is an expired answer rather
    than a slightly stale one.

    The whole walk rather than a cheaper re-check, and deliberately so: what is
    being re-asked is which endpoint this run should read with, and that question
    has one answer-shaped procedure. What the re-ask costs is bounded by that
    procedure - Phase 1 scans the candidate keys against the cache before
    anything is asked of the network, and Phase 2 stops at the first endpoint
    that answers - so the ordinary second walk is one probe of the endpoint that
    answered the first time.

    Here rather than in `pipeline.py` because this module owns the walk
    <!-- D-033 -->: the pipeline decides *whether* a run owes one, which is a
    fact about the wait it measured, and asking is still source resolution's to
    perform. A second implementation of the walk would be a second place for the
    key and the options to disagree.
    """
    resolution = _resolved_for(options, fingerprint, source_type, output_root)
    return ChainRevalidation(
        resolution=resolution,
        bundle_key=source_identity.bundle_key(fingerprint, resolution.opts_hash),
    )


def servable_interpretation_count(output_root: Path, bundle_key: str) -> int | None:
    """How many frames of the servable **generation** carry a reading.

    <!-- D-036 --> The question chain resolution asks before treating a
    candidate key as a hit: a `selected` key promises a reader's work is in
    there, so a generation holding none is not the bundle that key describes
    (P3-D-019).

    `None` and zero are different answers. `None` is "no generation" - nothing
    to serve. Zero is "a generation, holding no readings", which is a miss under
    a `selected` key and exactly what a disabled or exhausted bundle is expected
    to hold.

    Answered from the **manifest** alone, which already embeds the frame
    documents. Opening every frame of every candidate would make Phase 1's scan
    cost what it exists to avoid - the same reason `servable_duration` reads a
    recorded duration rather than re-probing the media.
    """
    snapshot = BundleStore.open(output_root).load_active(bundle_key)
    if snapshot is None:
        return None
    return _interpretation_count(snapshot)


def snapshot_is_servable(snapshot: BundleSnapshot, options: DistillOptions) -> bool:
    return is_servable(options.effective_vision_mode, _interpretation_count(snapshot))


def _interpretation_count(snapshot: BundleSnapshot) -> int | None:
    frames = snapshot.manifest.get("frames")
    if not isinstance(frames, list):
        # A manifest another process wrote is input rather than fact, and a
        # missing or malformed `frames` is not evidence of zero readings.
        return None
    # `visual_interpretation`, not `interpretation`: the manifest embeds the
    # *response* shape (`response_frames`), which renames the field on the way
    # out. Reading the document key here silently counted zero for every
    # generation, which made a cache hit with vision on probe anyway - the
    # exact property Gate 2->3 exists to check.
    return sum(
        1
        for frame in frames
        if isinstance(frame, dict)
        and document_carries_a_reading(frame.get("visual_interpretation"))
    )


class LocalSourceProvider:
    """Resolve one local **source**: its path, its fingerprint, its duration.

    The order is the requirement (R-49). A local **source fingerprint** is the
    file's size, mtime and sampled bytes - or every byte, in `content` mode -
    and the **options hash** is the run's options plus the **pipeline version**.
    Neither reads anything ffprobe knows, so the **bundle key** is computable
    with no probe at all, in every cache mode: the enumeration of option
    combinations that genuinely need probed metadata to *find* a bundle is
    empty. What needed the probe was the duration, and a servable bundle already
    records one.

    So the fingerprint is computed first and the cache is asked next; ffprobe is
    run only when this run has to produce a **generation**. It does not decide
    whether that generation gets produced - `BundleStore.begin` re-asks under
    the run lock, and its answer is the one that counts.

    One cost moved, and it is worth naming rather than discovering. The duration
    cap used to fire before the file was hashed; it now fires after. In the
    default `fingerprint` mode that is 576 KiB of reading either way. In
    `content` mode a source over `max_duration_sec` is hashed in full - up to
    the 5 GB `local_fingerprint` refuses past - before `E_DURATION_CAP` is
    raised. There is no ordering that avoids this: the **bundle key** is a
    function of the fingerprint, so the cache cannot be asked before the
    fingerprint exists, and asking the cache first is the requirement.
    """

    def resolve(self, request: SourceRequest) -> SourceInfo:
        path_text = request.value
        options = request.options
        progress = request.progress
        if not path_text:
            raise DistillError("E_BAD_SOURCE", "source", "path is required")
        original = Path(path_text).expanduser()
        if source_path_kind(original) != "file":
            raise DistillError(
                "E_BAD_SOURCE", "source", "local video does not exist", {"path": path_text}
            )
        resolved = original.resolve()
        warnings: list[WarningRecord] = []
        if resolved != original.absolute():
            # The target's name, redacted, and not the absolute path it was
            # found at. A warning is rendered into the archive verbatim, so the
            # path form put the operator's home directory layout - and, when a
            # link pointed at a credential-shaped filename, the credential
            # itself - into a document gate 4->5 exists to keep both out of.
            # Which link resolved where is a fact about this machine; that the
            # source was a link, and what it named, is the diagnosis.
            warnings.append(
                warning(
                    "source",
                    "symlink_resolved",
                    f"source path resolved to {redact_text(resolved.name).text}",
                )
            )
        fingerprint = source_identity.local_fingerprint(resolved, options.cache_mode, progress)
        # <!-- P3-D-015 --> The key comes from the resolution, not from the
        # options the run started with. Those still name whichever endpoint the
        # chain happened to list first, so deriving from them publishes entry
        # 0's key for a run that called entry 1.
        # Named `resolution`, not `resolved`: `resolved` is already the source
        # path in this scope, and shadowing it hands a ResolvedRun to
        # `probe_duration`.
        resolution = _resolved_for(options, fingerprint, "local", request.output_root)
        options = resolution.options
        bundle_key = source_identity.bundle_key(fingerprint, resolution.opts_hash)
        duration = self._served_duration(request, bundle_key, options)
        if duration is None:
            if progress:
                progress.update("duration_probe", status="running")
            duration, probe_warnings = media_inspect.probe_duration(resolved)
            warnings.extend(probe_warnings)
            if progress:
                progress.complete("duration_probe", detail={"duration_sec": duration})
            media_inspect.ensure_duration_allowed(duration, options.max_duration_sec)
        else:
            # The cap is re-applied to the number the manifest gave, not assumed
            # from the **bundle key**. `max_duration_sec` is in the **options
            # hash**, so a manifest under this key was published by a run that
            # accepted its duration - but a manifest is a document another
            # process wrote, and R-23's premise is that its claims are input
            # rather than facts. The probe is what a cache hit does not need;
            # the operator's policy is not.
            media_inspect.ensure_duration_allowed(duration, options.max_duration_sec)
            if progress:
                progress.skip_cached("duration_probe", detail={"source": "cached_manifest"})
        provenance = Provenance(
            title=original.name,
            duration_sec=duration,
            processed_at=request.processed_at,
            redaction=(
                RedactionState.NOT_APPLIED if options.redact_secrets else RedactionState.DISABLED
            ),
        )
        warnings.extend(dict(item) for item in provenance.warnings)
        return SourceInfo(
            source_type="local",
            resolved_path=resolved,
            duration_sec=duration,
            source_fingerprint=fingerprint,
            source_hash=bundle_key,
            warnings=warnings,
            provenance=provenance,
            resolved_options=options,
            vision_warning=resolution.unavailable_warning,
        )

    def _served_duration(
        self, request: SourceRequest, bundle_key: str, options: DistillOptions
    ) -> float | None:
        """The published duration this run may reuse, or `None` to probe.

        `None` for a caller that named no **output root**, because there is no
        store to ask; `None` for `force_reprocess`, because that run is going to
        produce a **generation** whatever is on disk and producing one needs a
        duration read from the media rather than from a manifest it is about to
        replace.
        """
        if request.output_root is None or request.options.force_reprocess:
            return None
        return servable_duration(request.output_root, bundle_key, options)


def resolve_local_source(
    path_text: str,
    options: DistillOptions,
    progress: ProgressReporter | None = None,
    output_root: Path | None = None,
) -> SourceInfo:
    return LocalSourceProvider().resolve(
        SourceRequest(path_text, options, output_root=output_root, progress=progress)
    )


def source_path_kind(path: Path) -> SourcePathKind:
    """What is at a path a *user* named, refusing to guess when it cannot be asked.

    One `stat`, following symlinks, because a symlinked source is a source (the
    resolver warns about it and goes on) - and one, because this is on the run
    path every single-video command takes.

    Here rather than at each caller because both callers say the same thing when
    the answer is "I may not look": `E_SOURCE_UNREADABLE`, stage `source`, the
    path and the symbolic errno. What differs is only which kind each wanted, so
    that is what they compare. The **output root** asks a related question and
    keeps its own answer in `bundle_store._root_directory_exists`: that is a
    directory Distill owns rather than one a user named, its refusal carries a
    different code, and this module already imports that one.

    Three refusals, and only one of them is "not there":

    - the not-there errnos (`ENOENT`, `ENOTDIR`) are `absent`, which is what a
      mistyped path is;
    - a `ValueError` is `absent` too, because a path holding a NUL is one no
      filesystem can hold and names nothing. Both `Path.exists()`
      implementations swallow it deliberately, and a guard replacing `exists()`
      that does not would turn an operator's typo into an internal fault;
    - anything else - `EACCES` above all - is refused, because "does not exist"
      about a directory this process may not search is a claim with nothing
      behind it (D-022). `Path.exists()` cannot make that distinction and does
      not even fail to make it consistently: it answers `False` on Python 3.14,
      where it delegates to `os.path.exists` and swallows every `OSError`, and
      raises `PermissionError` on 3.13.
    """
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return "absent"
    except OSError as exc:
        raise DistillError(
            "E_SOURCE_UNREADABLE",
            "source",
            "source path could not be read",
            {"path": str(path), "errno": errno_name(exc)},
        ) from exc
    if stat.S_ISDIR(info.st_mode):
        return "directory"
    return "file" if stat.S_ISREG(info.st_mode) else "other"


def _default_cache_root() -> Path:
    """`$XDG_CACHE_HOME/distill`, or `~/.cache/distill` when it is unset.

    The bundle store is derived state a cache cleaner may reclaim, so it lives
    where the platform says caches live. Only an absolute `XDG_CACHE_HOME` is
    honoured: a relative one would put the store under the process working
    directory, which is how a cache ends up inside somebody's repository.
    """
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        candidate = Path(xdg_cache_home).expanduser()
        if candidate.is_absolute():
            return candidate / "distill"
    return Path.home() / ".cache" / "distill"


def validate_output_root(output_dir: str | None, *, create: bool = True) -> Path:
    """Accept an output root, or refuse it before anything is written under it.

    `create=False` validates without creating, which is what a read-only caller
    needs: `cache-doctor` reports on a root and must not bring one into
    existence to say it is empty (R-57). Every writing caller takes the default.

    An output root is a place Distill owns: it creates bundles there and prunes
    them there. `$HOME` and the system temp directory are not such places - they
    hold the user's own files and other programs' - so R-15 admits only a
    subdirectory of either. Accepting `$HOME` itself is what gave finding 1 its
    blast radius, since every directory in the home directory then sat inside an
    output root.

    The root is resolved first, so confinement is decided on the real path a
    symlinked argument points at rather than on the name given.

    A value that is not a path *at all* is refused before any of that, as a bad
    option rather than as a bad output directory: the other refusals here are
    policy about a location Distill understood, and this one is an argument it
    could not read. `--args` is a JSON document, so every tool argument arrives
    with a type the operator chose, and `{"output_dir": 5}` reached `Path` as an
    `int` and left as a `TypeError` - an operator's typo diagnosed as an
    internal defect, with the option's name thrown away.
    """
    if output_dir is not None and not isinstance(output_dir, str):
        raise DistillError(
            "E_BAD_OPTIONS",
            "options",
            "output_dir must be a path written as text",
            {"output_dir": repr(output_dir)},
        )
    root = Path(output_dir).expanduser() if output_dir else _default_cache_root()
    root = root.resolve()
    home = Path.home().resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    if root in (home, temp):
        raise DistillError(
            "E_BAD_OUTPUT_DIR",
            "bundle",
            "output_dir must be a subdirectory of $HOME or the system temp "
            "directory, not the directory itself",
            {"output_dir": str(root)},
        )
    if not (root.is_relative_to(home) or root.is_relative_to(temp)):
        raise DistillError(
            "E_BAD_OUTPUT_DIR",
            "bundle",
            "output_dir must be under $HOME or the system temp directory",
            {"output_dir": str(root)},
        )

    sensitive = sensitive_path_match(root)
    if sensitive:
        raise DistillError(
            "E_BAD_OUTPUT_DIR",
            "bundle",
            "output_dir points inside a sensitive path",
            {"output_dir": str(root), "matched": sensitive},
        )
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def sensitive_path_match(
    root: Path,
    *,
    case_sensitive: bool | None = None,
) -> str | None:
    """The sensitive location `root` sits in, or `None`.

    Matching is by whole path components, not by substring: `.sshfs-mounts`
    contains `.ssh` and `my.aws-notes` contains `.aws`, yet neither is the
    directory the rule protects, and refusing them refuses output roots a user
    may legitimately ask for. Multi-component entries such as
    `.config/1password` match as a consecutive run of components.
    """
    if case_sensitive is None:
        case_sensitive = sys.platform != "darwin"
    parts = [part if case_sensitive else part.lower() for part in Path(root).parts]
    for sensitive in sorted(SENSITIVE_COMPONENTS):
        wanted = [
            component if case_sensitive else component.lower() for component in sensitive.split("/")
        ]
        for start in range(len(parts) - len(wanted) + 1):
            if parts[start : start + len(wanted)] == wanted:
                return sensitive
    return None


def _manifest_related_links(
    manifest: Mapping[str, Any], options: DistillOptions
) -> list[RelatedLink] | None:
    """The **related links** a servable **manifest** recorded, as carriers again.

    A cache hit describes a source it did not read, so its links come off disk -
    and they come back as carriers because the run reusing them hands them to
    the same sinks a fresh run does, which are the sinks R-20 is stated about.

    The policy is this run's and never the document's claim about itself, for
    the reason `FrameArtifact.from_document` gives: a manifest is something
    another process wrote, and `redact_secrets` participates in the **options
    hash** and so in the **bundle key**, so a manifest under this bundle key was
    written by a run under this policy.

    An entry that is not a mapping is dropped rather than refused: a link that
    cannot be rebuilt costs that link, not the cache hit.
    """
    recorded = manifest.get("related_links")
    if not isinstance(recorded, list):
        return None
    policy = RedactionState.NOT_APPLIED if options.redact_secrets else RedactionState.DISABLED
    return [
        RelatedLink.from_document(entry, redaction=policy)
        for entry in recorded
        if isinstance(entry, Mapping)
    ]


def _canonical_remote_url(source_type: str, remote_source_id: str) -> str:
    """The canonical URL one remote kind builds for its own id.

    Named once because two places build it - a fresh resolution and a cache
    hit rebuilding **provenance** from a **manifest** - and the second must
    not disagree with the first about what "canonical" means. The X form uses
    `/i/web/status/` because it needs no screen name; every post has an id.
    """
    if source_type == "x":
        return f"https://x.com/i/web/status/{remote_source_id}"
    return f"https://www.youtube.com/watch?v={remote_source_id}"


def _manifest_provenance(
    manifest: Mapping[str, Any],
    options: DistillOptions,
    *,
    duration_sec: float,
    processed_at: str,
    source_type: str,
    video_id: str,
) -> Provenance:
    """Rebuild cached provenance as a carrier under this run's policy."""
    recorded = manifest.get("provenance")
    fields = recorded if isinstance(recorded, Mapping) else {}

    def optional_string(name: str) -> str | None:
        value = fields.get(name)
        return value if isinstance(value, str) else None

    return Provenance(
        title=optional_string("title"),
        channel=optional_string("channel"),
        description=optional_string("description"),
        upload_date=optional_string("upload_date"),
        canonical_url=(
            optional_string("canonical_url") or _canonical_remote_url(source_type, video_id)
        ),
        duration_sec=duration_sec,
        processed_at=optional_string("processed_at") or processed_at,
        redaction=(
            RedactionState.NOT_APPLIED if options.redact_secrets else RedactionState.DISABLED
        ),
    )


class YouTubeSourceProvider:
    def cached(
        self,
        request: SourceRequest,
        metadata: youtube.YouTubeMetadata | None = None,
    ) -> SourceInfo | None:
        """Describe a source from a servable bundle, or `None` if there is none.

        Two ids can name one video: the one written in the URL, and the one
        yt-dlp reports. For an ordinary watch URL carrying an id-shaped value
        they are the same string, which is why the URL's own id is tried first -
        it costs nothing, and a cache hit found that way needs no tool at all
        (R-49). `youtube_fast_path_video_id` decides whether this URL is one of
        those. Otherwise, and whenever the first lookup misses, yt-dlp is asked
        for the canonical id and the lookup repeated, so a bundle keyed by an id
        the URL does not carry is still found, exactly as it was before.

        The **fingerprint** is the same function of the same video id either
        way. Nothing here derives identity a second way; what changed is only
        which cache-safe input it is fed.
        """
        if metadata is not None:
            return self.cached_for_video_id(request, metadata.video_id)
        url_video_id = youtube.youtube_fast_path_video_id(request.value)
        if url_video_id is not None:
            served = self.cached_for_video_id(request, url_video_id)
            if served is not None:
                return served
        # The miss path asks yt-dlp for the canonical id, so it authenticates
        # like the run that produces would.
        return self.cached_for_video_id(
            request,
            youtube.canonical_youtube_id(
                request.value,
                youtube.ytdlp_auth_args(
                    request.options.cookies, request.options.cookies_from_browser
                ),
            ),
        )

    def cached_for_video_id(self, request: SourceRequest, video_id: str) -> SourceInfo | None:
        """The servable **bundle** one video id names, or `None` for a miss.

        The question is "can this download be skipped?", and the only answer
        that justifies skipping it is a **bundle** whose **active generation**
        is on disk (R-04). `BundleStore.load_active` is what proves that, so it
        is asked rather than the manifest file being read directly: a manifest
        naming a generation retention deleted is a promise, not evidence, and
        reusing the media path it records would resolve a source for a bundle
        nobody can serve (D-041).

        The duration the manifest records is then put through the same cap the
        local hit applies, for the reason `LocalSourceProvider.resolve` gives:
        `max_duration_sec` is in the **options hash**, so a bundle under this
        **bundle key** was published by a run that accepted its duration - but
        a manifest is a document another process wrote, and R-23's premise is
        that its claims are input rather than facts. Skipping the probe is what
        a cache hit is entitled to; skipping the operator's policy is not, and
        one policy cannot answer differently by kind of **source**.
        """
        if request.output_root is None:
            raise DistillError("E_BAD_OUTPUT_DIR", "youtube", "output_root is required")
        fingerprint = source_identity.youtube_fingerprint(video_id)
        # <!-- P3-D-011 --> The cache question is asked about the key the walk
        # settles on, which may be a less-preferred entry's or the exhausted
        # one - a bundle already on disk is servable whichever endpoint made
        # it, and asking only about entry 0's key would re-download a video
        # whose reading is already here.
        resolution = _resolved_for(request.options, fingerprint, "youtube", request.output_root)
        sh = source_identity.bundle_key(fingerprint, resolution.opts_hash)
        snapshot = BundleStore.open(request.output_root).load_active(sh)
        if snapshot is None or not snapshot_is_servable(snapshot, resolution.options):
            return None
        manifest = snapshot.manifest
        duration = media_inspect.manifest_duration(manifest)
        resolved_path = manifest.get("source_resolved_path")
        if duration is None or not isinstance(resolved_path, str):
            return None
        media_inspect.ensure_duration_allowed(duration, request.options.max_duration_sec)
        return SourceInfo(
            source_type="youtube",
            resolved_path=Path(resolved_path),
            duration_sec=duration,
            source_fingerprint=fingerprint,
            source_hash=sh,
            resolved_options=resolution.options,
            warnings=[],
            provenance=_manifest_provenance(
                manifest,
                request.options,
                duration_sec=duration,
                processed_at=request.processed_at,
                source_type="youtube",
                video_id=video_id,
            ),
            remote_source_id=video_id,
            remote_lock_key=source_identity.youtube_lock_key(video_id),
            related_links=_manifest_related_links(manifest, request.options),
        )

    def resolve(
        self,
        request: SourceRequest,
        downloader: acquisition.RemoteDownloaderProtocol | None = None,
        metadata: youtube.YouTubeMetadata | None = None,
    ) -> SourceInfo:
        if request.output_root is None:
            raise DistillError("E_BAD_OUTPUT_DIR", "youtube", "output_root is required")
        options = request.options
        output_root = request.output_root
        progress = request.progress
        if progress:
            progress.update("youtube_download", status="running", detail={"step": "disk_precheck"})
        acquisition.check_disk_floor(output_root)
        if progress:
            progress.update("youtube_download", status="running", detail={"step": "resolve_id"})
        metadata = metadata or youtube.youtube_metadata(
            request.value,
            youtube.ytdlp_auth_args(options.cookies, options.cookies_from_browser),
        )
        video_id = metadata.video_id
        lock_key = source_identity.youtube_lock_key(video_id)
        fingerprint = source_identity.youtube_fingerprint(video_id)
        # <!-- P3-D-015 --> The key names the endpoint the walk selected, not
        # whichever one the chain listed first. `resolution`, not `resolved` or
        # `source`, because both already mean something else here.
        resolution = _resolved_for(options, fingerprint, "youtube", output_root)
        options = resolution.options
        source = source_identity.bundle_key(fingerprint, resolution.opts_hash)
        downloader = downloader or acquisition.YtDlpDownloader(
            output_root,
            download_args=youtube.ytdlp_auth_args(options.cookies, options.cookies_from_browser),
            lock_wait_sec=request.lock_wait_sec,
        )
        acquired = downloader.acquire(request.value, lock_key, progress)
        # Everything from here reads the acquired media, so every failure has to
        # release the lease rather than strand it until the staleness window
        # expires. The success path deliberately does not: the caller reads the
        # media next and releases the lease when it is finished (R-36).
        try:
            warnings = [*metadata.warnings, *acquired.warnings]
            if progress:
                progress.update("duration_probe", status="running")
            duration, probe_warnings = media_inspect.probe_duration(acquired.path)
            warnings.extend(probe_warnings)
            if progress:
                progress.complete("duration_probe", detail={"duration_sec": duration})
            media_inspect.ensure_duration_allowed(duration, options.max_duration_sec)
            if progress:
                progress.update(
                    "youtube_download", status="running", detail={"step": "disk_postcheck"}
                )
            acquisition.check_disk_floor(output_root)
            if progress:
                progress.complete(
                    "youtube_download",
                    detail={"path": str(acquired.path.resolve()), "step": "complete"},
                )
            related_links = extract_relevant_links(
                metadata.description,
                source="youtube_description",
                redact=options.redact_secrets,
            )
            # Construction is where the **redaction** policy runs over a link's
            # label and destination, so the **warnings** it raises there are
            # this run's: a confusable-obfuscated key it had to normalize, a
            # label it truncated. They travel with the source's other warnings
            # rather than inside the link, which is bundle content and not a
            # place a **degradation** can be counted (finding 7).
            warnings.extend(dict(item) for link in related_links for item in link.warnings)
            provenance = Provenance(
                title=metadata.title,
                channel=metadata.channel,
                description=youtube._first_description_paragraph(metadata.description) or None,
                upload_date=metadata.upload_date,
                canonical_url=_canonical_remote_url("youtube", video_id),
                duration_sec=duration,
                processed_at=request.processed_at,
                redaction=(
                    RedactionState.NOT_APPLIED
                    if options.redact_secrets
                    else RedactionState.DISABLED
                ),
            )
            warnings.extend(dict(item) for item in provenance.warnings)
        except BaseException:
            acquired.lease.release()
            raise
        return SourceInfo(
            source_type="youtube",
            resolved_path=acquired.path.resolve(),
            duration_sec=duration,
            source_fingerprint=fingerprint,
            source_hash=source,
            warnings=warnings,
            provenance=provenance,
            resolved_options=options,
            vision_warning=resolution.unavailable_warning,
            remote_source_id=video_id,
            remote_lock_key=lock_key,
            related_links=related_links,
            acquisition_lease=acquired.lease,
        )


class XSourceProvider:
    """Resolve one X **source**: a post's first video, keyed by the URL's id.

    The shape mirrors `YouTubeSourceProvider` - cache before acquisition, the
    chain walk settles the **bundle key**, the downloader stages and promotes -
    but the identity rule is the one ADR-0008 records: the **source
    fingerprint** hashes the status id the URL carries, and the id yt-dlp's
    metadata reports is never read. That is what keeps a cache hit free of
    yt-dlp, and it is why there is no canonical-id second lookup the way the
    YouTube provider has: the URL id is the published id by construction.
    """

    def cached_for_status_id(self, request: SourceRequest, status_id: str) -> SourceInfo | None:
        """The servable **bundle** one status id names, or `None` for a miss.

        The same question `YouTubeSourceProvider.cached_for_video_id` asks, and
        it is answered from the store's `load_active` for the same reason: a
        **manifest** naming a retention-deleted **generation** is a promise, not
        evidence. The duration cap applies here on the same terms - one policy
        cannot answer differently by kind of **source**.
        """
        if request.output_root is None:
            raise DistillError("E_BAD_OUTPUT_DIR", "x", "output_root is required")
        fingerprint = source_identity.x_status_fingerprint(status_id)
        resolution = _resolved_for(request.options, fingerprint, "x", request.output_root)
        sh = source_identity.bundle_key(fingerprint, resolution.opts_hash)
        snapshot = BundleStore.open(request.output_root).load_active(sh)
        if snapshot is None or not snapshot_is_servable(snapshot, resolution.options):
            return None
        manifest = snapshot.manifest
        duration = media_inspect.manifest_duration(manifest)
        resolved_path = manifest.get("source_resolved_path")
        if duration is None or not isinstance(resolved_path, str):
            return None
        media_inspect.ensure_duration_allowed(duration, request.options.max_duration_sec)
        return SourceInfo(
            source_type="x",
            resolved_path=Path(resolved_path),
            duration_sec=duration,
            source_fingerprint=fingerprint,
            source_hash=sh,
            resolved_options=resolution.options,
            warnings=[],
            provenance=_manifest_provenance(
                manifest,
                request.options,
                duration_sec=duration,
                processed_at=request.processed_at,
                source_type="x",
                video_id=status_id,
            ),
            remote_source_id=status_id,
            remote_lock_key=source_identity.x_status_lock_key(status_id),
            related_links=_manifest_related_links(manifest, request.options),
        )

    def resolve(
        self,
        request: SourceRequest,
        downloader: acquisition.RemoteDownloaderProtocol | None = None,
        metadata: x_twitter.XMetadata | None = None,
    ) -> SourceInfo:
        if request.output_root is None:
            raise DistillError("E_BAD_OUTPUT_DIR", "x", "output_root is required")
        options = request.options
        output_root = request.output_root
        progress = request.progress
        if progress:
            progress.update("x_download", status="running", detail={"step": "disk_precheck"})
        acquisition.check_disk_floor(output_root, stage="x")
        status_id = x_twitter.parse_x_status_id(request.value)
        metadata = metadata or x_twitter.x_metadata(
            request.value,
            youtube.ytdlp_auth_args(options.cookies, options.cookies_from_browser),
        )
        lock_key = source_identity.x_status_lock_key(status_id)
        fingerprint = source_identity.x_status_fingerprint(status_id)
        resolution = _resolved_for(options, fingerprint, "x", output_root)
        options = resolution.options
        source = source_identity.bundle_key(fingerprint, resolution.opts_hash)
        downloader = downloader or acquisition.YtDlpDownloader(
            output_root,
            stage="x",
            label="X",
            download_args=(
                *youtube.ytdlp_auth_args(options.cookies, options.cookies_from_browser),
                *x_twitter.PLAYLIST_ITEMS_FIRST,
            ),
            lock_wait_sec=request.lock_wait_sec,
        )
        acquired = downloader.acquire(request.value, lock_key, progress)
        # Everything from here reads the acquired media, so every failure has
        # to release the lease rather than strand it until the staleness window
        # expires - the same discipline the YouTube provider states (R-36).
        try:
            warnings = [*metadata.warnings, *acquired.warnings]
            if progress:
                progress.update("duration_probe", status="running")
            duration, probe_warnings = media_inspect.probe_duration(acquired.path)
            warnings.extend(probe_warnings)
            if progress:
                progress.complete("duration_probe", detail={"duration_sec": duration})
            media_inspect.ensure_duration_allowed(duration, options.max_duration_sec)
            if progress:
                progress.update("x_download", status="running", detail={"step": "disk_postcheck"})
            acquisition.check_disk_floor(output_root, stage="x")
            if progress:
                progress.complete(
                    "x_download",
                    detail={"path": str(acquired.path.resolve()), "step": "complete"},
                )
            related_links = extract_relevant_links(
                metadata.description,
                source="x_post_text",
                redact=options.redact_secrets,
            )
            warnings.extend(dict(item) for link in related_links for item in link.warnings)
            provenance = Provenance(
                title=metadata.title,
                channel=metadata.uploader,
                description=youtube._first_description_paragraph(metadata.description) or None,
                upload_date=metadata.upload_date,
                canonical_url=_canonical_remote_url("x", status_id),
                duration_sec=duration,
                processed_at=request.processed_at,
                redaction=(
                    RedactionState.NOT_APPLIED
                    if options.redact_secrets
                    else RedactionState.DISABLED
                ),
            )
            warnings.extend(dict(item) for item in provenance.warnings)
        except BaseException:
            acquired.lease.release()
            raise
        return SourceInfo(
            source_type="x",
            resolved_path=acquired.path.resolve(),
            duration_sec=duration,
            source_fingerprint=fingerprint,
            source_hash=source,
            warnings=warnings,
            provenance=provenance,
            resolved_options=options,
            vision_warning=resolution.unavailable_warning,
            remote_source_id=status_id,
            remote_lock_key=lock_key,
            related_links=related_links,
            acquisition_lease=acquired.lease,
        )


class SourceResolver:
    def __init__(
        self,
        local: LocalSourceProvider | None = None,
        youtube: YouTubeSourceProvider | None = None,
        x: XSourceProvider | None = None,
    ) -> None:
        self.local = local or LocalSourceProvider()
        self.youtube = youtube or YouTubeSourceProvider()
        self.x = x or XSourceProvider()

    def local_source(
        self,
        path_text: str,
        options: DistillOptions,
        progress: ProgressReporter | None = None,
        output_root: Path | None = None,
    ) -> SourceInfo:
        return self.local.resolve(
            SourceRequest(path_text, options, output_root=output_root, progress=progress)
        )

    def cached_youtube_source(
        self,
        url: str,
        options: DistillOptions,
        output_root: Path,
        metadata: youtube.YouTubeMetadata | None = None,
    ) -> SourceInfo | None:
        return self.youtube.cached(
            SourceRequest(url, options, output_root=output_root),
            metadata=metadata,
        )

    def youtube_source(
        self,
        url: str,
        options: DistillOptions,
        output_root: Path,
        downloader: acquisition.RemoteDownloaderProtocol | None = None,
        progress: ProgressReporter | None = None,
        metadata: youtube.YouTubeMetadata | None = None,
        lock_wait_sec: float = SINGLE_SOURCE_LOCK_WAIT_SEC,
    ) -> SourceInfo:
        return self.youtube.resolve(
            SourceRequest(
                url,
                options,
                output_root=output_root,
                progress=progress,
                lock_wait_sec=lock_wait_sec,
            ),
            downloader=downloader,
            metadata=metadata,
        )

    def x_source(
        self,
        url: str,
        options: DistillOptions,
        output_root: Path,
        downloader: acquisition.RemoteDownloaderProtocol | None = None,
        progress: ProgressReporter | None = None,
        metadata: x_twitter.XMetadata | None = None,
        lock_wait_sec: float = SINGLE_SOURCE_LOCK_WAIT_SEC,
    ) -> SourceInfo:
        return self.x.resolve(
            SourceRequest(
                url,
                options,
                output_root=output_root,
                progress=progress,
                lock_wait_sec=lock_wait_sec,
            ),
            downloader=downloader,
            metadata=metadata,
        )

    def resolve(
        self,
        source_type: str,
        value: str,
        options: DistillOptions,
        *,
        progress: ProgressReporter | None = None,
        downloader: acquisition.RemoteDownloaderProtocol | None = None,
        lock_wait_sec: float = SINGLE_SOURCE_LOCK_WAIT_SEC,
    ) -> SourceResolution:
        if source_type == "local":
            # The root is validated here, not only in the pipeline, because the
            # local resolution now asks the store whether a **bundle** for this
            # source is already servable - and it cannot ask without knowing
            # which store. It is the same path the caller validated, under the
            # same policy, so nothing new is created or accepted (R-15).
            local_root = validate_output_root(options.output_dir)
            return SourceResolution(
                self.local_source(value, options, progress=progress, output_root=local_root),
                output_root=local_root,
                progress=progress,
            )
        if source_type == "x":
            root = validate_output_root(options.output_dir)
            url = x_twitter.normalize_x_url(value)
            # Refuses non-X hosts, non-post paths and /video suffixes before
            # yt-dlp runs. Unlike YouTube's parse, what it returns is the id
            # the run publishes under: the extractor matches the same digits,
            # so the fast path needs no narrower rule to stay sound (ADR-0008).
            status_id = x_twitter.parse_x_status_id(url)
            request = SourceRequest(
                url,
                options,
                output_root=root,
                progress=progress,
                lock_wait_sec=lock_wait_sec,
            )
            # The cache before the capability (R-49, finding 22), and for this
            # kind the fast path is unconditional: the URL's id is the id a run
            # would publish under whenever the URL parsed at all, so a hit
            # found this way serves without yt-dlp being installed.
            served = self._served_x_from_cache(request, status_id)
            if served is not None:
                return served
            return SourceResolution(
                self.x.resolve(
                    request,
                    downloader=downloader,
                    metadata=x_twitter.x_metadata(
                        url,
                        youtube.ytdlp_auth_args(
                            request.options.cookies, request.options.cookies_from_browser
                        ),
                    ),
                ),
                output_root=root,
                progress=progress,
            )
        if source_type != "youtube":
            raise DistillError(
                "E_BAD_SOURCE",
                "source",
                "source_type must be 'local', 'youtube' or 'x'",
                {"source_type": source_type},
            )

        root = validate_output_root(options.output_dir)
        url = youtube.normalize_youtube_url(value)
        # Rejects non-YouTube hosts (and option-injection values) before yt-dlp
        # runs. What it returns is the value written in the URL, which is not on
        # its own enough to key a **bundle** by - `youtube_fast_path_video_id`
        # decides that below.
        youtube.parse_youtube_url(url)
        request = SourceRequest(
            url,
            options,
            output_root=root,
            progress=progress,
            lock_wait_sec=lock_wait_sec,
        )

        # The cache before the capability (R-49, finding 22). yt-dlp exists to
        # acquire a **source**; a run that serves an **active generation**
        # acquires nothing, so demanding the tool first told a user their run
        # could not proceed over a bundle already on disk.
        #
        # Only where the URL's id is the id this run would publish under, which
        # `youtube_fast_path_video_id` decides. A URL that names a playlist as
        # well as a video, or carries a value yt-dlp's extractor would not match
        # whole, is resolved the way it always was.
        fast_path_video_id = youtube.youtube_fast_path_video_id(url)
        if fast_path_video_id is not None:
            served = self._served_from_cache(request, fast_path_video_id)
            if served is not None:
                return served
        metadata = youtube.youtube_metadata(
            url, youtube.ytdlp_auth_args(options.cookies, options.cookies_from_browser)
        )
        # The resolved id is what the cache was always asked about, before the
        # reorder put a lookup in front of it. It is skipped only when the fast
        # path already asked this exact question and missed - so a URL the fast
        # path declined is looked up here, which is the behavior that predates
        # the reorder rather than a second chance added by it.
        if metadata.video_id != fast_path_video_id:
            served = self._served_from_cache(request, metadata.video_id)
            if served is not None:
                return served
        return SourceResolution(
            self.youtube.resolve(
                request,
                downloader=downloader,
                metadata=metadata,
            ),
            output_root=root,
            progress=progress,
        )

    def _served_from_cache(self, request: SourceRequest, video_id: str) -> SourceResolution | None:
        """This run's resolution if `video_id` names a servable bundle, else `None`.

        `force_reprocess` never consults the cache: that run is going to produce
        a **generation** whatever is on disk, so a hit would only let it skip
        the acquisition it is about to need.
        """
        if request.options.force_reprocess:
            return None
        cached = self.youtube.cached_for_video_id(request, video_id)
        if cached is None:
            return None
        if request.progress:
            request.progress.skip_cached(
                "youtube_download",
                detail={"source": "cached_manifest", "video_id": cached.remote_source_id},
            )
        return SourceResolution(cached, output_root=request.output_root, progress=request.progress)

    def _served_x_from_cache(
        self, request: SourceRequest, status_id: str
    ) -> SourceResolution | None:
        """The X twin of `_served_from_cache`, under the same force rule."""
        if request.options.force_reprocess:
            return None
        cached = self.x.cached_for_status_id(request, status_id)
        if cached is None:
            return None
        if request.progress:
            request.progress.skip_cached(
                "x_download",
                detail={"source": "cached_manifest", "status_id": cached.remote_source_id},
            )
        return SourceResolution(cached, output_root=request.output_root, progress=request.progress)


def cached_youtube_source(
    url: str,
    options: DistillOptions,
    output_root: Path,
) -> SourceInfo | None:
    return SourceResolver().cached_youtube_source(url, options, output_root)


def youtube_source_info(
    url: str,
    options: DistillOptions,
    output_root: Path,
    downloader: acquisition.RemoteDownloaderProtocol | None = None,
    progress: ProgressReporter | None = None,
) -> SourceInfo:
    return SourceResolver().youtube_source(url, options, output_root, downloader, progress)


def resolve_source_for_processing(
    source_type: str,
    value: str,
    options: DistillOptions,
    *,
    progress: ProgressReporter | None = None,
    downloader: acquisition.RemoteDownloaderProtocol | None = None,
    lock_wait_sec: float = SINGLE_SOURCE_LOCK_WAIT_SEC,
) -> SourceResolution:
    """Resolve one **source** for a run, on that run's wait budget (D-044).

    `lock_wait_sec` is the caller's, and it belongs here rather than at the
    downloader because acquisition is the *first* lock a run meets: two runs of
    one video contend for a **lock key** before either reaches a **bundle key**,
    so a budget that stops short of this function is a budget the case it was
    written for never reaches (finding 4-opus).
    """
    return SourceResolver().resolve(
        source_type,
        value,
        options,
        progress=progress,
        downloader=downloader,
        lock_wait_sec=lock_wait_sec,
    )
