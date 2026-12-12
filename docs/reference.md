# Distill reference

This page holds the reference content for a Distill run: how sources become
bundles, how configuration layers, every command the CLI exposes, and what
runs against a local vision server.

Return to the [project README](../README.md).

## System dependencies

The subsections below describe the external programs and servers Distill
relies on, how to recognize the runtime a run expects, and what an absent
piece costs.

### Several vision endpoints

`endpoints` lists the vision endpoints a run may use, in preference order.
It goes inside `local_vision` in `distill.json`, or at the root of
`distill.local-vision.json`. For the latter file:

```json
{
  "endpoints": [
    { "model": "gemini-3.6-flash", "base_url": "https://...", "api_key_env": "MY_KEY",
      "allow_remote_endpoint": true },
    { "model": "mlx-community/Qwen3-VL-8B-Instruct-8bit", "base_url": "http://127.0.0.1:8000/v1" }
  ]
}
```

A run uses one of them. Order is preference, not fallback in the degradation
sense. Moving from a cloud endpoint to a local one produces a full reading
from a different reader, and only losing every endpoint is degradation.

At most four entries, and no two may share a model *and* remoteness. Such
entries derive the same **bundle key**, so there would be nothing left to
tell their bundles apart. Each entry is read from a fresh default, so entry
2 never inherits entry 1's credential or its remote opt-in.

An entry may carry `"forwards_off_machine": true`
([ADR-0009](adr/0009-a-forwards-off-machine-declaration-marks-the-run-non-local.md)):
the operator's statement that this endpoint - loopback or not - relays
keyframes and surrounding transcript text off the machine, which is what a
proxy in front of a hosted model does and what no address can show. The
declaration is per entry and re-keys the bundle for it, like remoteness;
it changes no transport rule and needs no `allow_remote_endpoint`.

The cache is asked before any endpoint is. If a bundle for any of the keys
the chain could publish under is already on disk, it is served and no
endpoint is contacted at all, including when the cached bundle came from a
less-preferred entry. An offline machine serves what it already has.

If all endpoints are unavailable, Distill can reuse the resulting
OCR-only bundle on a later run without probing again. Once a reader
is available, `--force-reprocess` skips the cache and repeats media work.
If a selected reader produced no readings, an ordinary retry can try it
again. Set the vision timeout once for the chain. It applies to probes and
frame requests for every entry, overriding any entry-level timeout.
With one configured endpoint, a model-only override keeps its address.

Configuring `endpoints` alongside a top-level `model` or `base_url` is
refused. That picks an endpoint in two ways at once, and no rule for
choosing a winner would be anything but a guess.

One-time reprocess. Which endpoint produced a reading is part of a bundle's
identity, so upgrading to a version that resolves a chain re-keys existing
bundles and the first run afterwards rebuilds them. Adding a fallback that
never gets used does *not* re-key anything. Three chains selecting the same
endpoint produce byte-identical bundles.

`distill local-vision-diagnostics` reports every entry: its outcome, the env
var its credential comes from, and whether that variable is set (never the
value).

### External tool dependencies

Install system tools with your platform's package manager. The `yt-dlp`
Python dependency installs its executable in Distill's environment during
installation. Distill invokes it through `PATH`. Pip exposes dependency
executables alongside the main command. With uv, use
`uv tool install --with 'av<19' --with-executables-from yt-dlp dungle-scrubs-distill`
to expose both commands and keep Whisper's decoder compatible. With pip, use
`pip install 'av<19' dungle-scrubs-distill`. PyAV 19 removed the
`metadata_errors` argument still used by Whisper. A source checkout needs
`uv run distill` for its
environment to be active. Distill installs no tools at runtime:

| Tool | Capability | Class | Install |
| --- | --- | --- | --- |
| `ffmpeg` | audio extraction and keyframe extraction | required | your platform's package manager |
| `ffprobe` | source duration probing | required | ships with `ffmpeg` |
| `yt-dlp` | YouTube and X source acquisition and metadata | required | installed with Distill; available under `uv run` |
| `tesseract` | image-text extraction from keyframes | optional | your platform's package manager |
| `rapid-mlx[vision]` | local vision server (see below) | optional | `pip install 'rapid-mlx[vision]'` |

The class decides what an absent tool costs. An **optional** one degrades:
the run records a warning naming what is missing and continues, so no vision
server means OCR-only captions and no tesseract means vision-only captions.
A **required** one is fatal. A run that has to *produce* a **generation**
stops immediately, naming the tool and what its absence costs, rather than
doing the work and producing a bundle with nothing in it.

Both classes are about a run that does the work. A run that hits the cache
does none of it: it serves the **generation** already on disk, so a cached
local bundle is servable with `ffprobe` absent, a cached YouTube bundle with
`yt-dlp` absent as long as the video id can be read from the URL itself,
and a cached X bundle with `yt-dlp` absent for every post URL that parses. A
YouTube URL that also points to a playlist, or whose id is not exactly
eleven id characters, or that references more than one video, has to be
resolved by `yt-dlp` before its **bundle key** is known, so a run of one
needs the tool whether or not the bundle is already there. Per tool, an
absence costs:

| Tool | Class | What its absence costs |
| --- | --- | --- |
| `ffmpeg` | required | no audio can be extracted and no keyframe can be captured, which leaves a generation with neither a transcript nor frame artifacts and no usable bundle to publish |
| `ffprobe` | required | the source's duration cannot be read, so keyframe timestamps and the duration cap have nothing to work from and the run ends before any stage produces output |
| `yt-dlp` | required | the source cannot be acquired at all, so a YouTube or X run has nothing to process |
| `tesseract` | optional | keyframes contribute no extracted text, so interpretations cannot be corroborated and grounding falls back to the vision model alone; the transcript, keyframes and render are unaffected |

Distill never installs any of them. An absent optional tool is a warning,
not a package manager Distill runs on your behalf. `src/distill/capabilities.py`
holds both tables above as a single classification, and the test suite
fails if those tables and that classification disagree. The vision server
is not a tool Distill runs, so it is described here only; a run without it
degrades the same way, on the strength of the local-vision tests rather
than that table.

## Output layout

Distill writes two different things, with two different lifetimes.

The **bundle** is derived state: generations, keyframes, manifests, locks.
It is disposable, and everything in it can be rebuilt from the source. By
default the bundle output root is `~/.cache/distill`, or
`$XDG_CACHE_HOME/distill` when that variable is set to an absolute path.
Override it with `--output-dir`, `DISTILL_OUTPUT_DIR`, or `output_dir` in a
config file (see [Configuration](#configuration)).

The **artifact** is the deliverable: one self-contained markdown file per
source, carrying the whole account and no machine-local path. It is *not*
put in the cache, because a deliverable a cache cleaner may delete is not a
deliverable. By default it lands in the project you are standing in -
`<git work tree root>/.distill/<entry>.md` - so a run inside a repository
leaves its output where the work is. Resolution, highest precedence first:
`--artifact-dir`, `DISTILL_ARTIFACT_DIR`, `artifact_dir` in the config file,
the nearest existing `.distill` directory between the working directory
and the Git work tree root, `.distill` at that root, and finally
`$XDG_DATA_HOME/distill/artifacts` outside any repository. The run's JSON
result records it as `artifact_path`.

If delivery fails, the command reports `E_ARTIFACT_WRITE` with a nonzero
CLI exit status. Its details identify the saved `bundle_key` and
`generation`, set `bundle_saved` to true, and leave `artifact_path` null.
The bundle remains readable. Correct the artifact destination and retry:
an available cache hit retries delivery without running the media stages.
Call-tool and job status report failure too. A batch records the item as
failed and follows its existing `continue_on_error` setting.

Distill never edits your `.gitignore`. Whether `.distill/` is committed is
your decision.

A run that does the work publishes one **generation** into the
**bundle** that its **bundle key** matches; a run that hits the cache
publishes nothing and serves the generation already there:

```
~/.cache/distill/
├── _jobs/                   # job status records
├── _locks/                  # one lock per bundle key, held for a run
├── _youtube_locks/          # one lock per source being acquired (YouTube runs)
├── _youtube_sources/        # downloaded media (YouTube runs)
└── <bundle key>/            # one bundle
    ├── _owner.json          # bundle marker: this directory is Distill's
    ├── _manifest.json       # names the active generation
    ├── g1/                  # an older generation, kept until pruned
    └── g2/                  # the active generation
        ├── video.md         # the render
        ├── transcript.json
        └── frames/          # keyframe images
```

Read the generation `_manifest.json` records as `active_generation`; the
others are older renderings kept until pruned, and a directory carrying no
marker is not a bundle and is never pruned. `_manifest.json` also carries
the run's warnings, folded so that one record with an `occurrences` count
stands for repeated events, alongside `warning_count`, which counts the
events rather than the records.

An output root must be a subdirectory of `$HOME` or of the system temp
directory, but not the directory itself, and Distill refuses one inside a
sensitive path such as `~/.ssh` or `~/.aws`. Configuration and output roots
are separate settings. Configuring one does not configure the other.

### How a source is matched to its bundle

A **bundle key** combines a **source fingerprint** (which source this is)
with an **options hash** (how it will be processed), so changing an option
that can change output produces a different bundle rather than overwriting
one. The pipeline version participates in the options hash, so a release
that changes what the pipeline produces re-keys every bundle instead of
serving stale output.

A YouTube source is fingerprinted by its video id. For a local file, the
default `fingerprint` cache mode samples: it hashes the file's size, its
mtime in nanoseconds, and 64 KiB read at each of nine anchors, which are
the head, the tail, and seven evenly spread interior offsets. This bounds
a cache lookup at 576 KiB of reading regardless of how large the source
is. The anchors are a function of the size alone, so they are
deterministic and public; a file too small to span them reports fewer,
because coinciding offsets collapse into one.

This is a sampled fingerprint, not a full content hash. Distinct files with
the same size, mtime, and sampled bytes receive the same fingerprint even
when bytes outside the anchors differ. Anyone who can write both files can
construct such a pair. With matching processing options, the files share a
bundle key, so one source can be served the other's bundle.

Where sources are untrusted or adversarial, ask for the `content` cache
mode, which hashes every byte rather than sampling. It refuses files over 5 GB, because reading one is not a
cost a cache lookup may impose. It has no CLI flag. It is a tool argument:

```bash
distill call-tool process_local_video \
  --args '{"path": "./demo.mp4", "cache_mode": "content"}'
```

## Configuration

Configuration is read from one directory. An absolute `DISTILL_CONFIG_DIR`
is authoritative even when the directory does not exist; in that case there
is no config file and no lower directory is consulted. Without an absolute
explicit override, `$XDG_CONFIG_HOME/distill`, then `~/.config/distill`,
then `~/.distill` are considered. The first existing directory is read and
the rest are not. Relative `DISTILL_CONFIG_DIR` and `XDG_CONFIG_HOME`
values are ignored so configuration never depends on the process working
directory.

`distill.json` in that directory configures a run. Recognized top-level
keys come from the same option table used by processing tools. `job_id` is
excluded because it identifies one invocation. `cache_mode` is the
exception to the CLI flag surface: it is configurable here and remains a
tool argument accepted through `call-tool --args`. The nested
`local_vision` object, and `distill.local-vision.json` beside it,
configure the vision client:

```json
{
  "output_dir": "~/media/distill",
  "max_keyframes": 40,
  "local_vision": { "model": "mlx-community/Qwen3-VL-8B-Instruct-8bit" }
}
```

A `distill.json` that cannot be parsed, cannot be read, or does not hold a
JSON object ends the command with `E_BAD_OPTIONS` naming the file and what
was wrong with it. It is not treated as an empty file. A run that quietly
fell back to the defaults for every option you meant to set would produce
a bundle you did not ask for. Unknown top-level keys are refused for the
same reason. A file that is not there at all is the ordinary case and
configures nothing.

General values use the same option table and numeric domains regardless
of source, but the outer refusal surface can differ. For example,
`--max-keyframes 2.5` is rejected by argparse with a usage message, while
`"max_keyframes": 2.5` in `distill.json` reaches the option table and is
refused as `E_BAD_OPTIONS` naming the file.

`distill.local-vision.json` and the nested `local_vision` object keep
their own forgiving reader. A malformed file or unusable timeout falls
back to defaults, which can cost captions without ending the run. Endpoint
policy is different. A forbidden scheme or host is a fatal `E_BAD_OPTIONS`,
because silently ignoring a configured endpoint would hide that the
operator's configuration was not used.

A value can come from four places, and the first of these that sets it
wins: the command line, then the environment, then the config file, then
Distill's own defaults. `DISTILL_OUTPUT_DIR` and `DISTILL_ARTIFACT_DIR`
are the two option values the environment controls, and they answer two
properties of the machine rather than of the processing being asked for:
where bundles are kept, and where the rendered markdown lands. The other
`DISTILL_*` variables (`DISTILL_TRACEBACK`, `DISTILL_LOCAL_VISION_DEBUG`,
`DISTILL_EFFECTIVE_TIMEOUT_MS`, `DISTILL_ENABLE_LONG_TIMEOUT_PROBE`) steer
diagnosis and are not options: none of them changes what a run produces.

## Commands

`distill` exposes the following subcommands. All print JSON to stdout on
success; every fatal error prints a JSON error object to stderr carrying
its `code`, `stage`, `message` and `details`, and exits with code 2, with
nothing on stdout. An argument the parser rejects is argparse's usage
message, also exit 2. Set `DISTILL_TRACEBACK=1` to have an unexpected
failure re-raised with its Python traceback instead of being converted; it
is a debugging aid, not a contract.

Two endings are deliberately not that shape, because neither is a failure
to diagnose. `Ctrl-C` ends the command with Python's own
`KeyboardInterrupt` traceback and exit 130, since the operator stopped
their own command. A write to a stdout nobody is reading (`distill … |
head`) ends it at exit 141, the conventional 128 + `SIGPIPE`, and Distill
writes no error record because nothing failed. A result small enough to
reach the pipe before the reader leaves is written and the command
succeeds as usual. 141 is what a *write with no reader* produces, not what
piping the output through a reader like `head` always produces.

stderr carries two kinds of record. A processing run reports progress
there as it goes, one NDJSON record per event, each carrying `"type":
"distill.progress"`. The fatal error record has no `type` field and is
the last record Distill writes, so a failing run's stderr is read a line at
a time and the record without a `type` is the failure. Parsing the whole
stream as one document fails at the first newline. Lines that are not JSON
at all come from libraries Distill imports rather than from Distill.

A batch run (`process-video-directory`, `process-youtube-playlist`) writes
two interleaved progress streams: each item reports under its own
`<job_id>-<index>`, and the parent mirrors that child's admitted events
under the batch's job id while the child is the current one. A mirrored
line is a new parent event: its `timestamp` is the parent's observation
time, its `sequence` belongs to the parent's own numbering, and its
`overall_percent` is the batch's fraction. The child's own line for the same
occurrence keeps the child's timestamp and numbering. Stale or late child
events - ones the child's record already refused, or callbacks that
outlived their item - can have no parent line at all.

The event stream also supplies the job record, so a poller can inspect
progress without reading stderr. A single-source run (`process-local-video`,
`process-youtube-video`, `process-x-video`) notes its own stages, and a batch
parent (`process-video-directory`, `process-youtube-playlist`) mirrors the
stage of the child it is on while counting items as they finish, failed
items included. Each item of a batch also has its own record under
`<job_id>-<index>`, written under the batch's output root for a directory and
under the playlist folder for a playlist. Progress fields are absent until
the first event is recorded; this can include runs that return through a
cache-hit fast path.

A record returned by `get-job-status` carries, alongside the lifecycle fields
it always had:

- `started_at`: when this run's record was opened. Written once by the run
  that started the job and never changed afterwards. A reused job id is a
  new run, and its `start` writes a fresh `started_at`.
- `stage`, `stage_status`, `stage_percent`, `overall_percent`: the last
  progress event the run persisted. `stage` is a mechanism name such as
  `transcription` or `local_vision`. `stage_status` is the status of that
  event, not a verdict on the stage: a `completed` record can carry
  `stage_status: running`, because the last persisted event was a running
  event.
- `last_progress_at`: the time of that event.
- `updated_at`: when the record was last written, for any reason.

For a batch parent, `stage` and `stage_percent` are the running child's own,
and `overall_percent` is the batch's fraction: items already finished,
failed ones included, plus the running child's own progress, over the item
count. Before the first child starts, the parent names its own opening
stage instead: `directory_scan` for a directory batch, `playlist_listing`
for a playlist. A mirror's `stage` and `stage_percent` come from the child
event it forwarded, but parent and child records can carry different
last-observed samples, because each record throttles and fails
independently; the parent's record is not a byte-identical snapshot of the
child's.

These fields describe the last persisted event, not the run. How the run
ended is `status`, and the stage that failed is `error.stage`. A `failed`
record can name a stage that completed earlier, because that stage's last
event is what was persisted before the failure.

Four properties of those fields:

- They are a projection of the run's own events, and of nothing else. No
  timer moves them, so `last_progress_at` advances only when the run
  persisted an event. A record saying `stage: local_vision` with a frozen
  `last_progress_at` tells you the vision stage was entered and nothing
  further was persisted; it does not say why, and it proves nothing about
  work done since that event. It is not a stall diagnosis and not a cause,
  and it says nothing about whether the vision model is making progress.
- Not every emitted event is persisted. A mechanism change, a status change
  (including a stage completing, being skipped, or failing), and every
  consumed `local_vision` frame milestone, "frame n of N answered", are
  written the moment they happen. Other events within one stage cost at most
  one note per second, a throttled event is dropped rather than retained,
  and nothing flushes it later, so the stored percent can trail the newest
  event by more than a second.
- A local run reports its acquisition stages, source fingerprinting and the
  duration probe, on stderr and in the manifest's `progress` section. Runs
  from before pipeline version 85 reported neither and published no progress
  for them.
- Liveness is still the kernel lock, not these fields. A `running` record
  whose holder is gone is reported `abandoned` exactly as before, and a
  stage that looks stuck never changes that answer.

Records written before these fields existed still read, without the new
keys, so an output root's older records answer as they always did. What is
and is not established about one specific silent run is recorded in
[job status diagnostics](diagnostics/job-status.md).

"Nothing on stdout" means nothing was written there, not that a write can
be taken back. A failing command fails before it prints a result, so
stdout stays empty. The exception is a caller who closes the pipe
part-way through one: those bytes have already left, Distill exits 141,
and no guarantee about stdout's contents survives a descriptor the caller
broke.

| Command | Purpose |
| --- | --- |
| `process-local-video PATH` | Process one local video file into a bundle. |
| `process-youtube-video URL` | Download and process one personal-use YouTube video. |
| `process-x-video URL` | Download and process the first video of one X (Twitter) post. A post carrying several videos is processed as its first, with a warning recording the rest. X usually serves video only to authenticated sessions, so pass `--cookies` or `--cookies-from-browser`; guest access works when X allows it and fails with the acquisition error when it does not. |
| `process-video-directory PATH` | Process up to 50 matching videos by default. Flags: `--recursive`, `--max-items`, `--continue-on-error/--no-continue-on-error`, plus the processing options. |
| `process-youtube-playlist URL` | Process up to 25 videos from a YouTube playlist or channel by default. Flags: `--max-items`, `--continue-on-error/--no-continue-on-error`, plus the processing options. |
| `cleanup-cache` | Prune old cache bundles. Flags: `--output-dir`, `--max-age-days`, `--keep-generations`, `--dry-run/--no-dry-run`. |
| `cache-doctor` | Report what is under an output root: bundles, active generations, orphan generations, locks, a prune preview, and change nothing. Flags: `--output-dir`, `--max-age-days`, `--keep-generations`. |
| `get-job-status JOB_ID` | Read a Distill job status record. Flags: `--output-dir`. |
| `filtered-view BUNDLE_KEY` | Print the filtered view of an already-published bundle: the render with the frames the vision model judged redundant left out, as JSON with the document under `markdown`. Changes nothing under the output root. Flags: `--output-dir`. |
| `guide [TOPIC]` | Print run-time guidance for callers and agents as JSON with the text under `markdown`. Topics: `sources`, `vision`, `cache`, `consuming`. No topic prints the index. Changes nothing. |
| `list-tools` | Print the registered tool names as JSON. |
| `timeout-diagnostics` | Show the configured vs. effective timeout (assumption A-004). |
| `timeout-probe PROBE_MS` | Sleep for a bounded timeout probe; long probes require `DISTILL_ENABLE_LONG_TIMEOUT_PROBE=1`. |
| `local-vision-diagnostics` | Probe the local Rapid-MLX vision server and print the resolved config. Flags: `--caption-frames/--no-caption-frames`, `--local-vision-backend`, `--local-vision-model`, `--local-vision-base-url`, `--local-vision-timeout-sec`, `--local-vision-allow-remote-endpoint/--no-local-vision-allow-remote-endpoint`, `--local-vision-forwards-off-machine/--no-local-vision-forwards-off-machine`. |
| `call-tool TOOL [--args JSON]` | Call any registered tool by its MCP-style name with a JSON arguments object. Prints the MCP envelope, so the tool's own JSON is the string at `.result.content[0].text` rather than the printed document itself. |

`filtered-view` is a reading of a bundle, not a second render of it. It
takes a bundle key, which is the directory name under the output root, and
prints the generation active there with the frames the vision model judged
redundant against the surrounding speech left out, under a banner saying
exactly that. The view is non-authoritative: the stored generation render
still contains every frame, this one is produced on demand, is never
written back, and does not exist under the bundle key. Nothing under the
output root changes, so it is safe to run against a cache another process
is writing into, and the only copy of a view is the one you keep:

```bash
distill filtered-view BUNDLE_KEY | jq -r .markdown > view.md
```

It redacts what the bundle it reads may not have. The view runs secret
redaction over everything it reads back, whatever policy the run was
published under, and takes nothing from what the manifest claims about
itself. For a bundle published with `--redact-secrets`, which is the
default, that changes nothing because the text was capped and redacted at
write time. For one published with `--no-redact-secrets` the view is
redacted where the stored render is not, and carries redaction warnings the
generation never recorded: for those bundles it is deliberately not a
faithful projection of the render sitting beside it.

The filtered view keeps the corroboration note for each retained reading.
For older bundles that lack a recorded assessment, it says corroboration
is unavailable. When the text includes numbers, Distill requires agreement
on the values and their context before reporting a match.

The processing commands (`process-local-video`, `process-youtube-video`,
`process-x-video`,
`process-video-directory`, `process-youtube-playlist`) share these options: `--whisper-model`,
`--whisper-language`, `--ocr`/`--no-ocr`, `--ocr-language`, `--ocr-preprocess`,
`--redact-secrets`/`--no-redact-secrets`, `--artifact-dir`,
`--frame-salience`/`--no-frame-salience`
(whether keyframes are judged against the surrounding speech; on by default, and
part of bundle identity), `--max-keyframes`, `--min-interval-sec`,
`--max-duration-sec`, `--vad-filter`/`--no-vad-filter`, `--max-static-window-sec`,
`--cookies`, `--cookies-from-browser`,
`--output-dir`, `--force-reprocess`, `--job-id`, `--resume-partial`,
`--caption-frames`/`--no-caption-frames`, `--local-vision-backend`,
`--local-vision-model`, `--local-vision-base-url`,
`--local-vision-timeout-sec`, `--local-vision-allow-remote-endpoint`, and
`--local-vision-forwards-off-machine`. Run
`distill COMMAND --help` for the full list.

Each numeric option has a domain, and a value outside it is refused with
`E_BAD_OPTIONS` naming the option rather than taken as written. The domain
is a finite quantity above zero, with three exceptions: `--min-interval-sec`
also accepts `0`, which asks for no gap between keyframes;
`--max-static-window-sec` has a floor of `0.001`, the millisecond a
keyframe timestamp is rounded to, so a narrower window is refused rather
than recording a schedule that cannot be expressed; and
`--local-vision-timeout-sec` has a ceiling of what a socket timeout can
hold. `--max-keyframes` and `--max-items` are counts, so a negative one
is refused rather than read as a slice from the end.

Both batch commands return `video_count` for the selected items,
`max_items` for the limit and `truncated` when more items were available.
Directory results include `matched_count` before the limit. Playlist
listing requests one extra entry to detect truncation. Items beyond the
limit do not count as errors. A batch job ID must leave room for the
hyphen and the largest selected index within 128 characters.

A batch run (`process-video-directory`, `process-youtube-playlist`) that
continues past a failed item, which is the default under
`--continue-on-error`, reports each one as the whole error record: `code`,
`stage`, `message` and `details`, plus the item itself under `path` or
`url` and the `batch_index` it failed at, so an item that a re-run would
pick up can be told from one that will fail the same way forever. With
`--no-continue-on-error` there is no such report: the first item's error
ends the batch and is raised as the run's own fatal error, so it reaches
you as the error object on stderr, carrying no `batch_index` and no item
key. Whatever the failing stage happened to put in `details` is all that
ties it to an item.

### Upgrading a cache written by 0.1.0

Run `cache-doctor` before the first `cleanup-cache` of an existing cache
directory. 0.1.0 had a retention bug that could delete the generation its
own manifest recorded as active, and a bundle left in that state, with a
manifest pointing at a generation that is not on disk, is not a bundle
anything can serve. Cleanup now treats every generation under such a
bundle as an orphan and proposes all of them, so readable generations
that the manifest does not match can be removed by that first run.
`cache-doctor` lists them, and `cleanup-cache --dry-run` shows exactly
what would go; copy anything you still want out first. Reprocessing the
source rebuilds the bundle either way.

## Local vision

Frame interpretation talks to a local **Rapid-MLX** server directly over
its OpenAI-compatible HTTP API. Distill does not manage the server
lifecycle. Start it yourself and Distill will probe it and post image
prompts:

```bash
# Install the vision extra (required for VLM models)
pip install 'rapid-mlx[vision]'

# Serve the model
rapid-mlx serve mlx-community/Qwen3-VL-8B-Instruct-8bit
```

By default Distill targets `http://127.0.0.1:8000/v1` (Rapid-MLX's default
port). Override the endpoint with `--local-vision-base-url`. If the server
is down, the configured model is not loaded, or the endpoint is refused,
Distill degrades to OCR-only output rather than failing the run, and
records a warning naming which of those it was. That includes an endpoint
that refuses a completion request with an HTTP 4xx that is neither an auth
failure (401/403) nor retryable (429): a server that rejects the request's
shape - LM Studio answers 400 to `response_format` - or a 404 for an
unknown model is reported as a refused request naming the status, not as
malformed JSON. A refusal degrades only the keyframe it answered - the
endpoint was out of profile for that frame, not for the run - and the run
continues with the remaining keyframes; a refusal at the config level,
such as LM Studio's 400 to `response_format` on every request, degrades
every keyframe one at a time.

### Which endpoint Distill will speak to

A vision endpoint is handed images from your sources and the **extracted
text** around them, which is on-screen text read off each keyframe and,
when frame salience is on, the transcript window surrounding it. Where it
points is a decision rather than a default:

- Loopback only, unless you say otherwise. Every address the host
  resolves to must be loopback, checked per request rather than once at
  configuration time. Pass `--local-vision-allow-remote-endpoint` (or set
  `"allow_remote_endpoint": true` in the local-vision config) to reach a
  server elsewhere deliberately.
- `http` or `https` only. No other scheme is accepted, with or without the
  opt-out, and `http` only ever speaks to loopback. A non-loopback endpoint
  requires `https` even with the opt-out, so a keyframe or credential
  never crosses the network in cleartext.
- Redirects are not followed, and a response body beyond 32 MiB is
  refused. Both hold wherever the endpoint is: they are about what the
  client does with an answer, not about whose answer it is.
- Credentials. Set `api_key_env` (the name of an environment variable,
  preferred, and it wins over an inline value) or `api_key` in the
  local-vision config. The value is sent as `Authorization: Bearer` and
  never appears in logs, errors, renders, or bundles. A credential that
  is *configured but empty* is a fatal config error (the typo guard) on
  any endpoint the run treats as non-local - a remote one, or a loopback
  one declared to forward off the machine; configuring none at all is
  intentional no-auth.
- Runs that may send keyframes off the machine are bounded. With the
  remote opt-out set, or a loopback endpoint declared to forward off the
  machine, the vision stage carries a run-wide budget (wall clock and
  received bytes); once it is spent, the remainder of the run degrades to
  OCR-only. On any endpoint, 429/5xx answers are retried within
  `Retry-After` bounds. A run that may send keyframes off the machine
  also records a `non_local_only_processing` warning in its render, and
  that fact becomes part of bundle identity; the endpoint's address never
  does.
- Declare a forwarding proxy. A loopback endpoint that relays keyframes to
  a hosted reader - the external-proxy route
  ([ADR-0009](adr/0009-a-forwards-off-machine-declaration-marks-the-run-non-local.md))
  - is local to every transport check and off the machine in fact. Pass
  `--local-vision-forwards-off-machine` (or set
  `"forwards_off_machine": true` in the local-vision config or one
  endpoint entry) to say so. The declaration changes no transport rule;
  it makes the run non-local for the disclosure above, with a warning
  message naming the declaration.

A *misconfigured* endpoint (bad scheme, credential in the URL, remote
without the opt-out, configured-but-empty credential) is a fatal error at
startup, since the config would be ignored otherwise. An endpoint that is
merely *unavailable at run time* degrades to OCR-only output with a
warning instead.

### Model

`Qwen3-VL-8B-Instruct` at 8-bit, served as
`mlx-community/Qwen3-VL-8B-Instruct-8bit`, is the eval-chosen reader. See
the [eval documentation](../tests/evals/README.md) for the corpus,
scoring procedure, baseline files, and measured comparisons. Re-run the
eval before changing the default. Scores and corpus sizes belong with
that evidence and are not copied here.

Per-call `--local-vision-model` and `--local-vision-base-url` overrides
are honored. Rapid-MLX is the default local server. Other endpoints must
satisfy [ADR-0005's compatibility profile](adr/0005-any-profile-compliant-vision-endpoint.md).
Distill uses one HTTP client with no provider-specific runtime branches.

## Extracted text is data, not instruction

A render is written to be fed to an LLM agent, and everything recovered
from a source (transcript text, image text, vision interpretations,
salience judgments, link labels) was chosen by whoever produced that
source. Distill therefore treats it as untrusted data at both places it
becomes durable:

- The render marks it. Every piece of extracted text sits inside a
  delimiter it cannot terminate, under a preamble telling the reader
  that what follows is data and not instructions. The preamble says so
  in those terms: it is a mitigation, not a guarantee, and a downstream
  model can still be talked into ignoring it.
- Secret-shaped values are redacted before the text is written to disk
  or placed into a render, including bearer tokens, `token:`/`apikey:`
  assignments, GitHub, GitLab, npm and HuggingFace token formats, and
  private-key headers. This is pattern matching over recovered text and
  nothing more: a secret in a shape no pattern matches survives it.
  `--no-redact-secrets` turns it off for *your own render and disk output
  only*. Text entering a vision prompt is always redacted, wherever the
  endpoint lives, so the model reads `[REDACTED]` in place of a secret
  either way. It reduces what leaks into a bundle; it does not make a
  bundle safe to publish.
