# AGENTS.md

Guidance for agents (and humans) working in this repository.

## External tools and what their absence costs

`src/distill/capabilities.py` owns the classification below; this table is the
same statement in prose, and `tests/test_documentation_claims.py` fails if the
two disagree. Per ADR-0002 the class decides the consequence: an absent
**optional capability** is a **degradation** - a **warning** recorded on the
bundle, and the run continues - while an absent **required capability** is a
**fatal error** that ends the run before it does the work.

"Before it does the work" is the scope, and it matters: a run that hits the
cache does no work and invokes no external tool at all (M8.3, R-49). A required
capability is fatal to a run that has to *produce* a **generation**; a **bundle**
already on disk is servable with `yt-dlp` or `ffprobe` missing, and the tests
that hold that are in `tests/test_cache_before_capability.py`.

One scope inside that scope: a YouTube run can only skip `yt-dlp` when the
**bundle key** is knowable from the URL, which is what
`source.youtube_fast_path_video_id` decides. It declines a URL that also names a
playlist, one whose id is not exactly eleven id characters, and one that names
more than one video - each of those is resolved by `yt-dlp` before the cache is
consulted, so a run of one needs the tool with or without a bundle on disk. An
X run has no such scope: its **bundle key** is keyed on the status id the URL
carries (ADR-0008), so the fast path holds for every post URL that parses, and
`yt-dlp` is needed only to produce a **generation**. A post carrying several
videos is processed as its first video, pinned by `--playlist-items 1`. X
usually serves video only to authenticated sessions, so the `cookies` and
`cookies_from_browser` options (`cache_key=False`, like any **machine-local
claim**) pass through to yt-dlp's argv and reach no **bundle**; guest access is
what a run without them does.

| Tool | Capability | Class | What its absence costs |
| --- | --- | --- | --- |
| `ffmpeg` | audio extraction and keyframe extraction | required | no audio can be extracted and no keyframe can be captured, which leaves a generation with neither a transcript nor frame artifacts and no usable bundle to publish |
| `ffprobe` | source duration probing | required | the source's duration cannot be read, so keyframe timestamps and the duration cap have nothing to work from and the run ends before any stage produces output |
| `yt-dlp` | YouTube and X source acquisition and metadata | required | the source cannot be acquired at all, so a YouTube or X run has nothing to process |
| `tesseract` | image-text extraction from keyframes | optional | keyframes contribute no extracted text, so interpretations cannot be corroborated and grounding falls back to the vision model alone; the transcript, keyframes and render are unaffected |

A call site that catches a missing tool asks `missing_tool_consequence` what the
absence costs rather than deciding for itself, so no site can quietly degrade a
required capability. Distill installs nothing: an absent optional tool is a
warning, never a package manager Distill runs on the user's behalf.

The vision server is not a tool Distill runs, so it is not in that table. It is
optional in the same *sense* - one **warning**, and the run continues - and the
two absences cost opposite things, which "degrades the same way tesseract's
does" got backwards. Without the vision server a **keyframe** is described by
whatever `tesseract` extracted from it: OCR-only output. Without `tesseract` a
keyframe is described by the vision model alone, so an interpretation has
nothing to corroborate it and **grounding** falls back to a single reader. The
local-vision tests hold the first; the row above states the second.

## Local vision: Rapid-MLX, direct

Distill uses one HTTP client for frame interpretation. **Rapid-MLX** is the
default local server. Other endpoints must meet the compatibility profile in
[ADR-0005](docs/adr/0005-any-profile-compliant-vision-endpoint.md); an endpoint
chain selects one reader under [ADR-0007](docs/adr/0007-an-endpoint-chain-selects-one-reader.md).

- **Default model**: `mlx-community/Qwen3-VL-8B-Instruct-8bit` (Qwen3-VL-8B at
  8-bit). This is the eval-chosen reader.
- **Default endpoint**: `http://127.0.0.1:8000/v1` (Rapid-MLX's default port).
- **Loopback only by default** (R-43): every address the configured host
  resolves to must be loopback, re-checked per request rather than once at
  configuration time, and the scheme must be `http` or `https`. Reaching a
  server elsewhere is deliberate: `--local-vision-allow-remote-endpoint` on
  `process-local-video`, `process-youtube-video`, `process-youtube-playlist` and
  `local-vision-diagnostics`, or `"allow_remote_endpoint": true` in the
  local-vision config. The opt-out widens the host - and narrows
  everything around it: redirects stay disabled, the 32 MiB response cap
  stays, a non-loopback endpoint must speak `https` (plain `http` is
  loopback-only, opt-out or not), the vision stage gains a run-wide
  wall-clock + byte budget, and the run records a `non_local_only_processing`
  warning that folds into bundle identity.
- **A loopback proxy that forwards off the machine is declared, not detected**
  ([ADR-0009](docs/adr/0009-a-forwards-off-machine-declaration-marks-the-run-non-local.md)):
  `forwards_off_machine` - `--local-vision-forwards-off-machine` on the same
  commands, or `"forwards_off_machine": true` in the local-vision config or
  one endpoint-chain entry - states that the endpoint relays keyframes and
  surrounding transcript text off the machine, which is ADR-0005's
  external-proxy route and something no address can show. It changes no
  transport rule and needs no `allow_remote_endpoint`; it makes
  `config_is_non_local` true, so the run records the `non_local_only_processing`
  warning naming the declaration, folds non-local into bundle identity, and
  arms the vision stage's run-wide wall-clock + byte budget - a forwarding
  proxy spends hosted cost per frame, exactly as a remote endpoint does.
- **Start the server yourself** - Distill assumes it is already running:
  ```bash
  rapid-mlx serve mlx-community/Qwen3-VL-8B-Instruct-8bit
  ```
- Distill probes availability with `GET <base_url>/models` and posts
  chat-completion requests to `POST <base_url>/chat/completions` using only the
  stdlib `urllib` (no new runtime dependency).
- If the server is down, the configured model is not loaded, or the endpoint is
  refused, Distill degrades to OCR-only output rather than failing the run, and
  records a **warning** naming which of those it was. That includes an
  endpoint that refuses a completion request with an HTTP 4xx that is neither
  an auth failure (401/403) nor retryable (429): a server that rejects the
  request's shape - LM Studio answers 400 to `response_format` - or a 404 for
  an unknown model is reported as a refused request naming the status, not as
  malformed JSON. A refusal degrades only the keyframe it answered - the
  endpoint was out of profile for that frame, not for the run (D-008) - and
  the run continues with the remaining keyframes; a refusal at the config
  level, such as LM Studio's 400 to `response_format` on every request,
  degrades every keyframe one at a time.

### Single vision backend

- **One HTTP client, with no provider dispatch.** Distill owns the call
  through stdlib `urllib`. Keep endpoint compatibility in that client and
  leave server lifecycle management to the operator.
- **No `local_vision_provider` option.** `backend` is fixed to `rapid-mlx` and
  `model` selects the served model. The per-run overrides are
  `--local-vision-backend`, `--local-vision-model`, `--local-vision-base-url`,
  `--local-vision-timeout-sec`, `--local-vision-allow-remote-endpoint`,
  `--local-vision-forwards-off-machine` and
  `--caption-frames`/`--no-caption-frames`.

### Why this model (eval rationale)

Before changing the default model, read [the eval procedure](tests/evals/README.md)
and its linked baseline and gate evidence, then re-run the eval. Keep scores
and corpus sizes in the evidence files rather than copying them into guidance.

Reproduce with `uv run python tests/evals/score.py --with-vision`.

## Branching

The goal is a single branch, `main`. Do not create long-lived feature branches.
Land changes directly on `main`; keep the working tree green (`uv run pytest`).

## Pipeline signature

`src/distill/version.py` carries `PIPELINE_VERSION`, `PIPELINE_SIGNATURE`
(hash of output-affecting modules), `SIGNED_MODULES`, and `EXEMPT_MODULES` (the
exemption table: module name -> the recorded reason it cannot change bundle
content). Together those two tables record a disposition for **every** module
under `src/distill/`, each keyed by its path *relative to* `src/distill/` in
posix form (`vision/prompts.py`, not `prompts.py`).

The released package version lives apart, in `src/distill/release.py`, and is
**signed**: `DISTILL_VERSION` is stamped into every manifest, so changing it
changes bundle content. `version.py` cannot be signed, because it holds the
signature and cannot hash itself.

Signed-ness is a property, not a list: if editing a module can change bundle
content, it is a signed module. `test_pipeline_signature` enumerates
`src/distill/**/*.py` from disk - recursively, so a module in a future
subpackage is covered - and fails when a module is neither signed nor exempted,
so a new module forces an explicit decision: sign it, or exempt it with a
specific reason. A generic reason is not a reason, and a reason that is no
longer true is a defect.

Any change to `local_vision.py`, `options.py`, `pipeline.py`, or the other
signed modules requires **both** recomputing `PIPELINE_SIGNATURE` **and**
bumping `PIPELINE_VERSION` (then appending the new `signature: version` pair to
`tests/pipeline_signature_history.json`) so `test_pipeline_signature` stays
green. To check the tables and recompute the signature:

```bash
uv run python -c "
import hashlib
from pathlib import Path
from distill.version import EXEMPT_MODULES, SIGNED_MODULES
package = Path('src/distill')
classified = set(SIGNED_MODULES) | set(EXEMPT_MODULES)
on_disk = {
    p.relative_to(package).as_posix()
    for p in package.rglob('*.py')
    if '__pycache__' not in p.relative_to(package).parts
}
unclassified = sorted(on_disk - classified)
assert not unclassified, f'neither signed nor exempted: {unclassified}'
digest = hashlib.sha256()
for name in SIGNED_MODULES:
    digest.update((package / name).read_bytes())
print(digest.hexdigest())
"
```

The mechanism detects unversioned change to Distill's own source. It does not
detect output changes from package data, a dependency upgrade, or an external
tool, and it is not a security control.

## Tests

- Unit tests run offline and hermetic: `uv run pytest`.
- Before landing, run `uv run ruff check .`, `uv run ruff format --check .`,
  and `uv run ty check`.
- Vision tests fake Rapid-MLX by monkeypatching `distill.rapid_mlx._urlopen_json`
  or passing `requestor=` to the transport operations. Stage tests inject
  dependencies into `ProcessingRun`, `YtDlpDownloader`, and `FrameInterpreter`.
  Never hit a real server in the default suite.
- The live smoke test is gated behind `DISTILL_RUN_RAPID_MLX_SMOKE=1`.

See [processing rules and regression tests](docs/agents/rules.md).
