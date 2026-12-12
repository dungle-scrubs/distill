from __future__ import annotations

import io
import json
import logging
import os
import struct
import urllib.error
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from untrusted_blocks import SENTINEL, assert_delimited, attack

from distill import pipeline as distill_session
from distill.artifacts import FrameArtifact, Interpretation
from distill.config import config_dir
from distill.configuration import (
    load_local_vision_config,
    local_vision_config_from_args,
    resolve_run_config,
)
from distill.errors import DistillError
from distill.grounding import UNGROUNDED
from distill.local_vision import (
    BREAKER_WARNING_CODE,
    DEFAULT_LOCAL_VISION_BASE_URL,
    DEFAULT_LOCAL_VISION_MODEL,
    DEFAULT_TIMEOUT_SEC,
    FrameInterpreter,
    LocalVisionConfig,
    LocalVisionProbe,
    _interpret_with_rapid_mlx,
    probe_local_vision,
    probe_rapid_mlx_availability,
    try_interpret_image,
)
from distill.pipeline import local_vision_diagnostics

# Direct, not through `local_vision`'s re-exports: the header builder is an
# internal of the client module, and the facade should not widen to name it.
from distill.rapid_mlx import LocalVisionFailure, _request_headers, parse_interpretation_json

DEFAULT_MODEL = DEFAULT_LOCAL_VISION_MODEL


def _frame(index: int, image: Path, *, extracted_text: str = "") -> FrameArtifact:
    """One **frame artifact** as `frame_selection` would have produced it.

    The interpreter takes carriers now, so a test that fed it a mapping would be
    testing a shape nothing produces.
    """
    return FrameArtifact(
        index=index,
        timestamp_sec=float(index),
        path=str(image),
        relative_path=f"frames/{image.name}",
        extracted_text=extracted_text,
    )


def _summary(frame: FrameArtifact) -> str:
    reading = frame.reading
    assert reading is not None
    return reading.visual_summary


def _models_body(*model_ids: str) -> dict[str, Any]:
    return {"data": [{"id": mid} for mid in model_ids]}


def _chat_envelope(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def _frame_json(**overrides: Any) -> str:
    payload = {
        "visual_summary": "A line chart",
        "detected_elements": ["axis", "trend line"],
        "interpretation": "Values rise over time.",
        "uncertainty": "Low",
    }
    payload.update(overrides)
    return json.dumps(payload)


class FakeRapidMlx:
    """Records requests and serves canned /v1/models and /v1/chat/completions."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        chat_content: str | None = None,
        models_error: Exception | None = None,
        chat_error: Exception | None = None,
    ) -> None:
        self.models = models if models is not None else [DEFAULT_MODEL]
        self.chat_content = chat_content
        self.models_error = models_error
        self.chat_error = chat_error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, *, method: str, url: str, body: Any = None, timeout: float = 30.0) -> Any:
        self.calls.append({"method": method, "url": url, "body": body, "timeout": timeout})
        if method == "GET" and url.rstrip("/").endswith("/models"):
            if self.models_error is not None:
                raise self.models_error
            return _models_body(*self.models)
        if method == "POST" and url.rstrip("/").endswith("/chat/completions"):
            if self.chat_error is not None:
                raise self.chat_error
            return _chat_envelope(self.chat_content or "")
        raise RuntimeError(f"unexpected request {method} {url}")


def test_default_local_vision_config_targets_rapid_mlx(tmp_path: Path) -> None:
    config = load_local_vision_config(tmp_path)

    assert config.backend == "rapid-mlx"
    assert config.model == DEFAULT_MODEL
    assert config.base_url == DEFAULT_LOCAL_VISION_BASE_URL
    assert config.caption_frames is True


def test_local_vision_config_loads_from_config_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "backend": "rapid-mlx",
                "model": "qwen3-vl:32b",
                "base_url": "http://127.0.0.1:9000/v1",
                "timeout_sec": 12,
                "caption_frames": True,
            }
        )
    )
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))

    options = resolve_run_config({}).options

    assert options.caption_frames is True
    assert options.local_vision_backend == "rapid-mlx"
    assert options.local_vision_model == "qwen3-vl:32b"
    assert options.local_vision_base_url == "http://127.0.0.1:9000/v1"
    assert options.local_vision_timeout_sec == 12.0

    monkeypatch.delenv("DISTILL_CONFIG_DIR")
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path))

    options_with_generic_config_dir = resolve_run_config({}).options

    assert options_with_generic_config_dir.local_vision_model == DEFAULT_MODEL
    assert options_with_generic_config_dir.local_vision_base_url == DEFAULT_LOCAL_VISION_BASE_URL


def test_nested_distill_config_is_supported(tmp_path: Path) -> None:
    (tmp_path / "distill.json").write_text(
        json.dumps({"local_vision": {"model": "qwen3-vl:30b-a3b", "caption_frames": True}})
    )

    config = load_local_vision_config(tmp_path)

    assert config.model == "qwen3-vl:30b-a3b"
    assert config.caption_frames is True


def test_an_endpoints_array_parses_to_an_ordered_chain(tmp_path: Path) -> None:
    """M1.1: the array *is* the **endpoint chain**, and its order is the whole
    of the preference order.

    Two loopback entries with different models, deliberately: the subject here
    is that the array parses and keeps its order, so the fixture avoids the
    remote opt-in (which validation governs) and the duplicate
    `(model, remoteness)` pair (which P3-D-020 refuses). Both of those get
    their own tests.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                ]
            }
        )
    )

    config = load_local_vision_config(tmp_path)

    assert [entry.model for entry in config.endpoints or ()] == ["qwen3-vl:8b", "qwen3-vl:32b"]
    assert [entry.base_url for entry in config.endpoints or ()] == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:9000/v1",
    ]


def test_todays_single_endpoint_config_reads_as_a_one_entry_chain(tmp_path: Path) -> None:
    """M1.1: there is no such thing as a config without a chain.

    Every existing config names one endpoint at the top level, and every one of
    them has to arrive at the chain code as a chain - otherwise resolution grows
    a second path for "the old shape", and the one-entry case stops being
    exercised by the same code the multi-entry case uses.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps({"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"})
    )

    config = load_local_vision_config(tmp_path)

    assert [(entry.model, entry.base_url) for entry in config.endpoints or ()] == [
        ("qwen3-vl:32b", "http://127.0.0.1:9000/v1")
    ]


def test_a_config_naming_nothing_still_reads_as_a_one_entry_chain(tmp_path: Path) -> None:
    """The defaults are an endpoint too, so an unconfigured run is a one-entry chain."""
    config = load_local_vision_config(tmp_path)

    assert [(entry.model, entry.base_url) for entry in config.endpoints or ()] == [
        (DEFAULT_MODEL, DEFAULT_LOCAL_VISION_BASE_URL)
    ]


def test_an_entry_omitting_a_field_takes_the_default_not_its_neighbours(
    tmp_path: Path,
) -> None:
    """M1.1: an omitted field on an entry resolves to the default.

    Two entries, each naming only one of the two fields, so neither can be
    passing by accident on a value it inherited from the payload it sits in.

    What this does *not* prove, stated so nobody reads it as more: it does not
    catch an entry folded onto the surrounding config instead of onto a fresh
    default (P3-D-010). Top-level endpoint fields alongside `endpoints` are
    `E_BAD_OPTIONS`, so the surrounding config here holds the defaults too and
    both spellings produce this same result. The credential and
    `allow_remote_endpoint` are what make inheritance observable, and the test
    that asserts the outgoing `Authorization` header is where that is proved.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b"},
                    {"base_url": "http://127.0.0.1:9000/v1"},
                ]
            }
        )
    )

    config = load_local_vision_config(tmp_path)

    assert [(entry.model, entry.base_url) for entry in config.endpoints or ()] == [
        ("qwen3-vl:8b", DEFAULT_LOCAL_VISION_BASE_URL),
        (DEFAULT_MODEL, "http://127.0.0.1:9000/v1"),
    ]


def test_backend_timeout_and_caption_frames_are_chain_wide(tmp_path: Path) -> None:
    """M1.1: some settings belong to the run, not to an endpoint.

    `backend` names the wire protocol Distill speaks and is pinned to
    `rapid-mlx` (ADR-0005: one client, no provider abstraction), and a timeout
    and whether frames are captioned at all describe the run. An entry is free
    to *say* `timeout_sec`, because JSON is; what it must not do is change the
    run's. The fixture has entry 1 naming a different timeout for exactly that
    reason.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "timeout_sec": 12,
                "caption_frames": False,
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {
                        "model": "qwen3-vl:32b",
                        "base_url": "http://127.0.0.1:9000/v1",
                        "timeout_sec": 999,
                    },
                ],
            }
        )
    )

    config = load_local_vision_config(tmp_path)

    assert config.backend == "rapid-mlx"
    assert config.timeout_sec == 12.0
    assert config.caption_frames is False


def test_an_empty_endpoints_array_is_refused(tmp_path: Path) -> None:
    """M1.1: an empty chain is a configuration mistake, not a disabled run.

    `--no-caption-frames` is how an operator says "no vision". An empty array
    says "here are the endpoints I want you to try" and then names none, which
    cannot be honored and must not be silently read as either the defaults or
    as disabled - both would run something the operator did not ask for.
    """
    (tmp_path / "distill.local-vision.json").write_text(json.dumps({"endpoints": []}))

    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"

    with pytest.raises(DistillError) as overridden:
        local_vision_config_from_args(
            {"local_vision_base_url": "http://127.0.0.1:9999/v1"}, base_dir=tmp_path
        )
    assert overridden.value.code == "E_BAD_OPTIONS"


def _chain_of(count: int) -> str:
    """A config naming `count` distinct loopback entries."""
    return json.dumps(
        {
            "endpoints": [
                {"model": f"qwen3-vl:{index}b", "base_url": f"http://127.0.0.1:{8000 + index}/v1"}
                for index in range(count)
            ]
        }
    )


def test_a_chain_of_four_is_allowed_and_a_fifth_entry_is_refused(tmp_path: Path) -> None:
    """P3-D-005: the ceiling is four, and the boundary is asserted from both sides.

    A ceiling only tested from above is a ceiling nobody knows the height of.
    Each entry costs a probe on a cold run, so the bound is what keeps a
    misconfigured chain from turning one run into a long walk through endpoints
    that are not there.
    """
    (tmp_path / "distill.local-vision.json").write_text(_chain_of(4))
    assert len(load_local_vision_config(tmp_path).endpoints or ()) == 4

    (tmp_path / "distill.local-vision.json").write_text(_chain_of(5))
    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"


def test_two_entries_sharing_model_and_remoteness_are_refused_naming_both(
    tmp_path: Path,
) -> None:
    """P3-D-020: two entries that cannot be told apart by **bundle key**.

    ADR-0004 keeps the address out of identity, so what names a reader is its
    model and whether it is remote. Two entries agreeing on both derive the same
    candidate key: whichever answered first would publish under it, and the
    other would be served that generation while the manifest named its own
    address. Refused at configuration time, because at resolution time there is
    nothing left to tell them apart with.

    Both indices are named. "Two of your endpoints collide" leaves the operator
    to work out which two out of four.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:9100/v1"},
                ]
            }
        )
    )

    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"
    assert refusal.value.details["entries"] == [0, 2]


def test_the_same_model_local_and_remote_is_not_a_collision(tmp_path: Path) -> None:
    """The pair is `(model, remoteness)`, and remoteness is half of it.

    The same model served locally and in the cloud is the case the **endpoint
    chain** most obviously exists for. They derive different keys because
    `local_vision_non_local` differs, so nothing collides and nothing is
    refused.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "https://api.example.com/v1",
                        "allow_remote_endpoint": True,
                    },
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                ]
            }
        )
    )

    assert len(load_local_vision_config(tmp_path).endpoints or ()) == 2


def test_the_same_model_with_and_without_a_declaration_is_not_a_collision(
    tmp_path: Path,
) -> None:
    """The declaration is half of an entry's identity, the way remoteness is:
    two same-model loopback entries - one declared to forward off the machine,
    one not - derive different keys because `local_vision_non_local` differs
    (ADR-0009 through D-012), so nothing collides and nothing is refused.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                    },
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:17501/v1",
                        "forwards_off_machine": True,
                    },
                ]
            }
        )
    )

    assert len(load_local_vision_config(tmp_path).endpoints or ()) == 2


def test_a_top_level_endpoint_field_beside_endpoints_is_refused(tmp_path: Path) -> None:
    """P3-D-013: naming an endpoint twice, two ways, means neither is settled.

    Top-level `model`/`base_url`/credential fields *are* an endpoint - that is
    what the one-entry chain is derived from. Naming them next to an
    `endpoints` array asks for two chains at once, and any rule for picking a
    winner would be Distill guessing at intent. Refused, so the operator says
    which they meant.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "model": "qwen3-vl:8b",
                "endpoints": [{"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"}],
            }
        )
    )

    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"
    assert "model" in refusal.value.details["fields"]


def test_a_top_level_endpoint_field_in_another_layer_is_refused_too(tmp_path: Path) -> None:
    """P3-D-013 says *any* layer, and across layers is the case that hides.

    One file naming a chain and another naming a top-level model reads as
    perfectly good configuration in each file on its own. The ambiguity only
    exists once they are folded together, which is exactly why the check has to
    run against the settled config rather than against a payload.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {"endpoints": [{"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"}]}
        )
    )
    (tmp_path / "distill.json").write_text(
        json.dumps({"local_vision": {"base_url": "http://127.0.0.1:8000/v1"}})
    )

    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"
    assert "base_url" in refusal.value.details["fields"]


def test_every_entry_is_held_to_the_endpoint_rules_not_just_the_first(
    tmp_path: Path,
) -> None:
    """R-43 and D-008 are per endpoint, so they are per entry.

    A chain whose first entry is loopback would otherwise pass the only check
    there was, and entry 1 - the one that actually leaves the machine - would
    reach the network unexamined. Both refusals are asserted: an entry off
    loopback without the opt-in, and an entry that has the opt-in but speaks
    plain `http`, which D-008 refuses wherever it is.

    The index is in the error, because "one of your endpoints is not allowed"
    is not something an operator can act on.

    Literal addresses, deliberately. A *hostname* is not settled here and must
    not be: what it resolves to is a question with an answer that can change,
    which is why the loopback rule is re-checked per request against the
    resolved address (D-029) rather than guessed at from the URL. Only what is
    decidable from the text is decided from the text.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "qwen3-vl:32b", "base_url": "https://10.0.0.5/v1"},
                ]
            }
        )
    )
    with pytest.raises(DistillError) as no_opt_in:
        load_local_vision_config(tmp_path)
    assert no_opt_in.value.code == "E_BAD_OPTIONS"
    assert no_opt_in.value.details["entry"] == 1

    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {
                        "model": "qwen3-vl:32b",
                        "base_url": "http://10.0.0.5/v1",
                        "allow_remote_endpoint": True,
                    },
                ]
            }
        )
    )
    with pytest.raises(DistillError) as plain_http:
        load_local_vision_config(tmp_path)
    assert plain_http.value.code == "E_BAD_OPTIONS"
    assert plain_http.value.details["entry"] == 1


def test_an_entry_inherits_neither_credential_nor_remote_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P3-D-010: the two things an entry must never pick up from a neighbour.

    A credential and a remote opt-in are the two fields where inheritance is not
    a tidiness problem but a disclosure: entry 1 would present entry 0's key to
    a different operator's server, and an entry nobody authorized for remote use
    would be allowed to leave the machine.

    Asserted against the **outgoing header**, per P3-D-010, and not against the
    config object. `public_dict` excludes credentials by design, so a leak is
    invisible there - a public config looks correct whether or not entry 1 is
    carrying entry 0's secret. `_request_headers` is where the difference
    between "no credential" and "somebody else's credential" becomes a fact on
    the wire.

    (The socket-level version of this assertion wants the recording loopback
    server that arrives with the § 0 PR. This asserts the same header at the
    seam that builds it, which is what makes the leak observable.)
    """
    monkeypatch.setenv("ENTRY_ZERO_KEY", "sk-entry-zero-secret")
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "https://10.0.0.5/v1",
                        "api_key_env": "ENTRY_ZERO_KEY",
                        "allow_remote_endpoint": True,
                    },
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                ]
            }
        )
    )

    endpoints = load_local_vision_config(tmp_path).endpoints
    assert endpoints is not None
    first, second = endpoints

    assert _request_headers(first.credential)["Authorization"] == "Bearer sk-entry-zero-secret"
    assert "Authorization" not in _request_headers(second.credential)
    # The other half of the inheritance: entry 1 was never authorized to leave
    # the machine, and entry 0 saying so does not speak for it.
    assert first.allow_remote_endpoint is True
    assert second.allow_remote_endpoint is False


def test_a_later_layers_chain_replaces_an_earlier_one(tmp_path: Path) -> None:
    """M1.1: layers replace the chain, they never concatenate it.

    Concatenating would make a chain something no single file states, and an
    operator adding a two-entry chain in one file would silently get four.
    Order is preference, so a merged chain would also mean the layers were
    arguing about preference order with no way to express who won.

    The earlier layer names two entries and the later names one, so a
    concatenation would be visible as a length of three.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "first-a", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "first-b", "base_url": "http://127.0.0.1:8001/v1"},
                ]
            }
        )
    )
    (tmp_path / "distill.json").write_text(
        json.dumps(
            {
                "local_vision": {
                    "endpoints": [{"model": "second", "base_url": "http://127.0.0.1:9000/v1"}]
                }
            }
        )
    )

    config = load_local_vision_config(tmp_path)

    assert [entry.model for entry in config.endpoints or ()] == ["second"]


def test_an_entry_resolves_its_own_credential_with_the_env_var_winning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-016 per entry: inline `api_key` still works, `api_key_env` still wins.

    Entry 0 names both, so the precedence is observable rather than assumed;
    entry 1 names neither, which is intentional no-auth and must leave the entry
    in the chain rather than dropping it. An endpoint with no credential is an
    ordinary thing to configure - a loopback server that asks for nothing.
    """
    monkeypatch.setenv("CHAIN_ENTRY_KEY", "sk-from-the-env-var")
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "api_key": "sk-inline-and-losing",
                        "api_key_env": "CHAIN_ENTRY_KEY",
                    },
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                ]
            }
        )
    )

    endpoints = load_local_vision_config(tmp_path).endpoints
    assert endpoints is not None
    first, second = endpoints

    assert _request_headers(first.credential)["Authorization"] == "Bearer sk-from-the-env-var"
    assert second.credential is None
    # Kept and probed, not skipped: absence is a configuration, not an omission.
    assert second.credential_configured is False


def test_an_inline_key_alone_is_still_honored_per_entry(tmp_path: Path) -> None:
    """The inline form has no env var to lose to, so it is what is carried."""
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "api_key": "sk-inline-only",
                    }
                ]
            }
        )
    )

    endpoints = load_local_vision_config(tmp_path).endpoints
    assert endpoints is not None
    (only,) = endpoints

    assert _request_headers(only.credential)["Authorization"] == "Bearer sk-inline-only"


def test_a_configured_credential_resolving_empty_is_fatal_per_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-016's typo guard is per endpoint, so a chain gets it per entry.

    An operator who names `api_key_env` has said this endpoint needs a
    credential. If it resolves to nothing and the endpoint is one that leaves
    the machine, sending keyframes anyway would be doing the thing they tried to
    authenticate, unauthenticated. Entry 0 is loopback and fine; the guard has
    to reach entry 1 regardless.

    Configuring no credential at all remains intentional no-auth, which the
    entry-with-no-credential test above pins.
    """
    monkeypatch.delenv("MISSING_CHAIN_KEY", raising=False)
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {
                        "model": "qwen3-vl:32b",
                        "base_url": "https://10.0.0.5/v1",
                        "api_key_env": "MISSING_CHAIN_KEY",
                        "allow_remote_endpoint": True,
                    },
                ]
            }
        )
    )

    with pytest.raises(DistillError) as refusal:
        load_local_vision_config(tmp_path)

    assert refusal.value.code == "E_BAD_OPTIONS"
    assert refusal.value.details["entry"] == 1
    assert refusal.value.details["reason"] == "credential_configured_but_empty"


def _two_entry_chain(tmp_path: Path) -> None:
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                ]
            }
        )
    )


def test_base_url_alone_moves_entry_zero_and_nothing_else(tmp_path: Path) -> None:
    """P3-D-016: the address flag is key-neutral, so it may act on a chain.

    ADR-0004 keeps the address out of identity, so pointing entry 0 somewhere
    else changes no candidate key - the same reader is being reached at a
    different address. That is what makes this override safe to honor against a
    chain when `--local-vision-model` is not: it cannot make the run publish
    under a key that describes a different reader.

    Entry 0, because the flag names one address and the chain has an order.
    """
    _two_entry_chain(tmp_path)

    config = local_vision_config_from_args(
        {"local_vision_base_url": "http://127.0.0.1:8100/v1"}, tmp_path
    )

    assert [(entry.model, entry.base_url) for entry in config.endpoints or ()] == [
        ("qwen3-vl:8b", "http://127.0.0.1:8100/v1"),
        ("qwen3-vl:32b", "http://127.0.0.1:9000/v1"),
    ]


def test_model_alone_against_a_chain_is_refused(tmp_path: Path) -> None:
    """P3-D-016: the model flag is identity-bearing, so it cannot mean "entry 0".

    The model is in the **options hash**. Applying it to one entry of a chain
    would leave the other entries naming readers the operator did not ask for,
    under keys that describe them - and picking entry 0 silently would be
    Distill choosing which endpoint the flag meant. Against a one-entry chain
    there is nothing to choose, so it behaves as it always did.
    """
    _two_entry_chain(tmp_path)

    with pytest.raises(DistillError) as refusal:
        local_vision_config_from_args({"local_vision_model": "qwen3-vl:4b"}, tmp_path)
    assert refusal.value.code == "E_BAD_OPTIONS"

    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {"endpoints": [{"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"}]}
        )
    )
    one_entry = local_vision_config_from_args({"local_vision_model": "qwen3-vl:4b"}, tmp_path)
    assert [entry.model for entry in one_entry.endpoints or ()] == ["qwen3-vl:4b"]


def test_both_flags_together_replace_the_chain(tmp_path: Path) -> None:
    """Naming a model *and* an address names one endpoint completely.

    There is nothing ambiguous left: the operator has said which reader, at
    which address. So the chain is replaced rather than edited - a run told to
    use this endpoint should not still be carrying three others it may fall
    through to.
    """
    _two_entry_chain(tmp_path)

    config = local_vision_config_from_args(
        {"local_vision_model": "qwen3-vl:4b", "local_vision_base_url": "http://127.0.0.1:8200/v1"},
        tmp_path,
    )

    assert [(entry.model, entry.base_url) for entry in config.endpoints or ()] == [
        ("qwen3-vl:4b", "http://127.0.0.1:8200/v1")
    ]


def _undeclared_two_entry_chain(tmp_path: Path) -> None:
    """A file chain of loopback entries nobody declared (ADR-0009's hole).

    Different models, because (model, non-local) is an entry's identity: two
    same-model entries both carrying the declaration would collide once the
    flag declares them, and that refusal is P3-D-020's to make, not this
    test's to dodge around.
    """
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:8000/v1"},
                    {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:17501/v1"},
                ]
            }
        )
    )


def test_the_forwards_off_machine_flag_reaches_every_entry_of_a_chain(
    tmp_path: Path,
) -> None:
    """ADR-0009's flag against an explicit chain: the override must land on
    the entries, not on the top-level config the chain never reads.

    The model and address overrides are handled where chains are decided
    (`_chain_after_overrides`); every other override lands on the top-level
    config, which an explicit `endpoints` chain ignores. Left there,
    `--local-vision-forwards-off-machine` against undeclared entries would
    publish the undeclared bundle key with no disclosure - and the operator
    said declared. So the flag wins over the file for every entry the run
    could select, and the fold follows: the same chain, flag versus no flag,
    publishes a non-local bundle under its own key.
    """
    from distill.options import DistillOptions
    from distill.vision_chain import resolve_chain

    _undeclared_two_entry_chain(tmp_path)

    undeclared = local_vision_config_from_args({}, tmp_path)
    declared = local_vision_config_from_args({"local_vision_forwards_off_machine": True}, tmp_path)

    assert [entry.forwards_off_machine for entry in undeclared.endpoints or ()] == [False, False]
    assert [entry.forwards_off_machine for entry in declared.endpoints or ()] == [True, True]

    undeclared_won = resolve_chain(
        DistillOptions(),
        undeclared.endpoints or (),
        "local",
        cached=lambda key: None,
        probe=lambda config: True,
    )
    declared_won = resolve_chain(
        DistillOptions(),
        declared.endpoints or (),
        "local",
        cached=lambda key: None,
        probe=lambda config: True,
    )

    assert undeclared_won.options.cache_payload("local")["local_vision_non_local"] is False
    assert declared_won.options.cache_payload("local")["local_vision_non_local"] is True
    assert undeclared_won.opts_hash != declared_won.opts_hash


def test_the_no_forwards_off_machine_flag_clears_a_files_declared_entries(
    tmp_path: Path,
) -> None:
    """The flag is an override in both directions: `--no-` must clear a
    file's declarations on every entry, not merely fail to add its own - an
    operator who withdrew a proxy declaration and left the file untouched
    has said local, and the run they get has to say it too."""
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "forwards_off_machine": True,
                    },
                    {
                        "model": "qwen3-vl:32b",
                        "base_url": "http://127.0.0.1:17501/v1",
                        "forwards_off_machine": True,
                    },
                ]
            }
        )
    )

    config = local_vision_config_from_args({"local_vision_forwards_off_machine": False}, tmp_path)

    assert [entry.forwards_off_machine for entry in config.endpoints or ()] == [False, False]


def test_the_forwards_off_machine_flag_honours_the_endpoint_override_rules(
    tmp_path: Path,
) -> None:
    """The declaration rides the chain rules the model and address set
    (P3-D-016), it does not rewrite them: an address-only override still
    moves entry 0 and leaves the rest, and both endpoint flags together still
    replace the chain - with the declaration on the one entry that remains,
    which the top-level path already carried."""
    _two_entry_chain(tmp_path)

    moved = local_vision_config_from_args(
        {
            "local_vision_base_url": "http://127.0.0.1:8100/v1",
            "local_vision_forwards_off_machine": True,
        },
        tmp_path,
    )
    assert [(entry.model, entry.base_url) for entry in moved.endpoints or ()] == [
        ("qwen3-vl:8b", "http://127.0.0.1:8100/v1"),
        ("qwen3-vl:32b", "http://127.0.0.1:9000/v1"),
    ]
    assert [entry.forwards_off_machine for entry in moved.endpoints or ()] == [True, True]

    replaced = local_vision_config_from_args(
        {
            "local_vision_model": "qwen3-vl:4b",
            "local_vision_base_url": "http://127.0.0.1:8200/v1",
            "local_vision_forwards_off_machine": True,
        },
        tmp_path,
    )
    assert [(entry.model, entry.base_url) for entry in replaced.endpoints or ()] == [
        ("qwen3-vl:4b", "http://127.0.0.1:8200/v1")
    ]
    assert [entry.forwards_off_machine for entry in replaced.endpoints or ()] == [True]


def test_per_call_local_vision_model_override(tmp_path: Path) -> None:
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps({"model": "qwen3-vl:32b", "caption_frames": True})
    )

    config = local_vision_config_from_args(
        {"local_vision_model": "qwen3-vl:8b", "caption_frames": "false"},
        tmp_path,
    )

    assert config.model == "qwen3-vl:8b"
    assert config.caption_frames is False


def test_probe_hits_models_endpoint_with_configured_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = FakeRapidMlx(models=["other-model", DEFAULT_MODEL])
    config = LocalVisionConfig(
        base_url="http://127.0.0.1:49181/v1",
        model=DEFAULT_MODEL,
        timeout_sec=12,
    )

    probe = probe_rapid_mlx_availability(config, requestor=server)

    assert server.calls == [
        {"method": "GET", "url": "http://127.0.0.1:49181/v1/models", "body": None, "timeout": 12}
    ]
    assert probe.available is True
    assert probe.backend == "rapid-mlx"
    assert probe.model == DEFAULT_MODEL
    assert probe.base_url == "http://127.0.0.1:49181/v1"
    assert probe.code == "local_vision_available"
    assert probe.detail["served_models"] == ["other-model", DEFAULT_MODEL]


def test_probe_reports_unavailable_when_server_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LocalVisionConfig()

    probe = probe_rapid_mlx_availability(
        config,
        requestor=FakeRapidMlx(models_error=urllib.error.URLError("connection refused")),
    )

    assert probe.available is False
    assert probe.code == "local_vision_rapid_mlx_unavailable"
    assert "connection refused" in probe.detail["error"]


def test_probe_reports_model_unavailable_when_model_not_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Since M2.4 (D-008) an unlisted model alone does not hard-skip: the
    probe attempts a completion, and only that attempt failing too makes the
    model unavailable."""
    config = LocalVisionConfig(model="qwen3-vl:32b")

    probe = probe_rapid_mlx_availability(
        config,
        requestor=FakeRapidMlx(
            models=["other"], chat_error=RuntimeError("HTTP 404: model not found")
        ),
    )

    assert probe.available is False
    assert probe.code == "local_vision_model_unavailable"
    assert probe.detail["configured_model"] == "qwen3-vl:32b"
    assert probe.detail["served_models"] == ["other"]
    assert "404" in probe.detail["completion_error"]


def test_probe_reports_malformed_models_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Since the Phase 2 landing review, a bad /models answer no longer vetoes
    the endpoint (many providers serve no catalog): the catalog becomes
    advisory-absent and the attempted completion decides. Both failing is
    what reports unavailable."""
    probe = probe_rapid_mlx_availability(
        LocalVisionConfig(),
        requestor=FakeRapidMlx(
            models_error=ValueError("non-JSON response"),
            chat_error=RuntimeError("HTTP 404: no completions either"),
        ),
    )

    assert probe.available is False
    assert probe.code == "local_vision_model_unavailable"

    working = probe_rapid_mlx_availability(
        LocalVisionConfig(),
        requestor=FakeRapidMlx(models_error=ValueError("non-JSON response"), chat_content="pong"),
    )

    assert working.available is True
    assert working.detail["model_not_listed"] is True


def test_probe_reports_timeout() -> None:
    config = LocalVisionConfig()

    probe = probe_rapid_mlx_availability(
        config, requestor=FakeRapidMlx(models_error=TimeoutError("timed out"))
    )

    assert probe.available is False
    assert probe.code == "local_vision_timeout"


def test_unsupported_backend_is_rejected() -> None:
    probe = probe_local_vision(LocalVisionConfig(backend="ollama"))

    assert probe.available is False
    assert probe.code == "local_vision_backend_unsupported"


def test_rapid_mlx_backend_is_accepted_by_options() -> None:
    options = resolve_run_config({"local_vision_backend": "rapid-mlx"}).options

    assert options.local_vision_backend == "rapid-mlx"


def test_non_rapid_mlx_backend_is_rejected_by_options() -> None:
    with pytest.raises(DistillError, match="must be 'rapid-mlx'"):
        resolve_run_config({"local_vision_backend": "ollama"})


def test_config_dir_env_overrides_a_config_planted_under_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Hermeticity: the autouse fixture's DISTILL_CONFIG_DIR beats the real HOME.

    The suite pins DISTILL_CONFIG_DIR at an empty throwaway directory precisely so
    a developer's ~/.distill config cannot steer a test run. This asserts that
    precedence explicitly - DEFAULT_MODEL alone would be true for the wrong reason.
    """
    home_config_dir = tmp_path / ".distill"
    home_config_dir.mkdir()
    (home_config_dir / "distill.local-vision.json").write_text(
        json.dumps({"model": "mlx-community/non-default-model"})
    )
    monkeypatch.setenv("HOME", str(tmp_path))

    hermetic_config_dir = Path(os.environ["DISTILL_CONFIG_DIR"])

    assert hermetic_config_dir != home_config_dir
    assert config_dir() == hermetic_config_dir
    assert resolve_run_config({}).options.local_vision_model == DEFAULT_MODEL


def test_config_dir_falls_back_to_home_when_env_var_is_unset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The HOME fallback the hermeticity fixture deliberately overrides still works.

    Without DISTILL_CONFIG_DIR, ``config_dir()`` resolves ``~/.distill``, so a
    config living there is read. This is the assertion that catches a regression
    in the fallback; the hermeticity test above cannot, because its env var wins.
    """
    home_config_dir = tmp_path / ".distill"
    home_config_dir.mkdir()
    configured_model = "mlx-community/non-default-model"
    assert configured_model != DEFAULT_MODEL
    (home_config_dir / "distill.local-vision.json").write_text(
        json.dumps({"model": configured_model})
    )
    monkeypatch.delenv("DISTILL_CONFIG_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))

    assert config_dir() == home_config_dir
    assert resolve_run_config({}).options.local_vision_model == configured_model


def test_local_vision_diagnostics_describe_rapid_mlx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_probe(config: LocalVisionConfig) -> LocalVisionProbe:
        return LocalVisionProbe(
            available=False,
            backend=config.backend,
            model=config.model,
            base_url=config.base_url,
            code="local_vision_rapid_mlx_unavailable",
            message="missing",
            detail={},
        )

    monkeypatch.setattr("distill.pipeline.probe_local_vision", fake_probe)

    diagnostics = local_vision_diagnostics({})
    options = resolve_run_config({}).options

    assert diagnostics["setup_command"] == f"rapid-mlx serve {DEFAULT_MODEL}"
    assert options.local_vision_model == DEFAULT_MODEL
    assert "127.0.0.1:8000" in diagnostics["rapid_mlx_note"]
    assert diagnostics["probe"]["backend"] == "rapid-mlx"
    assert "release_warning" not in diagnostics


@pytest.mark.parametrize(
    "supplied",
    [
        pytest.param(float("inf"), id="inf"),
        pytest.param(float("-inf"), id="-inf"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(True, id="true"),
        pytest.param(1e300, id="finite_but_past_what_a_socket_holds"),
    ],
)
def test_a_vision_timeout_no_socket_can_take_is_answered_by_the_default(
    supplied: object,
    tmp_path: Path,
) -> None:
    """A config *file* naming an unusable timeout gets the default, not a refusal.

    `_coerce_float` is the config layer's door, and its whole contract is to
    answer an unusable number with the default rather than refuse it - which is
    what a config file should do, since a file nobody is looking at should not
    stop a run. It admitted `inf` because `inf > 0`, so the number travelled all
    the way into `socket.settimeout` and came back as `OverflowError: timestamp
    out of range for platform time_t`.

    `inf` is not the only number a socket cannot take, which is why the bound
    here is the socket's own: a timeout is nanoseconds in a signed 64-bit
    integer, so `1e300` is finite, positive, and just as much an
    `OverflowError`. `nan` and `true` are the same door from the other side: a
    NaN timeout is a comparison that always answers no, and a config file saying
    `"timeout_sec": true` is not a one-second timeout.

    Driven through the file, deliberately. The *override* door - the flag an
    operator typed - refuses these instead of coercing them, because a command
    that reports what your arguments resolve to must not answer a rejected
    argument by printing the default as though it were in force. That half is
    `test_a_diagnostics_timeout_outside_the_domain_is_refused_like_a_run_path`,
    and the two doors are the recorded scoping rather than an inconsistency.
    """
    (tmp_path / "distill.local-vision.json").write_text(json.dumps({"timeout_sec": supplied}))

    config = load_local_vision_config(tmp_path)

    assert config.timeout_sec == DEFAULT_TIMEOUT_SEC


def test_interpret_image_returns_structured_result(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    server = FakeRapidMlx(
        chat_content=_frame_json(
            verbatim_text="Quarterly revenue",
            text_confidence="high",
            frame_kind="slide",
        )
    )
    config = LocalVisionConfig()

    result = _interpret_with_rapid_mlx(config, image, "Interpret.", "technical", requestor=server)

    request = server.calls[0]
    assert request["method"] == "POST"
    assert request["url"] == f"{config.base_url}/chat/completions"
    assert request["body"]["model"] == config.model
    assert request["body"]["temperature"] == 0
    assert request["body"]["response_format"] == {"type": "json_object"}
    # The image is sent as a base64 data URI in an image_url content part.
    content = request["body"]["messages"][0]["content"]
    assert any(
        part.get("type") == "image_url"
        and part["image_url"]["url"].startswith("data:image/png;base64,")
        for part in content
    )
    assert result.backend == "rapid-mlx"
    assert result.verbatim_text == "Quarterly revenue"
    assert result.text_confidence == "high"
    assert result.frame_kind == "slide"


def test_the_boundary_survives_from_the_frame_to_the_request_body(tmp_path: Path) -> None:
    """R-28 asserted where the model actually reads it, not where it is built.

    `vision_prompts` can delimit **extracted text** perfectly and the model
    still receive none of it: the interpreter has to pass the frame's text to
    the builder, and the request assembly has to carry the built prompt through
    rather than replace it. Both links are checked here against one hostile
    frame, because a boundary tested only at the builder is a boundary that
    would survive `local_vision` dropping it.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    payload = attack("frame")
    sent: dict[str, str] = {}

    def capture(
        config: LocalVisionConfig,
        image_path: Path,
        prompt: str,
        *,
        prompt_profile: str = "technical",
    ) -> tuple[Interpretation, None]:
        sent["prompt"] = prompt
        return Interpretation(backend=config.backend, prompt_profile=prompt_profile), None

    interpreter = FrameInterpreter(
        LocalVisionConfig(), probe=_available_probe, try_interpret=capture
    )
    interpreter.interpret([_frame(1, image, extracted_text=payload)])

    server = FakeRapidMlx(chat_content=_frame_json(verbatim_text="", text_confidence="none"))
    _interpret_with_rapid_mlx(
        LocalVisionConfig(), image, sent["prompt"], "technical", requestor=server
    )
    text = next(
        part["text"]
        for part in server.calls[0]["body"]["messages"][0]["content"]
        if part.get("type") == "text"
    )

    assert_delimited(text, payload, SENTINEL)


def test_interpret_image_retries_past_one_malformed_response(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    attempts = {"n": 0}

    def requestor(*, method: str, url: str, body: Any = None, timeout: float = 30.0) -> Any:
        if not url.rstrip("/").endswith("/chat/completions"):
            return _models_body(DEFAULT_MODEL)
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _chat_envelope("not json at all")
        return _chat_envelope(_frame_json(verbatim_text="Hello", text_confidence="high"))

    result = _interpret_with_rapid_mlx(
        LocalVisionConfig(), image, "Interpret.", "technical", requestor=requestor
    )

    assert attempts["n"] == 2
    assert result.verbatim_text == "Hello"


def test_interpret_image_reports_unreachable_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    # The probe succeeds (server up, model served); generation then fails to
    # connect, which must surface as a transport-unavailable warning.
    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("connection refused")),
    )

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_rapid_mlx_unavailable"


def test_interpret_image_reports_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("timed out")),
    )

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_timeout"


def test_interpret_image_malformed_response_returns_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    # Probe succeeds; the chat completion returns a body whose content is not
    # valid JSON, so both retry attempts are exhausted -> malformed response.
    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda method, url, body=None, timeout_sec=30.0, **_: (
            _models_body(DEFAULT_MODEL)
            if url.rstrip("/").endswith("/models")
            else _chat_envelope("definitely not json")
        ),
    )

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_malformed_response"


@pytest.mark.parametrize("status", [400, 404])
def test_a_refused_completion_is_reported_as_refused_not_malformed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
) -> None:
    """The finding this fixes: LM Studio answers HTTP 400 to
    `response_format: {"type": "json_object"}`, and a 404 names a model the
    endpoint does not know. Neither is malformed JSON - nothing was parsed -
    so neither may be reported as it. The warning names the status, says the
    endpoint refused the request, and carries the bounded preview of the
    endpoint's reason beside the sanitized URL.
    """
    from email.message import Message

    attempts: list[str] = []

    class _RefusingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            attempts.append(request.full_url)
            raise urllib.error.HTTPError(
                request.full_url,
                status,
                "refused",
                Message(),
                io.BytesIO(b'{"error": "response_format json_object not supported"}'),
            )

    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    monkeypatch.setattr("distill.rapid_mlx._OPENER", _RefusingOpener())

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_request_refused"
    assert f"HTTP {status}" in warning["message"]
    assert "refused the request" in warning["message"]
    assert "malformed" not in warning["message"]
    # The sanitized URL (authority only) and the bounded preview of the body.
    assert "127.0.0.1:8000" in warning["message"]
    assert "chat/completions" not in warning["message"]
    assert "response_format json_object not supported" in warning["message"]
    # A refusal raises out of the attempt loop on the first answer: retrying
    # an endpoint that refused the request's shape is the same refusal again.
    assert attempts == [f"{DEFAULT_LOCAL_VISION_BASE_URL}/chat/completions"]


def test_a_refusal_never_echoes_an_error_body_on_an_authenticated_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The bounded-preview rule the refusal inherits from the error path it
    replaces: on an authenticated request the body is withheld, because a
    server that echoes the Authorization header into its error body would
    otherwise reflect the credential into diagnostics. The status and the
    refusal still surface."""
    from dataclasses import replace
    from email.message import Message

    from distill.rapid_mlx import SecretCredential

    class _RefusingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            raise urllib.error.HTTPError(
                request.full_url,
                400,
                "bad request",
                Message(),
                io.BytesIO(b"sk-refusal-secret echoed back"),
            )

    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    monkeypatch.setattr("distill.rapid_mlx._OPENER", _RefusingOpener())
    config = replace(LocalVisionConfig(), credential=SecretCredential("sk-refusal-secret"))

    result, warning = try_interpret_image(config, image, "Interpret.", prompt_profile="technical")

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_request_refused"
    assert "HTTP 400" in warning["message"]
    surface = json.dumps(warning)
    assert "sk-refusal-secret" not in surface
    assert "echoed back" not in surface
    assert "withheld" in warning["message"]


def test_a_success_body_that_is_not_json_still_reports_malformed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The other side of the split, at the transport: a 200 whose body is not
    JSON at all remains the malformed-response finding it always was."""

    class _ServingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            return io.BytesIO(b"<html>definitely not json</html>")

    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    monkeypatch.setattr("distill.rapid_mlx._OPENER", _ServingOpener())

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_malformed_response"


def test_a_models_http_error_stays_advisory_and_the_completion_decides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-008, held where a refusal could eat it: a `/models` that answers an
    HTTP error is advisory, not a verdict, so the attempted completion
    decides - and decides "available" here. Classifying 4xx completions as
    refusals changed nothing on this path."""
    from email.message import Message

    class _ModelsRefusingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            if request.full_url.endswith("/models"):
                raise urllib.error.HTTPError(
                    request.full_url, 400, "bad request", Message(), io.BytesIO(b"no catalog")
                )
            return io.BytesIO(json.dumps(_chat_envelope("pong")).encode())

    monkeypatch.setattr("distill.rapid_mlx._OPENER", _ModelsRefusingOpener())

    probe = probe_rapid_mlx_availability(LocalVisionConfig())

    assert probe.available is True
    assert probe.detail["model_not_listed"] is True


def test_a_refused_probe_completion_is_its_own_event_not_a_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 404 the bug report names, one step earlier: the model is not in the
    catalog, the probe's attempted completion is refused with a 404, and the
    probe reports the refusal itself - with the status - rather than folding
    it into `local_vision_model_unavailable`, which would hide the one cause
    the operator can act on."""
    from email.message import Message

    class _CompletionRefusingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            if request.full_url.endswith("/models"):
                return io.BytesIO(json.dumps(_models_body("other-model")).encode())
            raise urllib.error.HTTPError(
                request.full_url, 404, "not found", Message(), io.BytesIO(b"model not found")
            )

    monkeypatch.setattr("distill.rapid_mlx._OPENER", _CompletionRefusingOpener())

    probe = probe_rapid_mlx_availability(LocalVisionConfig(model="qwen3-vl:32b"))

    assert probe.available is False
    assert probe.code == "local_vision_request_refused"
    assert probe.detail["status"] == 404
    assert probe.detail["completion_code"] == "local_vision_request_refused"
    assert "HTTP 404" in probe.message


def test_a_refusal_degrades_only_its_frame_and_the_run_keeps_reading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """D-008's per-frame rule, held where the old placement broke it: an
    endpoint that 400s one frame's image content part is out of profile *for
    that frame*, so that frame degrades to OCR-only while the frames around
    it keep their readings. A refusal arrived as a response - evidence the
    transport works, not that it failed - so it resets the breaker's tally
    and never opens it: every keyframe is still attempted."""
    from distill.rapid_mlx import REQUEST_REFUSED_CODE, HttpRequestRefused

    for index in range(3):
        (tmp_path / f"frame{index}.png").write_bytes(b"png")
    attempts: list[str] = []

    def fake_urlopen(
        method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
    ) -> Any:
        attempts.append(url)
        text = next(
            part["text"] for part in body["messages"][0]["content"] if part.get("type") == "text"
        )
        if "frame1" in text:
            raise HttpRequestRefused(
                400,
                "Local vision endpoint refused the request (HTTP 400 from "
                "http://127.0.0.1:8000): image content part not supported; "
                "continuing with OCR-only output.",
                {
                    "status": 400,
                    "url": "http://127.0.0.1:8000",
                    "body_preview": "image content part not supported",
                },
            )
        if "frame0" in text:
            return _chat_envelope(_frame_json(visual_summary="chart read from frame0"))
        return _chat_envelope(_frame_json(visual_summary="chart read from frame2"))

    monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

    interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe, debug=True)
    frames, warnings = interpreter.interpret(
        [
            _frame(index + 1, tmp_path / f"frame{index}.png", extracted_text=f"frame{index}")
            for index in range(3)
        ]
    )

    # The breaker never opened: all three keyframes were attempted.
    assert len(attempts) == 3
    assert interpreter.debug_info()["breaker"]["open"] is False
    assert BREAKER_WARNING_CODE not in {w["code"] for w in warnings}
    # The refused frame degraded; the frames around it kept their readings.
    assert _summary(frames[0]) == "chart read from frame0"
    assert frames[1].reading is None
    assert frames[1].extracted_text == "frame1"
    assert _summary(frames[2]) == "chart read from frame2"
    # Exactly the one per-frame refusal warning, naming the refusal.
    [refusal_warning] = [w for w in warnings if w["code"] == REQUEST_REFUSED_CODE]
    assert "refused the request" in refusal_warning["message"]
    assert "HTTP 400" in refusal_warning["message"]


def test_a_refusal_on_every_frame_degrades_each_frame_and_the_run_completes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The config-level refusal (LM Studio's 400 to `response_format`) from
    end to end: the endpoint refuses every keyframe, so every keyframe
    degrades to OCR-only, the warnings name the refusal (one record, its
    `occurrences` counting every refused keyframe), the run completes with
    all its frames, and the breaker - whose tally a refusal resets - never
    opens."""
    from distill.rapid_mlx import REQUEST_REFUSED_CODE, HttpRequestRefused

    for index in range(3):
        (tmp_path / f"frame{index}.png").write_bytes(b"png")
    attempts: list[str] = []

    def fake_urlopen(
        method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
    ) -> Any:
        attempts.append(url)
        raise HttpRequestRefused(
            400,
            "Local vision endpoint refused the request (HTTP 400 from "
            "http://127.0.0.1:8000): response_format not supported; continuing "
            "with OCR-only output.",
            {
                "status": 400,
                "url": "http://127.0.0.1:8000",
                "body_preview": "response_format not supported",
            },
        )

    monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

    interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe, debug=True)
    frames, warnings = interpreter.interpret(
        [
            _frame(index + 1, tmp_path / f"frame{index}.png", extracted_text=f"frame{index}")
            for index in range(3)
        ]
    )

    # Every keyframe paid for its own answer: none was skipped by a breaker.
    assert len(attempts) == 3
    assert len(frames) == 3
    assert interpreter.debug_info()["breaker"]["open"] is False
    assert BREAKER_WARNING_CODE not in {w["code"] for w in warnings}
    # Each frame degraded, kept its OCR text, and says why it has no reading.
    # One warning record names the refusal for all three frames: repeats fold
    # into `occurrences`, one per refused keyframe.
    [refusal_warning] = [w for w in warnings if w["code"] == REQUEST_REFUSED_CODE]
    assert refusal_warning["occurrences"] == 3
    for frame in frames:
        assert frame.reading is None
        assert frame.extracted_text.startswith("frame")
        assert frame.grounding is not None
        assert frame.grounding.get("level") == UNGROUNDED
    assert "refused the request" in refusal_warning["message"]
    assert "HTTP 400" in refusal_warning["message"]


def test_a_refused_frame_carries_the_ungrounded_assessment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FRAME_READ_FAILURE_CODES membership: a refused keyframe ends with no
    reading, so it carries the explicit ungrounded assessment like any other
    frame the model produced no usable output for."""
    from distill.rapid_mlx import HttpRequestRefused

    (tmp_path / "frame0.png").write_bytes(b"png")

    def fake_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        raise HttpRequestRefused(
            404,
            "Local vision endpoint refused the request (HTTP 404 from "
            "http://127.0.0.1:8000); continuing with OCR-only output.",
            {"status": 404, "url": "http://127.0.0.1:8000"},
        )

    monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

    interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
    frames, _warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

    assert frames[0].reading is None
    assert frames[0].grounding is not None
    assert frames[0].grounding.get("level") == UNGROUNDED


def test_interpretation_parser_accepts_fenced_or_prefaced_json() -> None:
    payload = {
        "visual_summary": "A chart",
        "detected_elements": ["bar"],
        "interpretation": "Growth increases.",
        "uncertainty": "Low",
    }

    assert parse_interpretation_json(f"```json\n{json.dumps(payload)}\n```") == payload
    assert parse_interpretation_json(f"Here is the result:\n{json.dumps(payload)}") == payload


def test_an_empty_object_is_rejected_rather_than_counted_as_an_interpretation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R-39: `{}` is a malformed response, not a reading of the keyframe.

    A server that is up and answers `{}` for every **keyframe** is otherwise
    indistinguishable from a working one: the parser hands back a dict, the
    interpret path builds an all-empty **interpretation** from it, and the run
    reports a reading it does not have.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda method, url, body=None, timeout_sec=30.0, **_: (
            _models_body(DEFAULT_MODEL)
            if url.rstrip("/").endswith("/models")
            else _chat_envelope("{}")
        ),
    )

    assert parse_interpretation_json("{}") is None
    assert parse_interpretation_json("Here is the result:\n{}") is None

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_malformed_response"


def test_a_payload_needs_one_non_empty_substantive_field(tmp_path: Path) -> None:
    """R-39: metadata is not content, and whitespace is not content.

    Each field that carries what the model saw admits the payload on its own;
    a payload holding only the fields that describe a reading - its kind, its
    confidence, its hedge - describes nothing, and neither does one whose
    substantive fields are blank, whitespace, or an empty list.
    """
    for field_name, value in (
        ("visual_summary", "A line chart"),
        ("interpretation", "Values rise over time."),
        ("detected_elements", ["axis"]),
        ("verbatim_text", "Quarterly revenue"),
    ):
        assert parse_interpretation_json(json.dumps({field_name: value})) == {field_name: value}

    metadata_only = {
        "frame_kind": "slide",
        "text_confidence": "high",
        "uncertainty": "The axis labels are small.",
    }
    assert parse_interpretation_json(json.dumps(metadata_only)) is None

    blank = {
        "visual_summary": "   ",
        "interpretation": "",
        "detected_elements": ["", "  \t"],
        "verbatim_text": "\n",
        "frame_kind": "slide",
        "text_confidence": "high",
    }
    assert parse_interpretation_json(json.dumps(blank)) is None

    # A substantive field of the wrong type carries nothing either.
    assert parse_interpretation_json(json.dumps({"detected_elements": "axis"})) is None
    assert parse_interpretation_json(json.dumps({"visual_summary": {}})) is None


def test_the_response_summary_does_not_claim_an_empty_interpretation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R-39: the run's own count of readings excludes the ones that are empty.

    Two **keyframes**, one answered with a reading and one answered `{}`. The
    interpreted count is what a caller reads to know how much of the run the
    vision pass actually covered, so it must say one.
    """
    for index in range(2):
        (tmp_path / f"frame{index}.png").write_bytes(b"png")

    def fake_urlopen(
        method: str,
        url: str,
        body: Any = None,
        timeout_sec: float = 30.0,
        **_: Any,
    ) -> Any:
        if url.rstrip("/").endswith("/models"):
            return _models_body(DEFAULT_MODEL)
        text = next(
            part["text"] for part in body["messages"][0]["content"] if part.get("type") == "text"
        )
        content = _frame_json(verbatim_text="frame0", text_confidence="high")
        return _chat_envelope(content if "frame0" in text else "{}")

    monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

    interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe, debug=True)
    frames, warnings = interpreter.interpret(
        [
            _frame(index + 1, tmp_path / f"frame{index}.png", extracted_text=f"frame{index}")
            for index in range(2)
        ]
    )

    debug_info = interpreter.debug_info()
    assert debug_info["interpreted_count"] == 1
    assert debug_info["warning_counts"]["local_vision_malformed_response"] == 1
    assert frames[0].reading is not None
    assert frames[1].reading is None
    assert [w["code"] for w in warnings] == ["local_vision_malformed_response"]
    complete = next(
        event for event in debug_info["trace_events"] if event["event"] == "interpret.complete"
    )
    assert complete["detail"]["interpreted_frames"] == 1


def test_a_reading_that_says_nothing_is_neither_carried_nor_counted(tmp_path: Path) -> None:
    """R-39 one step past the parser, where a reading arrives already built.

    The transport path rejects an empty payload, but the interpreter counted a
    frame as interpreted whenever a reading object came back at all. An
    `Interpretation` holding nothing but its backend is the same non-answer with
    a dataclass around it, and a **frame artifact** that carried it would make
    `render` announce a visual interpretation with nothing under the heading.

    It is the *same* non-answer, so it takes the same route out: the
    malformed-response **warning**, the `UNGROUNDED` assessment saying the
    model produced no usable output, and a breaker that counts it as a
    delivered response. Dropping it silently left a frame whose reading was
    discarded looking, from every seam, exactly like a frame the vision pass
    read successfully and had nothing to remark on.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    def empty_reading(
        config: LocalVisionConfig,
        image_path: Path,
        _prompt: str,
        *,
        prompt_profile: str = "technical",
    ) -> tuple[Interpretation, None]:
        return (
            Interpretation(
                backend=config.backend,
                model=config.model,
                prompt_profile=prompt_profile,
                frame_kind="slide",
                text_confidence="high",
                uncertainty="   ",
            ),
            None,
        )

    interpreter = FrameInterpreter(
        LocalVisionConfig(), probe=_available_probe, try_interpret=empty_reading
    )

    frames, warnings = interpreter.interpret([_frame(1, image, extracted_text="Hello")])

    assert frames[0].reading is None
    assert [w["code"] for w in warnings] == ["local_vision_malformed_response"]
    assert interpreter.debug_info()["interpreted_count"] == 0
    # The frame says why it has no reading, rather than looking like a frame
    # that had nothing to say.
    assert frames[0].grounding is not None
    assert frames[0].grounding["level"] == UNGROUNDED
    assert "no usable output" in frames[0].grounding["reason"]
    # A response arrived, so the breaker takes it as evidence the transport
    # works: it is not a consecutive transport failure and it clears the tally.
    assert interpreter.debug_info()["breaker"]["transport_failures"] == 0


def test_a_truncated_json_body_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R-39: a body that stops mid-value is malformed at either layer.

    A server killed mid-write truncates the HTTP body; a model that runs out of
    output budget truncates the JSON it was asked for. Both must reach the
    malformed-response **warning** and neither may raise or be counted.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    truncated = '{"visual_summary": "A line ch'

    assert parse_interpretation_json(truncated) is None

    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda method, url, body=None, timeout_sec=30.0, **_: (
            _models_body(DEFAULT_MODEL)
            if url.rstrip("/").endswith("/models")
            else _chat_envelope(truncated)
        ),
    )

    result, warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_malformed_response"

    # The same shape one layer down: the HTTP body itself ends mid-value, so no
    # envelope is ever parsed. The stub above has to come off first, or the real
    # decode this half is about never runs.
    monkeypatch.undo()
    monkeypatch.setattr(
        "distill.rapid_mlx._OPENER",
        _FakeOpener(b'{"choices": [{"message": {"content": "'),
    )

    body_result, body_warning = try_interpret_image(
        LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
    )

    assert body_result is None
    assert body_warning is not None
    assert body_warning["code"] == "local_vision_malformed_response"


class _FakeHttpResponse:
    """The minimum of an ``http.client.HTTPResponse`` that ``_urlopen_json`` uses."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            chunk, self._offset = self._payload[self._offset :], len(self._payload)
            return chunk
        chunk = self._payload[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk

    read1 = read


class _FakeOpener:
    """Stands in for the vision client's opener, serving one canned response.

    The opener and not ``urllib.request.urlopen``: the client opens through its
    own opener now, the one built without redirect following (R-43).
    """

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def open(self, request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        return _FakeHttpResponse(self._payload)


def test_interpret_image_cancel_returns_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    # Generation is the only network call on the interpret path (interpret_image
    # no longer probes); raising KeyboardInterrupt there exercises the cancel path.
    monkeypatch.setattr(
        "distill.rapid_mlx._urlopen_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )

    result, warning = try_interpret_image(LocalVisionConfig(), image, "Interpret.")

    assert result is None
    assert warning is not None
    assert warning["code"] == "local_vision_cancelled"


def _available_probe(config: LocalVisionConfig) -> LocalVisionProbe:
    return LocalVisionProbe(
        available=True,
        backend=config.backend,
        model="Qwen3-VL-8B-8bit",
        base_url=config.base_url,
        code="local_vision_available",
        message="available",
        detail={},
    )


def test_frame_interpreter_debug_info_tracks_run_state(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")

    def fake_try_interpret(
        config: LocalVisionConfig,
        image_path: Path,
        _prompt: str,
        *,
        prompt_profile: str = "technical",
    ) -> tuple[Interpretation, None]:
        return (
            Interpretation(
                visual_summary=f"summary for {image_path.name}",
                detected_elements=("caption",),
                interpretation="A readable caption.",
                uncertainty="Low",
                backend=config.backend,
                model=config.model,
                prompt_profile=prompt_profile,
                verbatim_text="Hello",
                text_confidence="high",
            ),
            None,
        )

    interpreter = FrameInterpreter(
        LocalVisionConfig(),
        probe=_available_probe,
        try_interpret=fake_try_interpret,
        debug=True,
    )

    frames, warnings = interpreter.interpret([_frame(1, image, extracted_text="Hello")])

    assert warnings == []
    reading = frames[0].reading
    assert reading is not None
    assert reading.visual_summary == "summary for frame.png"
    debug_info = interpreter.debug_info()
    assert debug_info["backend"] == "rapid-mlx"
    assert debug_info["last_probe"] == {
        "available": True,
        "code": "local_vision_available",
        "model": "Qwen3-VL-8B-8bit",
    }
    assert debug_info["frame_count"] == 1
    assert debug_info["interpreted_count"] == 1
    assert debug_info["max_parallel"] == 1
    assert debug_info["warning_counts"] == {}
    assert debug_info["trace_events"] == [
        {"event": "interpret.start", "detail": {"frames": 1, "backend": "rapid-mlx"}},
        {"event": "interpret.pool", "detail": {"frames": 1, "max_parallel": 1}},
        {
            "event": "frame.start",
            "detail": {"index": 1, "path": str(image), "has_extracted_text": True},
        },
        {
            "event": "frame.complete",
            "detail": {"index": 1, "interpreted": True, "warning_code": None},
        },
        {
            "event": "interpret.complete",
            "detail": {
                "frames": 1,
                "interpreted_frames": 1,
                "warnings": 0,
                "warning_occurrences": 0,
            },
        },
    ]


def test_frame_interpreter_caps_pool_at_configured_max_parallel(tmp_path: Path) -> None:
    import threading
    import time

    for index in range(4):
        (tmp_path / f"frame{index}.png").write_bytes(b"png")

    active = 0
    peak = 0
    lock = threading.Lock()

    def fake_try_interpret(
        config: LocalVisionConfig,
        image_path: Path,
        _prompt: str,
        *,
        prompt_profile: str = "technical",
    ) -> tuple[Interpretation, None]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return (
            Interpretation(
                visual_summary=image_path.name,
                detected_elements=(),
                interpretation="ok",
                uncertainty="Low",
                backend=config.backend,
                model=config.model,
                prompt_profile=prompt_profile,
            ),
            None,
        )

    interpreter = FrameInterpreter(
        LocalVisionConfig(),
        probe=_available_probe,
        try_interpret=fake_try_interpret,
        max_parallel=2,
    )

    frames = [
        # Image text grounds the interpretation so no extraneous warnings appear.
        _frame(index + 1, tmp_path / f"frame{index}.png", extracted_text=f"frame{index}")
        for index in range(4)
    ]
    interpreted, _ = interpreter.interpret(frames)

    assert len(interpreted) == 4
    # Concurrency never exceeds the configured cap of 2.
    assert peak <= 2
    assert peak >= 2  # and the pool did run in parallel
    # Output order is preserved despite parallel execution.
    assert [_summary(frame) for frame in interpreted] == [
        "frame0.png",
        "frame1.png",
        "frame2.png",
        "frame3.png",
    ]
    assert interpreter.debug_info()["interpreted_count"] == 4


def test_frame_interpreter_runs_serially_when_max_parallel_is_one(tmp_path: Path) -> None:
    import threading
    import time

    for index in range(3):
        (tmp_path / f"frame{index}.png").write_bytes(b"png")

    active = 0
    peak = 0
    lock = threading.Lock()

    def fake_try_interpret(
        config: LocalVisionConfig,
        image_path: Path,
        _prompt: str,
        *,
        prompt_profile: str = "technical",
    ) -> tuple[Interpretation, None]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return (
            Interpretation(
                visual_summary=image_path.name,
                detected_elements=(),
                interpretation="ok",
                uncertainty="Low",
                backend=config.backend,
                model=config.model,
                prompt_profile=prompt_profile,
            ),
            None,
        )

    interpreter = FrameInterpreter(
        LocalVisionConfig(),
        probe=_available_probe,
        try_interpret=fake_try_interpret,
        max_parallel=1,
    )

    frames = [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
    interpreted, _ = interpreter.interpret(frames)

    # max_parallel<=1 is the serial fallback (A-004): never overlaps.
    assert peak == 1
    assert len(interpreted) == 3


def test_frame_interpreter_records_unavailable_probe_warning() -> None:
    def fake_probe(config: LocalVisionConfig) -> LocalVisionProbe:
        return LocalVisionProbe(
            available=False,
            backend=config.backend,
            model=config.model,
            base_url=config.base_url,
            code="local_vision_rapid_mlx_unavailable",
            message="missing",
            detail={},
        )

    interpreter = FrameInterpreter(
        LocalVisionConfig(),
        probe=fake_probe,
        debug=True,
    )

    unreached = _frame(1, Path("/tmp/frame.png"))
    frames, warnings = interpreter.interpret([unreached])

    assert frames == [unreached]
    # Classified *defect* against R-41: the record now carries its occurrence
    # count, and the probe's warning is built by the one builder every other
    # warning goes through rather than assembled as a bare mapping beside it.
    assert warnings == [
        {
            "stage": "local_vision",
            "code": "local_vision_rapid_mlx_unavailable",
            "message": "missing",
            "occurrences": 1,
        }
    ]
    assert interpreter.debug_info()["warning_counts"] == {"local_vision_rapid_mlx_unavailable": 1}


def test_frame_interpreter_asserts_frame_path_invariant() -> None:
    interpreter = FrameInterpreter(
        LocalVisionConfig(),
        probe=_available_probe,
    )

    pathless = FrameArtifact(index=1, timestamp_sec=0.0, path="", relative_path="")

    with pytest.raises(AssertionError, match="missing required 'path'"):
        interpreter.interpret([pathless])


@pytest.mark.skipif(
    os.environ.get("DISTILL_RUN_RAPID_MLX_SMOKE") != "1",
    reason="set DISTILL_RUN_RAPID_MLX_SMOKE=1 after starting `rapid-mlx serve <model>`",
)
def test_rapid_mlx_qwen3_vl_image_smoke(tmp_path: Path) -> None:
    image = tmp_path / "pixel.png"
    image.write_bytes(_solid_png_bytes())

    result, warning = try_interpret_image(LocalVisionConfig(), image, "Describe this image.")

    assert warning is None
    assert result is not None


def _solid_png_bytes() -> bytes:
    width = height = 32
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class TestSecretCredential:
    """The non-serializable carrier (D-007): reveal() is the only door to the value."""

    def test_carrier_redacts_every_text_form_and_refuses_serialization(self) -> None:
        import copy
        import pickle

        from distill.rapid_mlx import SecretCredential

        secret = SecretCredential("sk-super-secret-value")

        assert secret.reveal() == "sk-super-secret-value"
        assert "sk-super-secret-value" not in repr(secret)
        assert "sk-super-secret-value" not in str(secret)
        assert "sk-super-secret-value" not in f"{secret}"
        with pytest.raises(TypeError):
            json.dumps(secret)
        with pytest.raises(TypeError):
            pickle.dumps(secret)
        with pytest.raises(TypeError):
            copy.deepcopy(secret)

    def test_config_never_exposes_the_credential_in_any_serialized_form(self) -> None:
        from dataclasses import asdict, replace

        from distill.rapid_mlx import SecretCredential

        config = replace(LocalVisionConfig(), credential=SecretCredential("sk-super-secret-value"))

        assert "credential" not in config.public_dict()
        assert "sk-super-secret-value" not in json.dumps(config.public_dict())
        assert "sk-super-secret-value" not in repr(config)
        # asdict deep-copies field values and the carrier refuses deepcopy, so
        # generic dataclass serialization fails loudly instead of leaking.
        with pytest.raises(TypeError):
            asdict(config)

    def test_a_chain_never_exposes_an_entrys_credential_either(self) -> None:
        """Gate 1→2: the rule is about credentials, not about one field's home.

        Entries are a second place a credential lives, so a chain is a second
        way it could reach a **render**, a manifest, or a log. `public_dict`
        recurses into entries rather than restating the exclusion, and this
        asserts the outcome that recursion is for - including through
        `cache_payload`, which is the serialization that becomes a **bundle
        key** and therefore the one that must never carry a secret.
        """
        from dataclasses import asdict, replace

        from distill.rapid_mlx import SecretCredential

        entry = replace(
            LocalVisionConfig(base_url="https://10.0.0.5/v1", allow_remote_endpoint=True),
            credential=SecretCredential("sk-entry-secret-value"),
        )
        config = replace(LocalVisionConfig(), endpoints=(entry,))

        assert "sk-entry-secret-value" not in json.dumps(config.public_dict())
        assert "sk-entry-secret-value" not in repr(config)
        assert "sk-entry-secret-value" not in json.dumps(
            resolve_run_config({}).options.cache_payload("local")
        )
        with pytest.raises(TypeError):
            asdict(config)

    @pytest.mark.parametrize(
        "url",
        [
            "http://user:sk-super-secret-value@127.0.0.1:8000/v1",
            "http://127.0.0.1:8000/v1?api_key=sk-super-secret-value",
        ],
    )
    def test_credential_bearing_base_url_is_rejected_without_echoing_it(self, url: str) -> None:
        from distill.rapid_mlx import EndpointRejected, _checked_endpoint_url

        with pytest.raises(EndpointRejected) as excinfo:
            _checked_endpoint_url(url, allow_remote_endpoint=True)

        assert "sk-super-secret-value" not in str(excinfo.value)
        assert "sk-super-secret-value" not in json.dumps(excinfo.value.detail)

    def test_loader_rejection_of_credential_bearing_url_does_not_echo_it(self) -> None:
        with pytest.raises(DistillError) as excinfo:
            local_vision_config_from_args(
                {"local_vision_base_url": "http://user:sk-super-secret-value@127.0.0.1:8000/v1"}
            )

        assert "sk-super-secret-value" not in str(excinfo.value)
        assert "sk-super-secret-value" not in json.dumps(getattr(excinfo.value, "details", {}))

    @pytest.mark.parametrize(
        "url",
        [
            # Port out of range: rejected as unparsable BEFORE the credential
            # screen can run, so the echo path itself must redact.
            "http://user:sk-super-secret-value@127.0.0.1:99999/v1",
            # Percent-encoded userinfo parses as a hostname, evading the
            # userinfo check; the host echo must not leak it either.
            "http://user%3Ask-super-secret-value%40127.0.0.1:8000/v1",
        ],
    )
    def test_malformed_credential_bearing_urls_never_echo_the_secret(self, url: str) -> None:
        from distill.rapid_mlx import EndpointRejected, _checked_endpoint_url

        with pytest.raises(EndpointRejected) as excinfo:
            _checked_endpoint_url(url, allow_remote_endpoint=True)

        assert "sk-super-secret-value" not in str(excinfo.value)
        assert "sk-super-secret-value" not in json.dumps(excinfo.value.detail)

    def test_configs_differing_only_by_credential_are_not_equal(self) -> None:
        from dataclasses import replace

        from distill.rapid_mlx import SecretCredential

        base = LocalVisionConfig()
        with_a = replace(base, credential=SecretCredential("sk-credential-a"))
        with_b = replace(base, credential=SecretCredential("sk-credential-b"))
        with_a_again = replace(base, credential=SecretCredential("sk-credential-a"))

        # A future config-keyed cache must never serve a response fetched
        # under a different credential.
        assert with_a != with_b
        assert with_a != base
        assert with_a == with_a_again


class TestCredentialResolution:
    """D-016: api_key_env preferred over inline api_key, both under local_vision."""

    def test_inline_api_key_resolves_to_a_carried_credential(self, tmp_path: Path) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"api_key": "sk-inline-credential"})
        )

        config = load_local_vision_config(tmp_path)

        assert config.credential is not None
        assert config.credential.reveal() == "sk-inline-credential"

    def test_api_key_env_wins_over_inline_api_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"api_key": "sk-inline-loses", "api_key_env": "DISTILL_TEST_VISION_KEY"})
        )
        monkeypatch.setenv("DISTILL_TEST_VISION_KEY", "sk-from-env-wins")

        config = load_local_vision_config(tmp_path)

        assert config.credential is not None
        assert config.credential.reveal() == "sk-from-env-wins"

    def test_credential_survives_the_options_round_trip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"api_key": "sk-round-trip"})
        )
        monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))

        options = resolve_run_config({}).options
        config = options.local_vision_config()

        assert config.credential is not None
        assert config.credential.reveal() == "sk-round-trip"
        # The identity/cache surfaces stay credential-free and serializable.
        assert "sk-round-trip" not in json.dumps(options.public_dict("local"))
        assert "sk-round-trip" not in json.dumps(options.cache_payload("local"))

    def test_bearer_header_present_exactly_when_a_credential_is(self) -> None:
        from distill.rapid_mlx import SecretCredential, _request_headers

        with_credential = _request_headers(SecretCredential("sk-header-secret"))
        without_credential = _request_headers(None)

        assert with_credential["Authorization"] == "Bearer sk-header-secret"
        assert "Authorization" not in without_credential
        assert without_credential["Content-Type"] == "application/json"
        assert without_credential["Accept"] == "application/json"

    def test_interpret_request_carries_bearer_exactly_when_config_does(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from dataclasses import replace

        from distill.rapid_mlx import SecretCredential

        class _RecordingOpener(_FakeOpener):
            def __init__(self, payload: bytes) -> None:
                super().__init__(payload)
                self.requests: list[Any] = []

            def open(self, request: Any, timeout: float | None = None) -> _FakeHttpResponse:
                self.requests.append(request)
                return super().open(request, timeout)

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        recorder = _RecordingOpener(payload)
        monkeypatch.setattr("distill.rapid_mlx._OPENER", recorder)

        with_credential = replace(
            LocalVisionConfig(), credential=SecretCredential("sk-wire-secret")
        )
        try_interpret_image(with_credential, image, "Interpret.", prompt_profile="technical")
        try_interpret_image(LocalVisionConfig(), image, "Interpret.", prompt_profile="technical")

        first, second = recorder.requests
        assert first.get_header("Authorization") == "Bearer sk-wire-secret"
        assert second.get_header("Authorization") is None

    def test_configured_but_empty_credential_on_remote_endpoint_is_fatal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps(
                {
                    "api_key_env": "DISTILL_TEST_UNSET_KEY",
                    "base_url": "https://vision.example.com/v1",
                    "allow_remote_endpoint": True,
                }
            )
        )
        monkeypatch.delenv("DISTILL_TEST_UNSET_KEY", raising=False)

        with pytest.raises(DistillError) as excinfo:
            load_local_vision_config(tmp_path)

        assert "DISTILL_TEST_UNSET_KEY" in str(excinfo.value)

    def test_no_credential_configured_on_remote_endpoint_is_intentional_no_auth(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"base_url": "https://vision.example.com/v1", "allow_remote_endpoint": True})
        )

        config = load_local_vision_config(tmp_path)

        assert config.credential is None
        assert config.credential_configured is False

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_rejection_degrades_without_echoing_body_or_credential(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        status: int,
    ) -> None:
        from dataclasses import replace
        from email.message import Message

        from distill.rapid_mlx import SecretCredential

        class _AuthRejectingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                raise urllib.error.HTTPError(
                    request.full_url,
                    status,
                    "denied",
                    Message(),
                    io.BytesIO(b'{"error": "server-error-body-text"}'),
                )

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _AuthRejectingOpener())
        config = replace(LocalVisionConfig(), credential=SecretCredential("sk-auth-secret"))

        with caplog.at_level(logging.DEBUG, logger="distill.local_vision"):
            result, failure_warning = try_interpret_image(
                config, image, "Interpret.", prompt_profile="technical"
            )

        assert result is None
        assert failure_warning is not None
        assert failure_warning["code"] == "local_vision_auth_rejected"
        surface = json.dumps(failure_warning)
        assert "sk-auth-secret" not in surface
        assert "server-error-body-text" not in surface
        assert any('"event": "auth_rejected"' in record.message for record in caplog.records)

    def test_one_auth_rejection_degrades_the_remaining_frames(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        attempts: list[str] = []

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            attempts.append(url)
            raise LocalVisionFailure(
                "local_vision_auth_rejected",
                "Local vision endpoint rejected the credential (HTTP 401); "
                "continuing with OCR-only output.",
                {"status": 401},
            )

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen, raising=False)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe, debug=True)
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        # One attempt, not three: the first 401 degrades the remainder.
        assert len(attempts) == 1
        assert all(frame.reading is None for frame in frames)
        codes = {w["code"] for w in warnings}
        assert "local_vision_auth_rejected" in codes

    def test_auth_rejected_frame_carries_the_ungrounded_assessment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "frame0.png").write_bytes(b"png")

        def fake_urlopen(*_args: Any, **_kwargs: Any) -> Any:
            raise LocalVisionFailure(
                "local_vision_auth_rejected",
                "Local vision endpoint rejected the credential (HTTP 401); "
                "continuing with OCR-only output.",
                {"status": 401},
            )

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, _warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        # FRAME_READ_FAILURE_CODES membership is what attaches the explicit
        # "vision produced no usable output" grounding to the failed frame.
        assert frames[0].reading is None
        assert frames[0].grounding is not None
        assert frames[0].grounding.get("level") == UNGROUNDED

    def test_probe_request_carries_the_bearer_credential(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        from distill.rapid_mlx import SecretCredential

        captured: dict[str, Any] = {}

        def fake_get(requestor, url, timeout_sec, **kwargs):
            captured.update(kwargs)
            return _models_body(DEFAULT_MODEL)

        monkeypatch.setattr("distill.rapid_mlx._http_get_json", fake_get)
        config = replace(LocalVisionConfig(), credential=SecretCredential("sk-probe-secret"))

        probe = probe_rapid_mlx_availability(config)

        assert probe.available is True
        assert captured["credential"] is config.credential

    def test_probe_auth_rejection_yields_unavailable_probe_with_auth_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from email.message import Message

        class _AuthRejectingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                raise urllib.error.HTTPError(
                    request.full_url, 401, "denied", Message(), io.BytesIO(b"{}")
                )

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _AuthRejectingOpener())

        probe = probe_rapid_mlx_availability(LocalVisionConfig())

        assert probe.available is False
        assert probe.code == "local_vision_auth_rejected"

    def test_empty_inline_api_key_is_the_same_typo_guard(self, tmp_path: Path) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps(
                {
                    "api_key": "",
                    "base_url": "https://vision.example.com/v1",
                    "allow_remote_endpoint": True,
                }
            )
        )

        with pytest.raises(DistillError):
            load_local_vision_config(tmp_path)

    def test_configured_but_empty_credential_on_loopback_is_not_fatal(self, tmp_path: Path) -> None:
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"api_key": "", "base_url": "http://localhost:8000/v1"})
        )

        config = load_local_vision_config(tmp_path)

        # allow_remote_endpoint is False, so the per-request resolved-address
        # check owns locality; the typo guard must not punish the local default.
        assert config.credential is None
        assert config.credential_configured is True


class TestEndpointPolicyHttps:
    """M2.3: http only ever speaks to loopback; a remote endpoint requires https."""

    def test_http_to_a_non_loopback_literal_is_rejected_even_with_remote_allowed(
        self,
    ) -> None:
        from distill.rapid_mlx import EndpointRejected, _checked_endpoint_url

        with pytest.raises(EndpointRejected) as excinfo:
            _checked_endpoint_url("http://203.0.113.7:8000/v1", allow_remote_endpoint=True)

        assert excinfo.value.reason == "http_off_loopback"
        assert "https" in excinfo.value.message

    def test_http_name_resolving_off_machine_is_rejected_even_with_remote_allowed(
        self,
    ) -> None:
        from distill.rapid_mlx import EndpointRejected, _check_resolved_address

        with pytest.raises(EndpointRejected) as excinfo:
            _check_resolved_address(
                "plain.example.com",
                8000,
                allow_remote_endpoint=True,
                scheme="http",
                resolver=lambda _host, _port: ["203.0.113.7"],
            )

        assert excinfo.value.reason == "http_off_loopback"

    def test_https_name_resolving_off_machine_is_permitted_with_remote_allowed(
        self,
    ) -> None:
        from distill.rapid_mlx import _check_resolved_address

        addresses = _check_resolved_address(
            "vision.example.com",
            443,
            allow_remote_endpoint=True,
            scheme="https",
            resolver=lambda _host, _port: ["203.0.113.7"],
        )

        assert addresses == []

    def test_one_endpoint_rejection_degrades_the_remaining_frames(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from distill.rapid_mlx import EndpointRejected

        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        attempts: list[str] = []

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            attempts.append(url)
            # A rebind is the rejection that actually reaches a frame: the
            # config validated, the probe passed, and the name changed its
            # answer mid-run (D-029).
            raise EndpointRejected(
                "non_loopback_address",
                "Local vision endpoint host resolves to 203.0.113.7, which is "
                "not loopback; set local_vision_allow_remote_endpoint to reach "
                "one deliberately.",
            )

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        # The same config produces the same rejection on every frame; one is
        # enough to condemn the rest.
        assert len(attempts) == 1
        assert all(frame.reading is None for frame in frames)
        summary = next(w for w in warnings if w["code"] == BREAKER_WARNING_CODE)
        assert "the endpoint was rejected" in summary["message"]
        assert "consecutive transport failures" not in summary["message"]

    def test_a_transient_dns_failure_gets_transport_strikes_not_condemnation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unresolvable name is unavailability, not a policy verdict: it
        must carry the transport-failure code (3-strike breaker), never the
        rejection code that condemns the run on the first flap."""
        import distill.rapid_mlx as rapid_mlx_module
        from distill.rapid_mlx import EndpointRejected, _resolve_addresses

        def failing_getaddrinfo(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("temporary failure in name resolution")

        monkeypatch.setattr(rapid_mlx_module.socket, "getaddrinfo", failing_getaddrinfo)

        with pytest.raises(LocalVisionFailure) as excinfo:
            _resolve_addresses("vision.test", 8000)

        assert excinfo.value.code == "local_vision_rapid_mlx_unavailable"
        assert not isinstance(excinfo.value, EndpointRejected)

    def test_the_production_opener_verifies_tls(self) -> None:
        """M2.3's premise is TLS for anything remote; pin that the opener's
        HTTPS handler actually verifies certificates and hostnames, so a
        future _build_opener change cannot silently turn verification off."""
        import ssl
        import urllib.request as _ur

        from distill.rapid_mlx import _build_opener

        opener = _build_opener()
        handlers = getattr(opener, "handlers", [])
        https_handlers = [h for h in handlers if isinstance(h, _ur.HTTPSHandler)]

        assert https_handlers, "the opener must have an HTTPS handler"
        for handler in https_handlers:
            context = handler._context
            assert context.verify_mode is ssl.CERT_REQUIRED
            assert context.check_hostname is True


class TestAttemptCompletionAvailability:
    """M2.4: /models is advisory; a missing listing warns, a completion decides."""

    def test_model_absent_from_catalog_is_available_when_a_completion_succeeds(
        self,
    ) -> None:
        server = FakeRapidMlx(models=["other-model"], chat_content="pong")
        config = LocalVisionConfig(model=DEFAULT_MODEL)

        probe = probe_rapid_mlx_availability(config, requestor=server)

        assert probe.available is True
        assert probe.code == "local_vision_available"
        assert probe.detail["model_not_listed"] is True
        assert probe.detail["served_models"] == ["other-model"]
        # The decision came from an attempted completion, not /models alone.
        assert any(
            call["method"] == "POST" and call["url"].endswith("/chat/completions")
            for call in server.calls
        )

    def test_interpreter_surfaces_an_advisory_warning_for_an_unlisted_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "frame0.png").write_bytes(b"png")

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body("some-other-model")
            return _chat_envelope(_frame_json())

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)

        interpreter = FrameInterpreter(LocalVisionConfig())
        frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        # The frame is read (no hard-skip), and the run says why that is safe.
        assert frames[0].reading is not None
        advisory = [w for w in warnings if w["code"] == "local_vision_model_not_listed"]
        assert len(advisory) == 1
        assert "catalog" in advisory[0]["message"]

    def test_a_provider_rejecting_the_image_part_degrades_that_frame(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Off-profile (D-008): an endpoint that 400s the image content part
        is out of profile for that frame - the frame degrades to OCR-only and
        the run continues with the next keyframe, whose request is not
        condemned by this frame's refusal (the run-level behaviour is pinned
        by the interpreter tests over `FrameInterpreter.interpret`). The
        hostile error body is bounded, not parsed, and the refusal is its own
        code, not malformed JSON: the endpoint refused the request, and the
        bounded preview of its reason is what the warning carries.
        """
        from email.message import Message

        class _ImageRejectingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                raise urllib.error.HTTPError(
                    request.full_url,
                    400,
                    "bad request",
                    Message(),
                    io.BytesIO(b'{"error": "image content part not supported"}'),
                )

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _ImageRejectingOpener())

        result, failure_warning = try_interpret_image(
            LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
        )

        assert result is None
        assert failure_warning is not None
        assert failure_warning["code"] == "local_vision_request_refused"
        assert "HTTP 400" in failure_warning["message"]
        assert "refused the request" in failure_warning["message"]
        assert "image content part not supported" in failure_warning["message"]

    def test_the_attempted_completion_is_minimal_and_carries_an_image_part(
        self,
    ) -> None:
        server = FakeRapidMlx(models=["other-model"], chat_content="pong")

        probe_rapid_mlx_availability(LocalVisionConfig(), requestor=server)

        [attempt] = [c for c in server.calls if c["method"] == "POST"]
        body = attempt["body"]
        assert body["max_tokens"] == 1
        assert body["stream"] is False
        [message] = body["messages"]
        part_types = [part["type"] for part in message["content"]]
        # The probe's question is "will this endpoint read a keyframe" - a
        # text-only ping would authorize an image run against a text router.
        assert "image_url" in part_types

    def test_an_auth_rejection_during_the_attempt_keeps_its_own_code(self) -> None:
        server = FakeRapidMlx(
            models=["other-model"],
            chat_error=LocalVisionFailure(
                "local_vision_auth_rejected",
                "Local vision endpoint rejected the credential (HTTP 401); "
                "continuing with OCR-only output.",
                {"status": 401},
            ),
        )

        probe = probe_rapid_mlx_availability(LocalVisionConfig(), requestor=server)

        assert probe.available is False
        # The operator's signal is the credential, not a missing model.
        assert probe.code == "local_vision_auth_rejected"
        assert "credential" in probe.message

    def test_a_200_without_a_completion_envelope_is_not_availability(self) -> None:
        class _ErrorBodyServer(FakeRapidMlx):
            def __call__(
                self, *, method: str, url: str, body: Any = None, timeout: float = 30.0
            ) -> Any:
                if method == "POST":
                    self.calls.append(
                        {"method": method, "url": url, "body": body, "timeout": timeout}
                    )
                    return {"error": {"message": "model not found"}}
                return super().__call__(method=method, url=url, body=body, timeout=timeout)

        server = _ErrorBodyServer(models=["other-model"])

        probe = probe_rapid_mlx_availability(LocalVisionConfig(), requestor=server)

        assert probe.available is False
        assert probe.code == "local_vision_model_unavailable"


class TestBoundedRemoteBehavior:
    """M2.5: stream off, absolute deadline, run-wide budget, bounded retries."""

    def test_the_interpret_request_sets_stream_false(self) -> None:
        server = FakeRapidMlx(chat_content=_frame_json())

        result = _interpret_with_rapid_mlx(
            LocalVisionConfig(),
            Path(__file__),
            "Interpret.",
            "technical",
            requestor=server,
        )

        assert result is not None
        [attempt] = [c for c in server.calls if c["method"] == "POST"]
        assert attempt["body"]["stream"] is False

    def test_a_slow_drip_trips_the_absolute_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """urllib's timeout is per socket operation; a body arriving one chunk
        at a time never trips it. The deadline is absolute: the whole answer
        arrives within timeout_sec or the request is a timeout."""
        from distill.rapid_mlx import _urlopen_json

        clock = {"now": 0.0}
        monkeypatch.setattr("distill.rapid_mlx._monotonic", lambda: clock["now"])

        class _DrippingResponse:
            def __enter__(self) -> Any:
                return self

            def __exit__(self, *exc_info: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                # Each chunk costs 10 simulated seconds and never finishes.
                clock["now"] += 10.0
                return b"x" * min(size if size > 0 else 65536, 65536)

            read1 = read

        class _DrippingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                return _DrippingResponse()

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _DrippingOpener())

        with pytest.raises(TimeoutError):
            _urlopen_json(
                "POST",
                "http://127.0.0.1:8000/v1/chat/completions",
                {"model": "m"},
                timeout_sec=30.0,
            )

    def test_the_byte_budget_degrades_the_remainder_and_keeps_prior_frames(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        opened = {"n": 0}

        class _CountingOpener(_FakeOpener):
            def open(self, request: Any, timeout: float | None = None) -> Any:
                opened["n"] += 1
                return super().open(request, timeout)

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _CountingOpener(payload))

        interpreter = FrameInterpreter(
            # The budget bounds off-machine cost, so it attaches only to a
            # config that may send keyframes off the machine - the remote
            # opt-in (loopback + opt-in is legal), or ADR-0009's declaration.
            LocalVisionConfig(allow_remote_endpoint=True),
            probe=_available_probe,
            # Enough for one response, not two: the second request must find
            # the budget spent and the third must never be attempted.
            budget_bytes=len(payload) + 10,
        )
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        assert frames[0].reading is not None  # already-interpreted frames kept
        assert frames[1].reading is None
        assert frames[2].reading is None
        assert opened["n"] <= 2  # the third frame was never attempted
        codes = {w["code"] for w in warnings}
        assert "local_vision_budget_exhausted" in codes
        summary = next(w for w in warnings if w["code"] == BREAKER_WARNING_CODE)
        # The R-40 sentence is the operator's whole account: a spent budget
        # must never read as "0 consecutive transport failures".
        assert "budget was spent" in summary["message"]
        assert "consecutive transport failures" not in summary["message"]

    def test_a_declared_endpoint_arms_the_byte_budget(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ADR-0009: a declared forwarding endpoint spends hosted cost per
        frame exactly as a remote one does - the proxy only hides whose - so
        the budget arms on the declaration too, on an endpoint every transport
        check still calls loopback. Modelled on the byte-budget test above:
        enough budget for one response, not two, and the remainder degrades.
        """
        from dataclasses import replace

        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        opened = {"n": 0}

        class _CountingOpener(_FakeOpener):
            def open(self, request: Any, timeout: float | None = None) -> Any:
                opened["n"] += 1
                return super().open(request, timeout)

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _CountingOpener(payload))

        declared = replace(LocalVisionConfig(), forwards_off_machine=True)
        assert declared.allow_remote_endpoint is False  # the declaration alone
        interpreter = FrameInterpreter(
            declared,
            probe=_available_probe,
            budget_bytes=len(payload) + 10,
        )
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        assert frames[0].reading is not None
        assert frames[1].reading is None
        assert frames[2].reading is None
        assert opened["n"] <= 2
        assert "local_vision_budget_exhausted" in {w["code"] for w in warnings}

    def test_the_wall_clock_budget_degrades_the_remainder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        clock = {"now": 0.0}
        monkeypatch.setattr("distill.rapid_mlx._monotonic", lambda: clock["now"])
        payload = json.dumps(_chat_envelope(_frame_json())).encode()

        class _SlowFrameOpener(_FakeOpener):
            def open(self, request: Any, timeout: float | None = None) -> Any:
                clock["now"] += 100.0  # each frame costs 100 simulated seconds
                return super().open(request, timeout)

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _SlowFrameOpener(payload))

        interpreter = FrameInterpreter(
            LocalVisionConfig(timeout_sec=1000.0, allow_remote_endpoint=True),
            probe=_available_probe,
            budget_sec=150.0,
        )
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        assert frames[0].reading is not None
        assert frames[1].reading is None
        assert frames[2].reading is None
        assert "local_vision_budget_exhausted" in {w["code"] for w in warnings}

    def test_a_429_honors_retry_after_with_bounded_retries_then_degrades(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from email.message import Message

        opened = {"n": 0}
        sleeps: list[float] = []

        class _RateLimitingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                opened["n"] += 1
                headers = Message()
                headers["Retry-After"] = "3"
                raise urllib.error.HTTPError(
                    request.full_url, 429, "too many requests", headers, io.BytesIO(b"{}")
                )

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _RateLimitingOpener())
        monkeypatch.setattr("distill.local_vision._sleep", sleeps.append)

        result, failure_warning = try_interpret_image(
            LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
        )

        assert result is None
        assert failure_warning is not None
        assert failure_warning["code"] == "local_vision_retry_exhausted"
        # One original attempt plus two bounded retries, each honoring the
        # server's requested pause.
        assert opened["n"] == 3
        assert sleeps == [3.0, 3.0]

    def test_a_local_run_carries_no_budget(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The budget bounds off-machine cost (D-008) - the remote opt-in or
        ADR-0009's declaration - and a plain local run has neither, so a
        slow-but-working local model must never be half-degraded by a
        run-wide clock."""
        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _FakeOpener(payload))

        interpreter = FrameInterpreter(
            LocalVisionConfig(),  # no remote opt-in
            probe=_available_probe,
            budget_bytes=1,  # would exhaust instantly if it applied
            budget_sec=0.000001,
        )
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        assert all(frame.reading is not None for frame in frames)
        assert "local_vision_budget_exhausted" not in {w["code"] for w in warnings}

    def test_an_exhausted_budget_blocks_the_request_before_it_is_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """check() runs before open: a spent budget never sends the request,
        which is the only thing that stops traffic once the run is over
        budget (the breaker covers the interpreter path; this covers every
        path that carries a budget)."""
        from distill.rapid_mlx import VisionStageBudget, _urlopen_json

        clock = {"now": 0.0}
        monkeypatch.setattr("distill.rapid_mlx._monotonic", lambda: clock["now"])
        opened = {"n": 0}

        class _NeverOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                opened["n"] += 1
                raise AssertionError("a spent budget must not send a request")

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _NeverOpener())
        budget = VisionStageBudget(wall_clock_sec=5.0, max_bytes=1024)
        clock["now"] = 100.0

        with pytest.raises(LocalVisionFailure) as excinfo:
            _urlopen_json(
                "POST",
                "http://127.0.0.1:8000/v1/chat/completions",
                {"model": "m"},
                timeout_sec=30.0,
                budget=budget,
            )

        assert excinfo.value.code == "local_vision_budget_exhausted"
        assert opened["n"] == 0

    def test_a_429_without_retry_after_uses_the_default_backoff(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from email.message import Message

        sleeps: list[float] = []

        class _RateLimitingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                raise urllib.error.HTTPError(
                    request.full_url, 503, "busy", Message(), io.BytesIO(b"{}")
                )

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _RateLimitingOpener())
        monkeypatch.setattr("distill.local_vision._sleep", sleeps.append)

        result, failure_warning = try_interpret_image(
            LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
        )

        assert result is None
        assert failure_warning is not None
        assert failure_warning["code"] == "local_vision_retry_exhausted"
        assert sleeps == [1.0, 1.0]

    @pytest.mark.parametrize("retry_after", ["-1", "nan", "0"])
    def test_hostile_retry_after_values_never_crash_the_pause(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retry_after: str
    ) -> None:
        from email.message import Message

        sleeps: list[float] = []

        class _HostileOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                headers = Message()
                headers["Retry-After"] = retry_after
                raise urllib.error.HTTPError(
                    request.full_url, 429, "limited", headers, io.BytesIO(b"{}")
                )

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _HostileOpener())
        monkeypatch.setattr("distill.local_vision._sleep", sleeps.append)

        result, failure_warning = try_interpret_image(
            LocalVisionConfig(), image, "Interpret.", prompt_profile="technical"
        )

        assert result is None
        assert failure_warning is not None
        # The endpoint's bug stays the endpoint's: still a rate-limit story,
        # never a crash misreported as malformed JSON.
        assert failure_warning["code"] == "local_vision_retry_exhausted"
        assert all(0.0 <= pause <= 10.0 for pause in sleeps)

    def test_one_rate_limited_frame_degrades_the_remaining_frames(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from email.message import Message

        for index in range(3):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")
        opened = {"n": 0}

        class _RateLimitingOpener:
            def open(self, request: Any, timeout: float | None = None) -> Any:
                opened["n"] += 1
                raise urllib.error.HTTPError(
                    request.full_url, 429, "limited", Message(), io.BytesIO(b"{}")
                )

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _RateLimitingOpener())
        monkeypatch.setattr("distill.local_vision._sleep", lambda _pause: None)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe, debug=True)
        frames, warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(3)]
        )

        # Frame 1 spends its bounded retries (3 requests); frames 2-3 are
        # never attempted - retrying a run into a rate limiter is the
        # amplification the immediate trip prevents.
        assert opened["n"] == 3
        assert all(frame.reading is None for frame in frames)
        assert interpreter.debug_info()["breaker"]["transport_failures"] == 0
        summary = next(w for w in warnings if w["code"] == BREAKER_WARNING_CODE)
        assert "rate-limiting" in summary["message"]
        assert "consecutive transport failures" not in summary["message"]


class TestPromptSideRedaction:
    """M2.6 (D-010): extracted text is redacted before it enters any vision
    prompt, regardless of endpoint locality and regardless of the render-side
    --no-redact-secrets flag."""

    def test_ocr_text_is_redacted_inside_the_built_prompt(self) -> None:
        from distill.vision_prompts import build_technical_frame_prompt

        prompt = build_technical_frame_prompt(
            ocr_text="export API_KEY=sk-prompt-secret-value\nplain slide text"
        )

        assert "sk-prompt-secret-value" not in prompt.prompt
        assert "[REDACTED:assigned-secret]" in prompt.prompt
        assert "plain slide text" in prompt.prompt

    def test_url_userinfo_credentials_are_redacted(self) -> None:
        from distill.redact_secrets import redact_text

        result = redact_text(
            "curl http://admin:sk-userinfo-secret@vision.example.com:8000/v1/models"
        )

        assert "sk-userinfo-secret" not in result.text
        assert "vision.example.com" in result.text  # the host stays diagnostic

    def test_prompts_are_identical_local_vs_remote_and_ignore_the_render_flag(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """D-010's cache-coherence half: the prompt depends on the frame, not
        on where the endpoint lives or what --no-redact-secrets says."""
        from dataclasses import replace

        image = tmp_path / "frame.png"
        image.write_bytes(b"png")
        captured: list[str] = []
        payload = json.dumps(_chat_envelope(_frame_json())).encode()

        class _CapturingOpener(_FakeOpener):
            def open(self, request: Any, timeout: float | None = None) -> Any:
                body = json.loads(request.data.decode())
                [message] = body["messages"]
                captured.append(next(p["text"] for p in message["content"] if p["type"] == "text"))
                return super().open(request, timeout)

        monkeypatch.setattr("distill.rapid_mlx._OPENER", _CapturingOpener(payload))
        # DISABLED, not the default: under the default policy the carrier
        # already redacted extracted_text at construction, so only the
        # --no-redact-secrets frame exercises the prompt-side sink at all.
        from distill.artifacts import RedactionState

        secret_frame = FrameArtifact(
            index=1,
            timestamp_sec=1.0,
            path=str(image),
            relative_path=f"frames/{image.name}",
            extracted_text="API_KEY=sk-uniform-secret",
            redaction=RedactionState.DISABLED,
        )
        local = LocalVisionConfig()
        remote = replace(
            LocalVisionConfig(),
            base_url="https://10.0.0.5:8000/v1",
            allow_remote_endpoint=True,
        )
        # The remote request would resolve/connect; the capture happens at the
        # opener so the fake serves both. Resolved-address check: 10.0.0.5 is
        # a literal, allow_remote + https passes the static check, and the
        # resolved check exempts https with the opt-in.
        for config in (local, remote):
            interpreter = FrameInterpreter(config, probe=_available_probe)
            interpreter.interpret([secret_frame])

        assert len(captured) == 2
        assert captured[0] == captured[1]
        assert "sk-uniform-secret" not in captured[0]
        assert "[REDACTED:assigned-secret]" in captured[0]


class TestNonLocalProvenance:
    """M2.7 (D-012): a run that may send keyframes off-machine says so, and
    'was remote' folds into bundle identity; the address never does."""

    def test_a_remote_opted_run_records_the_non_local_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from dataclasses import replace

        (tmp_path / "frame0.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _FakeOpener(payload))
        remote = replace(
            LocalVisionConfig(),
            base_url="https://10.0.0.5:8000/v1",
            allow_remote_endpoint=True,
        )

        interpreter = FrameInterpreter(remote, probe=_available_probe)
        _frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        assert "non_local_only_processing" in {w["code"] for w in warnings}

    def test_a_loopback_run_records_no_non_local_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "frame0.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _FakeOpener(payload))

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        _frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        assert "non_local_only_processing" not in {w["code"] for w in warnings}

    def test_a_declared_forwarding_loopback_run_records_the_non_local_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ADR-0009: the declaration alone makes the run non-local.

        Loopback `http`, no `allow_remote_endpoint` - every transport fact says
        local, and the operator's statement about what the endpoint does with
        what reaches it is the one thing the address cannot show. The warning
        keeps D-012's code and says which way the run was made non-local.
        """
        from dataclasses import replace

        (tmp_path / "frame0.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _FakeOpener(payload))
        declared = replace(LocalVisionConfig(), forwards_off_machine=True)

        interpreter = FrameInterpreter(declared, probe=_available_probe)
        _frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        (non_local,) = [w for w in warnings if w["code"] == "non_local_only_processing"]
        assert "declared that the vision endpoint forwards" in non_local["message"]
        assert "off the machine" in non_local["message"]

    def test_the_remote_endpoint_case_keeps_its_own_warning_message(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Two causes, two messages, one code: the operator action that would
        un-make each is different, so each names its own cause."""
        from dataclasses import replace

        (tmp_path / "frame0.png").write_bytes(b"png")
        payload = json.dumps(_chat_envelope(_frame_json())).encode()
        monkeypatch.setattr("distill.rapid_mlx._OPENER", _FakeOpener(payload))
        remote = replace(
            LocalVisionConfig(),
            base_url="https://10.0.0.5:8000/v1",
            allow_remote_endpoint=True,
        )

        interpreter = FrameInterpreter(remote, probe=_available_probe)
        _frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        (non_local,) = [w for w in warnings if w["code"] == "non_local_only_processing"]
        assert "non-loopback vision endpoint" in non_local["message"]

    def test_was_remote_folds_into_bundle_identity_but_the_address_does_not(
        self,
    ) -> None:
        local = resolve_run_config({}).options
        remote = resolve_run_config(
            {
                "local_vision_base_url": "https://10.0.0.5:8000/v1",
                "local_vision_allow_remote_endpoint": True,
            }
        ).options
        another_remote = resolve_run_config(
            {
                "local_vision_base_url": "https://198.51.100.7:9000/v1",
                "local_vision_allow_remote_endpoint": True,
            }
        ).options

        # Remote- and local-produced bundles never share a key (D-012)...
        assert local.opts_hash("local") != remote.opts_hash("local")
        # ...but WHERE the remote endpoint lives stays a machine-local claim:
        # two different remote addresses produce the same identity, and the
        # address never enters the hashed payload.
        assert remote.opts_hash("local") == another_remote.opts_hash("local")
        assert "10.0.0.5" not in json.dumps(remote.cache_payload("local"))
        assert "10.0.0.5" not in json.dumps(remote.public_dict("local"))

    def test_the_self_contained_render_carries_the_non_local_warning(self) -> None:
        from distill.errors import warning as make_warning
        from distill.render import render_markdown

        non_local = make_warning(
            "local_vision",
            "non_local_only_processing",
            "this run was configured to send keyframes to a non-loopback "
            "vision endpoint; the generation may not be local-only "
            "processing.",
        )

        frame = _frame(1, Path("frames/frame1.png"), extracted_text="on-screen text")
        render = render_markdown(
            "example.mp4",
            12.0,
            None,
            [frame],
            [non_local],
        )

        assert "## Warnings" in render
        assert "non_local_only_processing" in render

    @pytest.mark.parametrize(
        ("base_url", "allow_remote", "expected"),
        [
            # A hostname WITHOUT the opt-in never folds: the per-request
            # resolved check keeps it loopback-or-rejected.
            ("https://vision.example.com/v1", False, False),
            # The same hostname WITH the opt-in fails closed as remote.
            ("https://vision.example.com/v1", True, True),
            # http can never leave the machine (proved per request, opt-in
            # or not), so localhost-over-http is not a non-local claim.
            ("http://localhost:8000/v1", True, False),
            ("https://10.0.0.5:8000/v1", True, True),
            ("http://127.0.0.1:8000/v1", True, False),
        ],
    )
    def test_the_non_local_predicate_terms(
        self, base_url: str, allow_remote: bool, expected: bool
    ) -> None:
        from dataclasses import replace

        from distill.local_vision import config_is_non_local

        config = replace(LocalVisionConfig(), base_url=base_url, allow_remote_endpoint=allow_remote)

        assert config_is_non_local(config) is expected

    def test_a_forwards_off_machine_declaration_is_non_local_without_the_opt_in(
        self,
    ) -> None:
        """ADR-0009's predicate arm, checked first: the declaration needs
        neither `allow_remote_endpoint` nor a non-loopback address, and holds
        for the default loopback endpoint with every transport rule intact."""
        from dataclasses import replace

        from distill.local_vision import config_is_non_local

        declared = replace(LocalVisionConfig(), forwards_off_machine=True)
        assert declared.allow_remote_endpoint is False
        assert declared.base_url == DEFAULT_LOCAL_VISION_BASE_URL
        assert config_is_non_local(declared) is True

        # And without it, the same loopback endpoint stays local-only.
        assert config_is_non_local(LocalVisionConfig()) is False

    def test_the_declaration_alone_folds_non_local_into_bundle_identity(self) -> None:
        """D-012 through ADR-0009: the same config, differing only by the
        declaration, publishes under a different **bundle key** - so a bundle
        keyed non-local always carries the disclosure, and a proxy-forwarded
        reading can never be served as a local-only one."""
        plain = resolve_run_config({}).options
        declared = resolve_run_config({"local_vision_forwards_off_machine": True}).options

        assert plain.cache_payload("local")["local_vision_non_local"] is False
        assert declared.cache_payload("local")["local_vision_non_local"] is True
        assert plain.opts_hash("local") != declared.opts_hash("local")

    def test_forwards_off_machine_parses_from_the_file_and_the_flag_wins(
        self, tmp_path: Path
    ) -> None:
        """The config key, the per-endpoint key, and the CLI precedence:
        file says true, the flag says false, and the explicit override is
        authoritative - the same order every vision option follows."""
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps({"forwards_off_machine": True})
        )

        from_file = load_local_vision_config(tmp_path)
        assert from_file.forwards_off_machine is True
        assert [entry.forwards_off_machine for entry in from_file.endpoints or ()] == [True]

        overridden = local_vision_config_from_args(
            {"local_vision_forwards_off_machine": False}, base_dir=tmp_path
        )
        assert overridden.forwards_off_machine is False

    def test_a_chain_entry_declaration_parses_and_marks_only_that_entry(
        self, tmp_path: Path
    ) -> None:
        """The declaration is per endpoint, like every `ENDPOINT_FIELD_NAMES`
        key: an entry is read from a fresh default, so one entry's declaration
        never leaks into another's."""
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps(
                {
                    "endpoints": [
                        {
                            "model": "qwen3-vl:8b",
                            "base_url": "http://127.0.0.1:17501/v1",
                            "forwards_off_machine": True,
                        },
                        {"model": "qwen3-vl:32b", "base_url": "http://127.0.0.1:9000/v1"},
                    ]
                }
            )
        )

        config = load_local_vision_config(tmp_path)
        assert [entry.forwards_off_machine for entry in config.endpoints or ()] == [True, False]
        # The top-level scalars stay defaults: the chain names the endpoints.
        assert config.forwards_off_machine is False

    def test_a_top_level_declaration_beside_endpoints_is_refused(self, tmp_path: Path) -> None:
        """P3-D-013 covers the declaration because it is an endpoint field:
        naming it at the top level beside a chain picks an endpoint two ways
        at once, exactly as a top-level `allow_remote_endpoint` does."""
        (tmp_path / "distill.local-vision.json").write_text(
            json.dumps(
                {
                    "forwards_off_machine": True,
                    "endpoints": [
                        {"model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:17501/v1"}
                    ],
                }
            )
        )

        with pytest.raises(DistillError) as refusal:
            load_local_vision_config(tmp_path)

        assert refusal.value.code == "E_BAD_OPTIONS"
        assert "forwards_off_machine" in refusal.value.message

    def test_the_warning_survives_an_unavailable_endpoint(self, tmp_path: Path) -> None:
        """The fold is computed from options before any I/O; the disclosure
        must reach the render even when the endpoint never answers."""
        from dataclasses import replace

        (tmp_path / "frame0.png").write_bytes(b"png")

        def unavailable_probe(config: LocalVisionConfig) -> LocalVisionProbe:
            return LocalVisionProbe(
                available=False,
                backend=config.backend,
                model=config.model,
                base_url=config.base_url,
                code="local_vision_rapid_mlx_unavailable",
                message="down",
                detail={},
            )

        remote = replace(
            LocalVisionConfig(),
            base_url="https://10.0.0.5:8000/v1",
            allow_remote_endpoint=True,
        )
        interpreter = FrameInterpreter(remote, probe=unavailable_probe)
        _frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

        codes = {w["code"] for w in warnings}
        assert "non_local_only_processing" in codes
        assert "local_vision_rapid_mlx_unavailable" in codes


def test_end_to_end_credential_budget_and_provenance_compose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The composed remote path, config file to wire: api_key_env resolves
    into a bearer on BOTH the probe and the frame request, the run-wide
    budget rides both, the non-local disclosure lands in the warnings, the
    fold lands in identity, and neither credential nor address reaches the
    bundle surfaces."""

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "api_key_env": "DISTILL_E2E_VISION_KEY",
                "base_url": "https://10.0.0.5:8000/v1",
                "allow_remote_endpoint": True,
            }
        )
    )
    monkeypatch.setenv("DISTILL_E2E_VISION_KEY", "sk-e2e-secret")
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "frame0.png").write_bytes(b"png")

    options = resolve_run_config({}).options
    config = options.local_vision_config()

    auth_headers: list[str | None] = []
    budgets_seen: list[object] = []

    class _RecordingOpener:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            auth_headers.append(request.get_header("Authorization"))
            body = (
                json.dumps(_models_body(DEFAULT_MODEL))
                if request.full_url.rstrip("/").endswith("/models")
                else json.dumps(_chat_envelope(_frame_json()))
            ).encode()

            class _Resp:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *exc: object) -> None:
                    return None

                def __init__(self) -> None:
                    self._offset = 0

                def read1(self, size: int = -1) -> bytes:
                    chunk = body[self._offset : self._offset + (size if size > 0 else len(body))]
                    self._offset += len(chunk)
                    return chunk

                read = read1

            return _Resp()

    monkeypatch.setattr("distill.rapid_mlx._OPENER", _RecordingOpener())

    original_post = __import__("distill.rapid_mlx", fromlist=["_http_post_json"])._http_post_json

    def spying_post(*args: Any, **kwargs: Any) -> Any:
        budgets_seen.append(kwargs.get("budget"))
        return original_post(*args, **kwargs)

    monkeypatch.setattr("distill.rapid_mlx._http_post_json", spying_post)

    interpreter = FrameInterpreter(config)
    frames, warnings = interpreter.interpret([_frame(1, tmp_path / "frame0.png")])

    # Both requests authenticated with the resolved credential.
    assert auth_headers and all(h == "Bearer sk-e2e-secret" for h in auth_headers)
    # The frame request carried the run's budget (remote-opted config).
    assert budgets_seen and budgets_seen[-1] is not None
    assert frames[0].reading is not None
    assert "non_local_only_processing" in {w["code"] for w in warnings}
    # Identity folds; the credential reaches NO surface, and the address
    # stays out of the bundle surfaces (it remains a machine-local claim in
    # the local diagnostics view, per ADR-0004).
    assert options.cache_payload("local")["local_vision_non_local"] is True
    bundle_surfaces = (
        json.dumps(options.cache_payload("local")),
        json.dumps(options.public_dict("local")),
    )
    for surface in bundle_surfaces:
        assert "sk-e2e-secret" not in surface
        assert "10.0.0.5" not in surface
    assert "sk-e2e-secret" not in json.dumps(config.public_dict(), default=str)


class TestSalienceSchema:
    """M4.3 (D-003/D-018): adds_information is a strict boolean; anything
    else yields absent salience, never a guessed value."""

    @pytest.mark.parametrize(
        "payload",
        [
            {"adds_information": True, "reason": "shows a diagram"},
            {"adds_information": False, "reason": "restates the speech"},
        ],
    )
    def test_a_strict_boolean_parses(self, payload: dict) -> None:
        from distill.rapid_mlx import parse_frame_salience

        salience = parse_frame_salience(payload)

        assert salience is not None
        assert salience.adds_information is payload["adds_information"]
        assert salience.reason == payload["reason"]

    @pytest.mark.parametrize(
        "payload",
        [
            {"adds_information": "false", "reason": "stringly"},
            {"adds_information": "true", "reason": "stringly"},
            {"adds_information": 1, "reason": "inty"},
            {"adds_information": None, "reason": "nully"},
            {"reason": "missing the field"},
            {},
            "not a mapping",
            None,
        ],
    )
    def test_anything_else_is_absent_not_guessed(self, payload: object) -> None:
        from distill.rapid_mlx import parse_frame_salience

        assert parse_frame_salience(payload) is None

    def test_an_oversize_reason_is_truncated_with_a_notice(self) -> None:
        from distill.rapid_mlx import SALIENCE_REASON_MAX_CHARS, parse_frame_salience

        salience = parse_frame_salience(
            {
                "adds_information": True,
                "reason": ("reason words " * 40)[: SALIENCE_REASON_MAX_CHARS + 50],
            }
        )

        assert salience is not None
        assert len(salience.reason) == SALIENCE_REASON_MAX_CHARS
        assert salience.reason_truncated is True

    def test_a_reason_exactly_at_the_cap_is_not_flagged_truncated(self) -> None:
        from distill.rapid_mlx import SALIENCE_REASON_MAX_CHARS, parse_frame_salience

        salience = parse_frame_salience(
            {"adds_information": True, "reason": "r" * SALIENCE_REASON_MAX_CHARS}
        )

        assert salience is not None
        assert salience.reason_truncated is False

    def test_a_non_string_reason_is_refused_not_stringified(self) -> None:
        from distill.rapid_mlx import parse_frame_salience

        salience = parse_frame_salience(
            {"adds_information": True, "reason": {"why": "a structure"}}
        )

        assert salience is not None
        assert salience.reason == ""


class TestSalienceRecording:
    """M4.4 (D-003/D-018): validated salience lands on the frame artifact;
    processing never drops a frame because of it."""

    def test_validated_salience_is_recorded_on_every_frame_kept(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for index in range(2):
            (tmp_path / f"frame{index}.png").write_bytes(b"png")

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            content = _frame_json(adds_information=False, reason="restates the speech")
            return _chat_envelope(content)

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        segments = ({"start": 0.0, "end": 20.0, "text": "the speaker explains"},)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, _warnings = interpreter.interpret(
            [_frame(index + 1, tmp_path / f"frame{index}.png") for index in range(2)],
            transcript_segments=segments,
        )

        # Never dropped, and every kept frame carries the judgment.
        assert len(frames) == 2
        for frame in frames:
            assert frame.salience is not None
            assert frame.salience["adds_information"] is False
            assert frame.salience["reason"] == "restates the speech"

    def test_invalid_salience_stays_absent_on_the_frame(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "frame0.png").write_bytes(b"png")

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            return _chat_envelope(_frame_json(adds_information="false", reason="stringly"))

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        segments = ({"start": 0.0, "end": 20.0, "text": "context"},)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, _warnings = interpreter.interpret(
            [_frame(1, tmp_path / "frame0.png")], transcript_segments=segments
        )

        assert frames[0].reading is not None  # the reading itself is fine
        assert frames[0].salience is None  # absent, never guessed


class TestFrameSalienceToggle:
    """M4.5 (D-017): top-level frame_salience, default on, user-disableable,
    cache_key=True - on and off yield different bundle keys."""

    def test_defaults_on_and_is_disableable_and_keys_the_cache(self) -> None:
        default = resolve_run_config({}).options
        disabled = resolve_run_config({"frame_salience": False}).options

        assert default.frame_salience is True
        assert disabled.frame_salience is False
        assert default.opts_hash("local") != disabled.opts_hash("local")
        assert default.cache_payload("local")["frame_salience"] is True

    def test_disabled_salience_builds_no_window_and_records_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "frame0.png").write_bytes(b"png")
        prompts: list[str] = []

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            [message] = body["messages"]
            prompts.append(next(p["text"] for p in message["content"] if p["type"] == "text"))
            return _chat_envelope(_frame_json(adds_information=True, reason="claims to add"))

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        segments = ({"start": 0.0, "end": 20.0, "text": "context"},)

        interpreter = FrameInterpreter(
            LocalVisionConfig(), probe=_available_probe, frame_salience=False
        )
        frames, _warnings = interpreter.interpret(
            [_frame(1, tmp_path / "frame0.png")], transcript_segments=segments
        )

        assert "adds_information" not in prompts[0]
        assert frames[0].salience is None


class TestFilteredRenderView:
    """M4.6 (D-006): the stored render always carries every frame plus its
    salience annotation; the filtered view is read-time, marked
    non-authoritative, and never written back."""

    def _frames(self, tmp_path: Path) -> list[FrameArtifact]:
        import dataclasses as dc

        base = _frame(1, tmp_path / "a.png", extracted_text="adds a diagram")
        adds = dc.replace(
            base,
            salience={
                "adds_information": True,
                "reason": "shows a diagram",
                "reason_truncated": False,
            },
        )
        redundant = dc.replace(
            _frame(2, tmp_path / "b.png", extracted_text="the same words"),
            salience={
                "adds_information": False,
                "reason": "restates the speech",
                "reason_truncated": False,
            },
        )
        unjudged = _frame(3, tmp_path / "c.png", extracted_text="no judgment")
        return [adds, redundant, unjudged]

    def test_the_stored_render_keeps_all_frames_with_annotations(self, tmp_path: Path) -> None:
        from distill.render import render_markdown

        rendered = render_markdown("example.mp4", 30.0, None, self._frames(tmp_path), [])

        assert "adds a diagram" in rendered
        assert "the same words" in rendered
        assert "no judgment" in rendered
        assert "restates the speech" in rendered  # the annotation, not a drop

    def test_the_filtered_view_drops_only_judged_redundant_frames(self, tmp_path: Path) -> None:
        from distill.render import render_filtered_markdown

        rendered = render_filtered_markdown("example.mp4", 30.0, None, self._frames(tmp_path), [])

        assert "adds a diagram" in rendered
        assert "the same words" not in rendered  # judged redundant: dropped
        assert "no judgment" in rendered  # absent salience is not redundancy
        assert "Non-authoritative" in rendered
        assert "every frame" in rendered  # points the reader at the stored render

    def test_salience_survives_the_serialize_round_trip(self, tmp_path: Path) -> None:
        """The judgment must be durable: a resumed run re-renders from
        deserialized frames, and losing salience there silently strips every
        annotation while the bundle key still claims salience was on."""
        import dataclasses as dc

        from distill.artifacts import FrameArtifact, RedactionState, serialize

        frame = dc.replace(
            _frame(1, tmp_path / "a.png", extracted_text="text"),
            salience={
                "adds_information": True,
                "reason": "shows a diagram",
                "reason_truncated": False,
            },
        )

        document = serialize(frame)
        rebuilt = FrameArtifact.from_document(document, redaction=RedactionState.APPLIED)

        assert frame.salience is not None
        assert rebuilt.salience is not None
        assert dict(rebuilt.salience) == dict(frame.salience)

    def test_volunteered_salience_without_a_window_is_not_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A judgment against speech the model was never shown is not a
        judgment: no transcript window for this frame means absent salience,
        whatever the model volunteers (D-003)."""
        (tmp_path / "frame0.png").write_bytes(b"png")

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            return _chat_envelope(_frame_json(adds_information=False, reason="volunteered"))

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        # Transcript ends at 5s; the frame sits far outside any window.
        segments = ({"start": 0.0, "end": 5.0, "text": "early speech"},)
        far_frame = FrameArtifact(
            index=1,
            timestamp_sec=900.0,
            path=str(tmp_path / "frame0.png"),
            relative_path="frames/frame0.png",
            extracted_text="",
        )

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, _warnings = interpreter.interpret([far_frame], transcript_segments=segments)

        assert frames[0].reading is not None
        assert frames[0].salience is None

    def test_a_credential_straddling_the_reason_cap_does_not_survive(self) -> None:
        """Redact-then-cap (D-010): cutting first can split a credential
        mid-syntax so the redactor no longer matches it, storing the secret
        whole - the live-repro'd landing-review finding."""
        from distill.rapid_mlx import SALIENCE_REASON_MAX_CHARS, parse_frame_salience

        filler = ("visible words " * 40)[: SALIENCE_REASON_MAX_CHARS - 20]
        secret_url = "https://user:correct-horse-battery-staple@example.com"

        salience = parse_frame_salience({"adds_information": True, "reason": filler + secret_url})

        assert salience is not None
        assert "correct-horse-battery-staple" not in salience.reason

    def test_the_composed_request_body_asks_for_salience_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The prompt builder owns the response schema. The transport used to
        append a second, closed field list - the LAST thing the model read -
        which omitted the salience fields, so no run ever recorded one."""
        (tmp_path / "frame0.png").write_bytes(b"png")
        request_texts: list[str] = []

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            [message] = body["messages"]
            request_texts.append(next(p["text"] for p in message["content"] if p["type"] == "text"))
            return _chat_envelope(_frame_json(adds_information=True, reason="adds"))

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        segments = ({"start": 0.0, "end": 20.0, "text": "spoken context"},)

        interpreter = FrameInterpreter(LocalVisionConfig(), probe=_available_probe)
        frames, _warnings = interpreter.interpret(
            [_frame(1, tmp_path / "frame0.png")], transcript_segments=segments
        )

        [request_text] = request_texts
        assert "adds_information" in request_text
        assert request_text.count("Return compact JSON") == 1
        assert frames[0].salience is not None

    def test_an_all_redundant_filtered_view_returns_prose_not_an_error(
        self, tmp_path: Path
    ) -> None:
        import dataclasses as dc

        from distill.render import render_filtered_markdown

        redundant = dc.replace(
            _frame(1, tmp_path / "a.png", extracted_text="words"),
            salience={
                "adds_information": False,
                "reason": "restates",
                "reason_truncated": False,
            },
        )

        rendered = render_filtered_markdown("example.mp4", 10.0, None, [redundant], [])

        assert "Non-authoritative" in rendered
        assert "judged redundant" in rendered

    def test_the_pipeline_seam_passes_the_transcript_to_the_interpreter(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from distill.artifacts import RedactionState, Transcript
        from distill.run_orchestrator import interpret_frames

        (tmp_path / "frame0.png").write_bytes(b"png")

        def fake_urlopen(
            method: str, url: str, body: Any = None, timeout_sec: float = 30.0, **_: Any
        ) -> Any:
            if url.rstrip("/").endswith("/models"):
                return _models_body(DEFAULT_MODEL)
            return _chat_envelope(_frame_json(adds_information=True, reason="adds"))

        monkeypatch.setattr("distill.rapid_mlx._urlopen_json", fake_urlopen)
        transcript = Transcript(
            language="en",
            segments=({"start": 0.0, "end": 20.0, "text": "spoken"},),
            redaction=RedactionState.APPLIED,
        )

        frames, _warnings = interpret_frames(
            [_frame(1, tmp_path / "frame0.png")],
            resolve_run_config({}).options,
            None,
            transcript=transcript,
        )

        assert frames[0].salience is not None


def test_diagnostics_report_every_entry_in_the_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chain's diagnostics have to be about the chain, not about entry 0.

    The command exists to answer "why is vision not working". With a chain that
    question is per entry: one endpoint may be unauthenticated, another
    unreachable, a third fine. Reporting only the first turns a four-entry
    misconfiguration into one line about one endpoint.

    Each entry reports the env var its credential comes from and whether that
    variable is set - never the value. A name is diagnostics; a value is a
    secret, and this command's whole output is meant to be pasteable.
    """
    monkeypatch.setenv("ENTRY_ZERO_KEY", "sk-not-printed-anywhere")
    monkeypatch.delenv("ENTRY_ONE_KEY", raising=False)
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "api_key_env": "ENTRY_ZERO_KEY",
                    },
                    {
                        "model": "qwen3-vl:32b",
                        "base_url": "http://127.0.0.1:9000/v1",
                        "api_key_env": "ENTRY_ONE_KEY",
                    },
                ]
            }
        )
    )
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        "distill.pipeline.probe_local_vision",
        lambda config: SimpleNamespace(
            available=config.model == "qwen3-vl:32b",
            backend="rapid-mlx",
            model=config.model,
            base_url=config.base_url,
            code=None if config.model == "qwen3-vl:32b" else "local_vision_auth_rejected",
            message="",
            detail={},
        ),
    )

    report = distill_session.local_vision_diagnostics({})

    entries = report["endpoints"]
    assert [entry["model"] for entry in entries] == ["qwen3-vl:8b", "qwen3-vl:32b"]
    assert [entry["outcome"] for entry in entries] == ["unavailable", "selected"]
    assert entries[0]["credential_env"] == "ENTRY_ZERO_KEY"
    assert entries[0]["credential_set"] is True
    assert entries[1]["credential_set"] is False
    # The name is diagnostics; the value never is.
    assert "sk-not-printed-anywhere" not in json.dumps(report)


def test_diagnostics_do_not_tell_you_to_start_a_server_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`setup_command` answers "nothing is running"; it is noise when one is.

    An operator whose endpoint answered and whose *credential* was rejected does
    not need to be told to start a server. Printing it anyway is the output
    suggesting the wrong diagnosis, which is what Gate 3 asks about.
    """
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        "distill.pipeline.probe_local_vision",
        lambda config: SimpleNamespace(
            available=True,
            backend="rapid-mlx",
            model=config.model,
            base_url=config.base_url,
            code=None,
            message="",
            detail={},
        ),
    )

    report = distill_session.local_vision_diagnostics({})

    assert "setup_command" not in report
    assert "rapid_mlx_note" not in report


def test_a_rejected_credential_does_not_read_as_a_server_that_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 3: the output must point at the actual problem.

    A live endpoint that answers 401 is a *credential* problem. The old output
    printed `setup_command: rapid-mlx serve ...` and a note that the server
    must already be running - for a server that was running and had just
    replied. An operator following that restarts a healthy server and learns
    nothing.

    What the report has to carry instead is the endpoint's own code, and the
    credential variable it used, so the next thing to check is obvious.
    """
    monkeypatch.setenv("A_KEY", "sk-whatever")
    (tmp_path / "distill.local-vision.json").write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model": "qwen3-vl:8b",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "api_key_env": "A_KEY",
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        "distill.pipeline.probe_local_vision",
        lambda config: SimpleNamespace(
            available=False,
            backend="rapid-mlx",
            model=config.model,
            base_url=config.base_url,
            code="local_vision_auth_rejected",
            message="endpoint rejected the credential (401)",
            detail={"status": 401},
        ),
    )

    report = distill_session.local_vision_diagnostics({})

    (entry,) = report["endpoints"]
    assert entry["code"] == "local_vision_auth_rejected"
    assert entry["credential_env"] == "A_KEY"
    assert entry["credential_set"] is True
    assert "401" in json.dumps(report)
    # The server answered. Nothing in the report may suggest starting one.
    assert "setup_command" not in report
    assert "rapid_mlx_note" not in report


def test_a_refused_endpoint_does_not_read_as_a_server_that_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refused-request twin of the auth-rejection test above: an endpoint
    that answered HTTP 400 to the completion attempt is up and saying no about
    the request (LM Studio to `response_format`, a 404 for an unknown model).
    `setup_command` answers "nothing is running"; a server that just refused
    one is the wrong diagnosis, and an operator following it restarts a
    healthy server and learns nothing."""
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        "distill.pipeline.probe_local_vision",
        lambda config: SimpleNamespace(
            available=False,
            backend="rapid-mlx",
            model=config.model,
            base_url=config.base_url,
            code="local_vision_request_refused",
            message="Local vision endpoint refused the request (HTTP 400)",
            detail={"status": 400},
        ),
    )

    report = distill_session.local_vision_diagnostics({})

    (entry,) = report["endpoints"]
    assert entry["code"] == "local_vision_request_refused"
    assert entry["detail"]["status"] == 400
    # The server answered. Nothing in the report may suggest starting one.
    assert "setup_command" not in report
    assert "rapid_mlx_note" not in report


@pytest.mark.parametrize("count", [0, 1, 2])
def test_probe_uses_final_timeout_and_single_model_override_keeps_address(
    count, monkeypatch, tmp_path
):
    from distill import pipeline, source
    from distill.configuration import resolve_run_config

    args: dict[str, Any] = {"local_vision_timeout_sec": 2}
    monkeypatch.setenv("DISTILL_CONFIG_DIR", str(tmp_path))
    if count:
        entries = [
            {"model": f"reader-{i}", "base_url": f"http://127.0.0.1:{9999 - i}/v1"}
            for i in range(count)
        ]
        (tmp_path / "distill.json").write_text(json.dumps({"local_vision": {"endpoints": entries}}))
    if count == 1:
        args["local_vision_model"] = "override"
    seen = []

    def probe(config):
        seen.append((config.model, config.base_url, config.timeout_sec))
        return _available_probe(config)

    monkeypatch.setattr(pipeline, "probe_local_vision", probe)
    report = pipeline.local_vision_diagnostics(args)
    assert all(e[2] == report["config"]["timeout_sec"] == 2 for e in seen)
    assert len(seen) == max(1, count)
    if count == 1:
        assert seen == [("override", "http://127.0.0.1:9999/v1", 2)]
        assert report["config"]["base_url"] == report["endpoints"][0]["base_url"]
        assert report["config"]["model"] == "override"
    monkeypatch.setattr(source, "_probe_endpoint", lambda c: probe(c).available)
    options = resolve_run_config(args).options
    source._resolved_for(options, "fingerprint", "local", None)
    assert seen[-1] == seen[0] and len(seen) == max(1, count) + 1
