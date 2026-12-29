# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Define run-wide training-token capture settings.

```yaml
env:
  nemo_gym:
    token_id_capture:
      enabled: true
      dir: /tmp/nemo_gym_token_id_captures  # The writer and consumer share this node-local directory.
      sink: my_pkg.sinks:MyDataPlaneSink   # This optional sink replaces the file store.
      lineage_store: my_pkg.sinks:MyResolver  # Required with a custom sink (same backend namespace).
      delta_records: true                  # Store RESOLVED continuations as parent-relative suffixes.
      max_mask_fraction: 0.5               # Abort a run that is mostly producing masked rollouts.

my_model:
  responses_api_models:
    custom_model:
      token_id_capture_non_generating_requests:
        - method: GET
          path: /custom/metadata
```

Evaluation capture uses ``/ng-rollout/<id>/...``.
Training capture uses ``/ng-rollout/<id>/training-token-capture/...``.
Training capture records token ids and log probabilities.
Evaluation capture records request and response summaries.
A run can enable either path independently.
Training capture applies through the static agent flag or run-level ``all_agents``.
Native agents normally leave the static flag disabled.
Their responses already carry token ids.
The top-level ``model_call_capture_dir`` is the fallback file-store directory.

Choosing where records go
-------------------------
``sink`` names a class implementing ``TokenSink``, as ``module.path:ClassName``.
Each server process constructs its sink at app startup.
A framework must make that class importable in the server process.
A configured sink replaces the file store.
Consumers construct and inject their ``TokenSource`` in their own process.
Consumers call ``TokenSource.freeze`` to obtain an atomic snapshot.
Consumers retire that exact snapshot with its ``snapshot_id`` and version.
Uvicorn workers use spawned processes.
They do not inherit a sink installed by a launcher.
Configure the sink here so each worker builds its own.
Programmatic installation must occur inside the serving process.

Choosing who reads them back
----------------------------
``rebuild_response`` controls whether Gym rebuilds a finished rollout.
Gym freezes captured records before rebuilding ``response.output``.
Rebuilding does not retire the frozen snapshot.
Gym retires a successful build only after durable handoff.
Retirement uses the frozen ``snapshot_id`` and version.
Failed or masked builds retain their capture evidence.
Set it to false when a framework reads through its own ``TokenSource``.
Gym then stops after the write.
Read ownership is independent of write ownership.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nemo_gym.models.token_capture.protocols import (
    LineageResolver,
    ParentResolutionMode,
    TokenSink,
    installed_lineage_store,
    installed_token_sink,
)


logger = logging.getLogger(__name__)

TOKEN_CAPTURE_BLOCK = "token_id_capture"
ExternalStagingBackend = Literal["vllm_worker", "megatron_worker", "dynamo_worker"]


class NonGeneratingRequest(BaseModel):
    """Declare one exact model request that cannot return policy-generated content."""

    model_config = ConfigDict(extra="forbid")

    method: str
    path: str

    @field_validator("method", mode="before")
    @classmethod
    def _normalize_method(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("method must be a string")
        method = value.upper()
        if not method or not method.isascii() or not method.isalpha():
            raise ValueError("method must be an HTTP method without wildcards")
        return method

    @field_validator("path")
    @classmethod
    def _validate_path(cls, path: str) -> str:
        if not path.startswith("/"):
            raise ValueError("path must start with '/'")
        if any(character in path for character in "?#*{}"):
            raise ValueError("path must be exact and cannot contain query strings, fragments, or wildcards")
        return path


class TokenCaptureSettings(BaseModel):
    """The ``token_id_capture`` block."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Capture model calls from every agent.
    # The default keeps capture scoped by each agent's ``token_id_capture`` setting.
    all_agents: bool = False
    # Where the default file store writes.
    # Falls back to ``model_call_capture_dir``.
    dir: Path | None = None
    # ``module.path:ClassName`` implementing TokenSink, constructed per server process.
    sink: str | None = None
    # Keyword arguments for that constructor.
    # A real transport needs explicit endpoint, client, or credential wiring.
    # Use ``${oc.env:VAR}`` for secrets instead of writing them here.
    sink_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Optional process-shared resolver over entries committed by the sink.
    # Both clients must use the same backend namespace.
    lineage_store: str | None = None
    lineage_store_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Whether Gym freezes capture records and rebuilds the response.
    # Finalization does not retire the frozen snapshot.
    # Durable delivery permits retirement by snapshot id and version.
    rebuild_response: bool = True
    # Fingerprints match assistant content; source_history matches committed source
    # prefixes and starts a root without a parent when no unique match exists.
    parent_resolution: ParentResolutionMode = "fingerprint"
    # Requires an RL worker that verifies tokenized prefix stability before splicing.
    # Keep disabled when serving with workers that only verify message boundaries.
    allow_system_suffix: bool = False
    # A custom sink normally needs a resolver over the same backend namespace.
    # Without one, every multi-call continuation is unresolved and masked.
    # This flag permits that degraded behavior explicitly.
    allow_unresolved_continuations: bool = False
    # Store resolved prompts as suffixes of their verified parent tokens.
    # This avoids repeatedly storing the growing full prompt.
    # Root and unresolved records remain full-prompt reconstruction anchors.
    delta_records: bool = False
    # Whether an incomplete snapshot always masks the sample.
    # Incomplete means a model call registered its capture intent and never committed a record.
    # ``False`` keeps the sample when terminal attribution delivered its chain whole, which
    # places the uncaptured call outside the trajectory the verifier scored.
    mask_incomplete_when_attributed: bool = True
    # Abort when the finalized-rollout masked fraction exceeds this limit.
    # Enforcement begins after ``mask_fraction_min_samples`` observations.
    # ``None`` disables the kill switch.
    max_mask_fraction: float | None = None
    mask_fraction_min_samples: int = 50
    # Store token deltas in framework-owned storage.
    # The inference worker writes each delta before returning commit coordinates.
    # The shared lineage store records call metadata.
    # It also makes committed parents visible to every serving worker.
    # No additional in-memory coordinator is used.
    external_staging: bool = False
    # Every backend stages a canonical delta before returning coordinates.
    # ``dynamo_worker`` serves the policy model server, which sets ``dynamo_frontend: true``.
    external_staging_backend: ExternalStagingBackend = "vllm_worker"
    # Admit a harness context rewrite as a new capture root instead of poisoning the rollout.
    #
    # OpenCode compaction rewrites the context twice per boundary. (A) The summary call S runs
    # on the head of the history with every tool output truncated to 2 000 chars: same
    # model-authored turns as the last head call c_k, different tool results, so its context
    # digest fails. (B) S's output (the summary) becomes the newest model-authored item of the
    # next request, rendered on a much shorter context ([system, user "What did we do so far?",
    # assistant(summary), optional retained tail, user "Continue ..."]); later summary requests
    # hide the previous summary and carry the last post-compaction output as their newest item.
    # Neither request matches a verified continuation, so by default both are recorded as
    # ``unresolved_parent`` and the whole rollout is finalized as a placeholder. With this flag
    # the resolver admits each as a ``text`` root whose ``CallRecord`` carries
    # ``boundary_parent_call_id``: for (A) the call whose turns it repeats (tool-result-tolerant
    # digest verifies, boundary = c_k); for (B) the committed call that produced the most
    # recently committed output the request carries, provided it ran on a longer context than
    # that item's position (boundary = S, or the last post-compaction call). The new root reuses
    # no tokens; the boundary only orders the rollout's segments (three roots per compaction:
    # the ordinary chain, the summary call, the post-compaction chain). Ambiguous output matches
    # and edited user or assistant turns stay unresolved. Requires ``external_staging``. Ordinary
    # (``parent_resolution: fingerprint``) capture only: refused with ``source_history``, whose
    # candidate admission never consults the resolver (this also holds for the two knobs below).
    rebase_on_output_match: bool = False
    # Admit ANY unresolved continuation as a plain ``text`` root (no boundary link, no failure
    # row). This is the blunt instrument: it also fixes compaction, but it silently accepts a
    # genuinely edited or corrupted history (rewritten assistant text, altered tool results) as a
    # fresh root, so earlier policy-generated tokens re-enter training as prompt context with no
    # verified lineage and no signal that anything went wrong. Prefer ``rebase_on_output_match``,
    # which keeps that guarantee; enable this only for harnesses whose rewrites cannot be
    # fingerprinted.
    unresolved_as_root: bool = False
    # Upper bound on the number of distinct context rewrites (distinct ``boundary_parent_call_id``
    # values among committed rows) one rollout may hold; a retried request under an already
    # committed boundary is never refused. One OpenCode compaction commits TWO rewrites (the
    # summary request and the post-compaction request; a ``compaction.prune`` that clears old tool
    # outputs commits one more), so a bound of 2N allows N compactions and the next summary request
    # gets the empty length completion. The cap counts rewrites, not compactions: a harness-side
    # compaction count to report next to it is N, not 2N.
    # Requires ``rebase_on_output_match``. When the bound is reached the next rebased request is
    # NOT admitted and is NOT recorded as a failure; the capture context is marked
    # ``compaction_cap_exceeded`` and the vLLM model server answers it with the same empty
    # ``finish_reason="length"`` completion it uses for a context-length overflow, without
    # forwarding to the engine, so the harness ends its turn cleanly and the rollout is scored on
    # the work done so far (the v1 "max compaction is scored, not masked" rule). ``None`` means
    # unlimited.
    max_context_rewrites_per_rollout: int | None = Field(default=None, ge=1)
    # Name of the environment variable containing the manifest-route bearer token.
    # The serving process reads the token without adding it to serialized configuration.
    control_auth_token_env: str = Field(
        default="NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN",
        min_length=1,
    )

    @model_validator(mode="after")
    def _validate_context_rewrite_settings(self) -> "TokenCaptureSettings":
        if self.max_context_rewrites_per_rollout is not None and not self.rebase_on_output_match:
            raise ValueError(
                "token_id_capture.max_context_rewrites_per_rollout counts rebased roots and therefore "
                "requires token_id_capture.rebase_on_output_match: true"
            )
        # Only the external-staging admission path (``resolve_parent`` -> ``CaptureAdmission``)
        # turns a REBASED / unresolved-as-root resolution into a text root with the right
        # custody columns. The legacy local-capture builder has no REBASED branch and would
        # fall through to token-prefix matching, so these knobs are refused without it.
        for name in ("rebase_on_output_match", "unresolved_as_root"):
            if getattr(self, name) and not self.external_staging:
                raise ValueError(f"token_id_capture.{name} requires token_id_capture.external_staging: true")
            # ``parent_resolution: source_history`` (framework-owned context) admits every call through
            # source-prefix candidates (``sink._admit_candidate``) and never consults the fingerprint
            # resolver, so these knobs (and the cap, which requires rebase) would be silently inert there.
            if getattr(self, name) and self.parent_resolution == "source_history":
                raise ValueError(
                    f"token_id_capture.{name} applies to ordinary fingerprint capture only and cannot be "
                    "combined with token_id_capture.parent_resolution: source_history"
                )
        return self

    def resolve_control_auth_token(self) -> str:
        """Read the control secret without serializing it into run config."""
        token = os.environ.get(self.control_auth_token_env)
        if not token:
            raise ValueError(
                "token_id_capture.external_staging requires a control bearer in "
                f"environment variable {self.control_auth_token_env}"
            )
        return token


class TokenCaptureConfig(BaseModel):
    """The capture block plus the one top-level key it falls back to."""

    model_config = ConfigDict(extra="ignore")

    token_id_capture: TokenCaptureSettings = TokenCaptureSettings()
    # Shared with evaluation capture, which owns it, so it stays top-level.
    model_call_capture_dir: Path | None = None

    @model_validator(mode="after")
    def _validate(self) -> "TokenCaptureConfig":
        block = self.token_id_capture
        if block.allow_system_suffix and block.parent_resolution != "source_history":
            raise ValueError("allow_system_suffix requires parent_resolution=source_history")
        if block.allow_system_suffix and block.external_staging_backend != "vllm_worker":
            raise ValueError("allow_system_suffix requires external_staging_backend=vllm_worker")
        # dynamo_worker is NeMo RL's vLLM engine behind Dynamo's frontend; the dialect measures through a chat call.
        if block.parent_resolution == "source_history" and (
            not block.external_staging or block.external_staging_backend not in ("vllm_worker", "dynamo_worker")
        ):
            raise ValueError("parent_resolution=source_history requires external vLLM or Dynamo staging")
        if block.external_staging and not block.enabled:
            raise ValueError("token_id_capture.external_staging requires token_id_capture.enabled")
        if block.external_staging and block.rebuild_response:
            raise ValueError(
                "token_id_capture.external_staging requires rebuild_response=false because the "
                "framework owns staged-record finalization"
            )
        if block.external_staging_backend != "vllm_worker" and not block.external_staging:
            raise ValueError("token_id_capture.external_staging_backend requires external_staging=true")
        if not block.enabled:
            # Keep inactive settings for templated configurations.
            # A run may toggle only ``enabled``.
            return self
        if block.sink is not None:
            if block.dir is not None:
                # The custom sink replaces the configured directory.
                # Warn because no files will appear there.
                logger.warning(
                    "token_id_capture.dir is set alongside token_id_capture.sink. The sink replaces "
                    "the file store, so %s will not be written to.",
                    block.dir,
                )
            self._require_resolver(block)
            return self
        directory = self.resolved_dir()
        if directory is None:
            # A programmatic sink replaces the file store.
            # That process does not need a directory.
            if installed_token_sink() is not None:
                self._require_resolver(block)
                return self
            if not block.rebuild_response:
                return self
            raise ValueError("token_id_capture requires a directory or sink")
        if not directory.is_absolute():
            raise ValueError("training-token capture directory must be an absolute path")
        return self

    @staticmethod
    def _require_resolver(block: TokenCaptureSettings) -> None:
        """Require a resolver whenever a custom sink stores lineage.

        A missing resolver makes every continuation unresolved.
        Current reconstruction refuses to guess across that boundary.
        """
        if block.lineage_store is not None or installed_lineage_store() is not None:
            return
        if block.allow_unresolved_continuations:
            logger.warning(
                "token_id_capture has a custom sink and no lineage_store: every continuation "
                "will resolve UNRESOLVED and multi-call rollouts will be masked."
            )
            return
        raise ValueError(
            "token_id_capture has a custom sink but no lineage_store, so no continuation can "
            "resolve its parent and every multi-call rollout will be masked. Configure "
            "token_id_capture.lineage_store on the same backend as the sink, or set "
            "token_id_capture.allow_unresolved_continuations: true to accept the loss."
        )

    @property
    def enabled(self) -> bool:
        return self.token_id_capture.enabled

    def resolved_dir(self) -> Path | None:
        return self.token_id_capture.dir or self.model_call_capture_dir

    def build_sink(self) -> TokenSink | None:
        """Construct the configured sink.

        Return ``None`` when the file store is in use.
        Call this once in each server process.
        Launcher-installed sinks do not reach spawned workers.
        """
        target = self.token_id_capture.sink
        if not self.token_id_capture.enabled or target is None:
            return None
        return self._build_endpoint(target, self.token_id_capture.sink_kwargs, TokenSink, "sink")

    def build_lineage_store(self) -> LineageResolver | None:
        """Construct the configured request-time lineage store."""
        target = self.token_id_capture.lineage_store
        if not self.token_id_capture.enabled or target is None:
            return None
        return self._build_endpoint(
            target,
            self.token_id_capture.lineage_store_kwargs,
            LineageResolver,
            "lineage_store",
        )

    @staticmethod
    def _build_endpoint(target: str, kwargs: dict[str, Any], protocol: type, kind: str):
        if ":" not in target:
            raise ValueError(f"token_id_capture.{kind} must be 'module.path:ClassName' (got {target!r})")
        module_path, _, class_name = target.partition(":")
        try:
            factory = getattr(import_module(module_path), class_name)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"could not load token_id_capture.{kind} {target!r}: {error}") from error
        try:
            endpoint = factory(**kwargs)
        except TypeError as error:
            raise ValueError(
                f"could not construct token_id_capture.{kind} {target!r} with {kind}_kwargs={sorted(kwargs)}: {error}"
            ) from error
        # Validate the endpoint at startup.
        # A missing lifecycle method can make incomplete capture look complete.
        missing = [name for name in sorted(protocol.__protocol_attrs__) if not callable(getattr(endpoint, name, None))]
        if missing or not isinstance(endpoint, protocol):
            raise ValueError(
                f"token_id_capture.{kind} {target!r} does not satisfy {protocol.__name__}: "
                f"{', '.join(missing) or 'attribute check failed'}"
            )
        return endpoint


def token_capture_config(global_config_dict: Any) -> TokenCaptureConfig:
    """Read the capture settings out of a global config dict."""
    return TokenCaptureConfig.model_validate(global_config_dict or {})


def token_capture_enabled_for_agent(
    global_config_dict: Any,
    agent_name: str | None,
    *,
    config: TokenCaptureConfig | None = None,
) -> bool:
    """Return whether one configured agent participates in capture.

    Pass ``config`` when the caller already validated ``global_config_dict``.
    A caller that checks many rollouts then validates the global config once instead of once per check.
    """
    if config is None:
        config = token_capture_config(global_config_dict)
    settings = config.token_id_capture
    if not settings.enabled:
        return False
    if settings.all_agents:
        return True
    if not agent_name or not isinstance(global_config_dict, Mapping):
        return False
    server_entry = global_config_dict.get(agent_name)
    if not isinstance(server_entry, Mapping):
        return False
    agents = server_entry.get("responses_api_agents")
    if not isinstance(agents, Mapping):
        return False
    return any(
        bool(agent_config.get("token_id_capture", False))
        for agent_config in agents.values()
        if isinstance(agent_config, Mapping)
    )


# Serves the names this module had before token_id_capture was renamed token_capture, with a warning.
from nemo_gym._moved_paths import moved_names_getattr  # noqa: E402


__getattr__ = moved_names_getattr(__name__)
