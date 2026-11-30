"""Stateful gradient aggregation core.

Concurrency model: FastAPI runs the event loop single-threaded and every
public method holds ``asyncio.Lock`` while touching shared state, so the
in-memory state needs no other synchronisation.

Memory bound: only the shards of the *current* step that are currently
trainable are retained (``num_cards * trainable_shards`` entries at most).
Advancing a step drops every reference to the old buffers. Weight snapshots
handed to in-flight downloads are separate ``ndarray`` copies that live until
the response finishes serialising them.

Layered fine-tuning: an owner may freeze a subset of weight shards for the
current step. Frozen shards keep their published weights, accept no reports,
and their buffered gradients are discarded the moment they are frozen. Every
trainable shard carries a report token that cards must echo on ``/submit``;
unfreezing a shard rotates its token, so reports captured before the freeze
cannot be replayed into the newly trainable shard. Tokens of shards that were
never frozen stay valid, and their buffered gradients survive a freeze-list
change.
"""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .config import TaskConfig
from .schemas import SubmissionRequest


class SubmissionError(Exception):
    """A report was structurally valid but unacceptable for the current step."""

    def __init__(self, code: str, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class StepResult:
    """Outcome of the most recently finished step."""

    step: int
    skipped: bool
    num_cards: int
    # Fields below are None for skipped (overflow) steps.
    total_samples: int | None = None
    old_version: int | None = None
    new_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "skipped": self.skipped,
            "num_cards": self.num_cards,
            "total_samples": self.total_samples,
            "old_version": self.old_version,
            "new_version": self.new_version,
        }


# Entry stored per accepted shard: (gradient shard, card's sample count).
_ShardEntry = tuple[np.ndarray, int]


def _new_token() -> str:
    return secrets.token_hex(8)


class GradientAggregator:
    def __init__(self, config: TaskConfig) -> None:
        self._config = config
        self._lock = asyncio.Lock()

        self._current_step = 0
        # (card_id, shard_id) -> entry; only trainable shards are buffered.
        self._buffer: dict[tuple[int, int], _ShardEntry] = {}
        self._overflow_cards: set[int] = set()

        # Shard freezing. ``_frozen_shards`` starts from the configuration and
        # is only changed through the owner endpoint; the change persists
        # across steps until the next modification.
        self._freezing_enabled = config.freezing_enabled
        self._frozen_shards: set[int] = (
            set(config.initial_frozen_shards) if config.freezing_enabled else set()
        )
        if any(
            not 0 <= shard < config.num_shards
            for shard in config.initial_frozen_shards
        ):
            raise ValueError("initial_frozen_shards contains an out-of-range id")
        if self._freezing_enabled and len(self._frozen_shards) == config.num_shards:
            raise ValueError("at least one shard must stay trainable")
        # One report token per shard, rotated whenever the shard changes
        # between frozen and trainable.
        self._tokens: dict[int, str] = {
            shard: _new_token() for shard in range(config.num_shards)
        }

        # Weight version 0 == initial weights. Each SGD update publishes a new
        # immutable version; skipped steps do not publish anything.
        self._weights_version = 0
        self._published_weights = config.initial_weights.copy()

        self._last_result: StepResult | None = None
        # Remember the most recently overflow-skipped step so overflow
        # notices racing in after the skip stay idempotent. Only one step is
        # ever retained (older steps remain plain stale reports).
        self._last_overflow_step: int | None = None

    # ------------------------------------------------------------------ views
    @property
    def _trainable_shards(self) -> list[int]:
        return [
            shard
            for shard in range(self._config.num_shards)
            if shard not in self._frozen_shards
        ]

    @property
    def _expected_reports(self) -> int:
        """(card, trainable shard) pairs required to finish one step."""
        total = self._config.expected_shards
        if self._freezing_enabled:
            total -= self._config.num_cards * len(self._frozen_shards)
        return total

    def _shard_tokens(self) -> dict[str, str]:
        return {
            str(shard): self._tokens[shard]
            for shard in self._trainable_shards
        }

    def _tokens_payload(self) -> dict[str, Any]:
        """Report tokens in the several shapes clients use.

        ``shard_tokens`` is the canonical map; the other keys are aliases so
        training clients written against either spelling keep working.
        """
        tokens = self._shard_tokens()
        return {
            "shard_tokens": tokens,
            "tokens": dict(tokens),
            "report_tokens": dict(tokens),
            "markers": dict(tokens),
        }

    def _shard_views(self) -> list[dict[str, Any]]:
        views = []
        for shard in range(self._config.num_shards):
            frozen = shard in self._frozen_shards
            token = None if frozen else self._tokens[shard]
            views.append(
                {
                    "shard_id": shard,
                    "trainable": not frozen,
                    "frozen": frozen,
                    "token": token,
                    "report_token": token,
                    "marker": token,
                }
            )
        return views

    def _report_rows(self, tokens: dict[str, str]) -> list[dict[str, Any]]:
        return [
            {
                "shard_id": shard,
                "token": tokens[str(shard)],
                "report_token": tokens[str(shard)],
                "marker": tokens[str(shard)],
            }
            for shard in self._trainable_shards
        ]

    async def snapshot_state(self) -> dict[str, Any]:
        """Current step progress, trainable shards and the last finished step."""
        async with self._lock:
            trainable = self._trainable_shards
            tokens = self._shard_tokens()
            return {
                "current_step": self._current_step,
                "received_shards": len(self._buffer),
                "expected_shards": self._expected_reports,
                "overflow_cards": sorted(self._overflow_cards),
                "weights_version": self._weights_version,
                "num_cards": self._config.num_cards,
                "num_shards": self._config.num_shards,
                "freezing_enabled": self._freezing_enabled,
                "frozen_shards": sorted(self._frozen_shards),
                "trainable_shards": trainable,
                **self._tokens_payload(),
                # Explicit report list: the trainable shards plus the marker
                # each gradient/overflow report must carry.
                "reports": self._report_rows(tokens),
                "shards": self._shard_views(),
                "last_result": (
                    self._last_result.to_dict() if self._last_result else None
                ),
            }

    async def published_weights(self) -> tuple[np.ndarray, int, int]:
        """Return a private copy of the newest fully-published weights.

        The copy is taken under the lock; serialisation happens after the lock
        is released, so the next update can publish immediately without
        waiting for an in-flight download to finish. Also returns the weight
        version and the current step captured in the same critical section.
        """
        async with self._lock:
            return (
                self._published_weights.copy(),
                self._weights_version,
                self._current_step,
            )

    # ------------------------------------------------------------- submissions
    async def submit(self, req: SubmissionRequest) -> dict[str, Any]:
        async with self._lock:
            self._validate_identifiers(req)

            if req.step < self._current_step:
                return self._handle_stale(req)

            if req.step > self._current_step:
                raise SubmissionError(
                    "future_step",
                    f"report for step {req.step} while current step is "
                    f"{self._current_step}",
                )

            # Every gradient and overflow notice must name a trainable shard
            # and carry that shard's current report token.
            self._validate_shard_access(req)

            key = (req.card_id, req.shard_id)
            if req.overflow:
                return self._handle_overflow(req)

            # First-wins: a retransmission is acknowledged but never
            # overwrites the already-counted shard.
            if key in self._buffer:
                return self._accepted_response(duplicate=True)

            if req.gradient is None:
                raise SubmissionError(
                    "missing_gradient",
                    "gradient is required when overflow is false",
                    status_code=422,
                )
            if len(req.gradient) != self._config.shard_size:
                raise SubmissionError(
                    "bad_gradient_length",
                    f"gradient shard must have length {self._config.shard_size}, "
                    f"got {len(req.gradient)}",
                    status_code=422,
                )
            if req.sample_count <= 0:
                raise SubmissionError(
                    "bad_sample_count",
                    "sample_count must be a positive integer",
                    status_code=422,
                )

            gradient = np.asarray(req.gradient, dtype=np.float64)
            if not np.all(np.isfinite(gradient)):
                raise SubmissionError(
                    "non_finite_gradient",
                    "gradient contains NaN or infinite values",
                    status_code=422,
                )

            self._buffer[key] = (gradient, req.sample_count)
            return self._maybe_advance()

    def _validate_identifiers(self, req: SubmissionRequest) -> None:
        if not 0 <= req.card_id < self._config.num_cards:
            raise SubmissionError(
                "bad_card_id",
                f"card_id must be in [0, {self._config.num_cards - 1}]",
                status_code=422,
            )
        if not 0 <= req.shard_id < self._config.num_shards:
            raise SubmissionError(
                "bad_shard_id",
                f"shard_id must be in [0, {self._config.num_shards - 1}]",
                status_code=422,
            )

    def _validate_shard_access(self, req: SubmissionRequest) -> None:
        """Reject reports for frozen shards and reports with a stale token."""
        if not self._freezing_enabled:
            # Feature disabled: the original token-less payload stays valid.
            return

        if req.shard_id in self._frozen_shards:
            raise SubmissionError(
                "frozen_shard",
                f"shard {req.shard_id} is frozen for step {self._current_step} "
                "and accepts no reports",
            )

        token = req.token_value()
        expected = self._tokens[req.shard_id]
        if not token:
            raise SubmissionError(
                "missing_token",
                f"shard {req.shard_id} requires its current report token",
                status_code=422,
            )
        if not secrets.compare_digest(token, expected):
            raise SubmissionError(
                "invalid_token",
                f"report token for shard {req.shard_id} is not valid; fetch the "
                "current token from GET /status",
            )

    def _handle_stale(self, req: SubmissionRequest) -> dict[str, Any]:
        # Overflow notices for the just-skipped step stay idempotent: every
        # card is expected to report the overflow, and racing notices may
        # arrive after the first one already advanced the step.
        if req.overflow and req.step == self._last_overflow_step:
            # Even a retry must carry the shard's current marker.
            self._validate_shard_access(req)
            return {
                "status": "duplicate",
                "step": self._current_step,
                "reported_step": req.step,
                "duplicate": True,
                "received_shards": len(self._buffer),
                "expected_shards": self._expected_reports,
                "weights_version": self._weights_version,
            }
        # Any other late report belonging to an old step is invalid.
        raise SubmissionError(
            "stale_step",
            f"step {req.step} is already finished; current step is "
            f"{self._current_step}",
        )

    def _handle_overflow(self, req: SubmissionRequest) -> dict[str, Any]:
        if req.card_id in self._overflow_cards:
            return self._accepted_response(duplicate=True)

        skipped_step = self._current_step
        self._overflow_cards.add(req.card_id)
        self._last_overflow_step = skipped_step

        # Any card overflowing skips the whole step on every card: weights are
        # untouched, every buffered shard is dropped, and the world moves on.
        self._buffer.clear()
        self._overflow_cards.clear()
        self._current_step += 1
        self._last_result = StepResult(
            step=skipped_step,
            skipped=True,
            num_cards=self._config.num_cards,
        )
        return {
            "status": "skipped",
            "step": self._current_step,
            "reported_step": skipped_step,
            "duplicate": False,
            "received_shards": 0,
            "expected_shards": self._expected_reports,
            "weights_version": self._weights_version,
        }

    def _buffer_complete(self) -> bool:
        if len(self._buffer) < self._expected_reports:
            return False
        return all(
            (card, shard) in self._buffer
            for card in range(self._config.num_cards)
            for shard in self._trainable_shards
        )

    def _maybe_advance(self) -> dict[str, Any]:
        if not self._buffer_complete():
            return self._accepted_response(duplicate=False)

        self._publish_update()
        return {
            "status": "updated",
            "step": self._current_step,
            "reported_step": self._current_step - 1,
            "duplicate": False,
            "received_shards": 0,
            "expected_shards": self._expected_reports,
            "weights_version": self._weights_version,
        }

    def _publish_update(self) -> None:
        """Run one sample-weighted SGD over trainable shards and publish.

        Frozen shards contribute no gradient, so their slices of the published
        weights keep the previous values while the whole weight vector is
        published as a new immutable version.
        """
        cfg = self._config
        trainable = self._trainable_shards
        # One representative shard per card; every shard from a card carries
        # that card's sample count.
        representative = trainable[0]
        total_samples = sum(
            self._buffer[(card, representative)][1]
            for card in range(cfg.num_cards)
        )

        aggregated = np.zeros(cfg.weight_size, dtype=np.float64)
        for shard in trainable:
            start = shard * cfg.shard_size
            stop = start + cfg.shard_size
            weighted = np.zeros(cfg.shard_size, dtype=np.float64)
            for card in range(cfg.num_cards):
                grad, count = self._buffer[(card, shard)]
                weighted += grad * count
            aggregated[start:stop] = weighted / total_samples

        old_version = self._weights_version
        # Build the new version immutably, then publish atomically.
        new_weights = self._published_weights - cfg.learning_rate * aggregated
        self._published_weights = np.ascontiguousarray(new_weights, dtype=np.float64)
        self._weights_version += 1

        finished_step = self._current_step
        self._buffer.clear()
        self._overflow_cards.clear()
        self._current_step += 1
        self._last_result = StepResult(
            step=finished_step,
            skipped=False,
            num_cards=cfg.num_cards,
            total_samples=total_samples,
            old_version=old_version,
            new_version=self._weights_version,
        )

    # ----------------------------------------------------------- shard freezing
    async def set_frozen_shards(
        self, step: int, shard_ids: Iterable[int]
    ) -> dict[str, Any]:
        """Owner endpoint: replace the frozen-shard list for ``step``.

        Rejected without touching any state when freezing is disabled, when
        ``step`` is not the current step, when a shard id is out of range, or
        when the request would freeze every shard. Newly frozen shards lose
        their buffered gradients. If the remaining trainable shards already
        hold a full set of reports, the step is published right here.
        """
        async with self._lock:
            if not self._freezing_enabled:
                raise SubmissionError(
                    "freezing_disabled",
                    "shard freezing is not enabled in the task configuration",
                )
            if step != self._current_step:
                raise SubmissionError(
                    "step_mismatch",
                    f"freeze request is for step {step} while current step is "
                    f"{self._current_step}; re-read GET /status and retry",
                )

            requested = set(shard_ids)
            for shard in sorted(requested):
                if not 0 <= shard < self._config.num_shards:
                    raise SubmissionError(
                        "bad_shard_id",
                        f"shard_id must be in [0, {self._config.num_shards - 1}]",
                        status_code=422,
                    )
            if len(requested) == self._config.num_shards:
                raise SubmissionError(
                    "all_shards_frozen",
                    "cannot freeze every shard; at least one shard must stay "
                    "trainable",
                )

            newly_frozen = requested - self._frozen_shards
            newly_trainable = self._frozen_shards - requested

            # Freezing discards the shard's buffered gradients. Unfreezing
            # starts from a clean slate with a fresh token, so reports captured
            # before the freeze cannot be replayed. Shards whose state did not
            # change keep both their buffers and their tokens.
            for shard in newly_frozen:
                for card in range(self._config.num_cards):
                    self._buffer.pop((card, shard), None)
            for shard in newly_frozen | newly_trainable:
                self._tokens[shard] = _new_token()
            self._frozen_shards = requested

            published = False
            if self._buffer_complete():
                self._publish_update()
                published = True

            tokens = self._shard_tokens()
            return {
                "status": "updated" if published else "applied",
                "step": self._current_step,
                "reported_step": self._current_step - 1 if published else None,
                "published": published,
                "frozen_shards": sorted(self._frozen_shards),
                "trainable_shards": self._trainable_shards,
                **self._tokens_payload(),
                "reports": self._report_rows(tokens),
                "shards": self._shard_views(),
                "received_shards": len(self._buffer),
                "expected_shards": self._expected_reports,
                "weights_version": self._weights_version,
                "last_result": (
                    self._last_result.to_dict() if self._last_result else None
                ),
            }

    def _accepted_response(self, duplicate: bool) -> dict[str, Any]:
        return {
            "status": "duplicate" if duplicate else "accepted",
            "step": self._current_step,
            "reported_step": self._current_step,
            "duplicate": duplicate,
            "received_shards": len(self._buffer),
            "expected_shards": self._expected_reports,
            "weights_version": self._weights_version,
        }
