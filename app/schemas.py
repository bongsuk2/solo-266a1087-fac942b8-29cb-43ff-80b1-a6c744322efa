"""Pydantic request models for gradient shard submissions."""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class SubmissionRequest(BaseModel):
    """One gradient shard (or an overflow notice) reported by one card.

    A report with ``overflow=true`` means the card hit a gradient overflow on
    this step; ``gradient`` / ``sample_count`` are then ignored.

    When shard freezing is enabled, ``token`` must carry the current report
    token for ``shard_id`` as published by ``GET /status``. Both gradient and
    overflow reports are gated by it; when freezing is disabled the field is
    ignored and the original token-less payload keeps working.
    """

    model_config = ConfigDict(populate_by_name=True)

    step: int = Field(ge=0, description="Training step this report belongs to.")
    card_id: int = Field(ge=0, description="Zero-based card index.")
    shard_id: int = Field(ge=0, description="Zero-based weight shard index.")
    sample_count: int = Field(
        default=0,
        ge=0,
        description="Number of samples processed by this card on this step.",
    )
    gradient: list[float] | None = Field(
        default=None,
        description="Average gradient shard; length must equal shard_size.",
    )
    overflow: bool = Field(
        default=False,
        description="Set to true when this card's gradient overflowed on this step.",
    )
    token: str | int | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "token", "report_token", "shard_token", "marker", "mark"
        ),
        description=(
            "Per-shard report token from GET /status. Required when shard "
            "freezing is enabled, ignored otherwise."
        ),
    )

    def token_value(self) -> str | None:
        return None if self.token is None else str(self.token)


class FreezeRequest(BaseModel):
    """Owner request that replaces the set of frozen shards for this step.

    ``step`` must equal the server's current step; the requested list applies
    from now on and stays in force across steps until the next modification.
    """

    model_config = ConfigDict(populate_by_name=True)

    step: int = Field(ge=0, description="Must equal the current training step.")
    frozen_shards: list[int] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "frozen_shards",
            "shards",
            "frozen",
            "freeze",
            "frozen_shard_ids",
            "shard_ids",
        ),
        description="Zero-based shard ids to freeze; every other shard trains.",
    )

    def shard_ids(self) -> list[int]:
        # Plain list keeps ordering irrelevant; duplicates are harmless.
        return [int(s) for s in self.frozen_shards]

    def unique_shard_ids(self) -> set[int]:
        return {int(s) for s in self.frozen_shards}
