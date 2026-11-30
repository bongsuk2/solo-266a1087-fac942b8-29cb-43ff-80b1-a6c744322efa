"""Tests for local configuration loading and validation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.config import ConfigError, load_config


def _write(tmp_path, payload: dict) -> str:
    path = tmp_path / "task.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_load_values_config(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.5,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
        },
    )
    cfg = load_config(path)
    assert cfg.num_cards == 2
    assert cfg.num_shards == 2
    assert cfg.expected_shards == 4
    np.testing.assert_array_equal(cfg.initial_weights, [1.0, 2.0, 3.0, 4.0])


def test_load_shape_fill_config(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 3,
            "shard_size": 3,
            "learning_rate": 0.1,
            "initial_weights": {"shape": 6, "fill": 0.25},
        },
    )
    cfg = load_config(path)
    np.testing.assert_array_equal(cfg.initial_weights, np.full(6, 0.25))


def test_load_npy_file_config(tmp_path) -> None:
    weight_path = tmp_path / "w.npy"
    np.save(weight_path, np.arange(5, dtype=np.float64))
    path = _write(
        tmp_path,
        {
            "num_cards": 1,
            "shard_size": 5,
            "learning_rate": 0.1,
            "initial_weights": {"file": "w.npy"},
        },
    )
    cfg = load_config(path)
    np.testing.assert_array_equal(cfg.initial_weights, np.arange(5))


def test_missing_file(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.json")


def test_bad_card_count(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 0,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0]},
        },
    )
    with pytest.raises(ConfigError, match="num_cards"):
        load_config(path)


def test_indivisible_shard_size(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 3,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
        },
    )
    with pytest.raises(ConfigError, match="not divisible"):
        load_config(path)


def test_non_finite_initial_weights(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, float("inf")]},
        },
    )
    with pytest.raises(ConfigError, match="finite"):
        load_config(path)


def test_bad_learning_rate(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": -0.1,
            "initial_weights": {"values": [1.0, 2.0]},
        },
    )
    with pytest.raises(ConfigError, match="learning_rate"):
        load_config(path)


def test_freezing_disabled_by_default(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is False
    assert cfg.initial_frozen_shards == frozenset()


def test_freezing_object_config(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": True, "frozen_shards": [1]},
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is True
    assert cfg.initial_frozen_shards == frozenset({1})


def test_freezing_boolean_config(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": True,
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is True
    assert cfg.initial_frozen_shards == frozenset()


def test_freezing_disabled_ignores_list(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": False, "frozen_shards": [0]},
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is False
    assert cfg.initial_frozen_shards == frozenset()


def test_freezing_all_shards_rejected(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": True, "frozen_shards": [0, 1]},
        },
    )
    with pytest.raises(ConfigError, match="every shard"):
        load_config(path)


def test_freezing_out_of_range_shard(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": True, "frozen_shards": [5]},
        },
    )
    with pytest.raises(ConfigError, match="out of range"):
        load_config(path)


def test_freezing_bad_shard_type(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": True, "frozen_shards": ["1"]},
        },
    )
    with pytest.raises(ConfigError, match="integer"):
        load_config(path)


def test_freezing_bare_list_config(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": [0],
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is True
    assert cfg.initial_frozen_shards == frozenset({0})


def test_freezing_top_level_enabled_flag(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "freezing_enabled": True,
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is True
    assert cfg.initial_frozen_shards == frozenset()


def test_freezing_string_enabled_value(tmp_path) -> None:
    path = _write(
        tmp_path,
        {
            "num_cards": 2,
            "shard_size": 2,
            "learning_rate": 0.1,
            "initial_weights": {"values": [1.0, 2.0, 3.0, 4.0]},
            "shard_freezing": {"enabled": "disabled", "frozen_shards": [1]},
        },
    )
    cfg = load_config(path)
    assert cfg.freezing_enabled is False
    assert cfg.initial_frozen_shards == frozenset()
