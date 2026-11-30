"""Layered fine-tuning: per-step frozen weight shards and report tokens."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app


def _config(frozen: frozenset[int] = frozenset()) -> TaskConfig:
    # 3 cards x 2 shards of size 2 -> weight size 4.
    return TaskConfig(
        num_cards=3,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        freezing_enabled=True,
        initial_frozen_shards=frozen,
    )


def _disabled_config() -> TaskConfig:
    return TaskConfig(
        num_cards=3,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
    )


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(_config()))


@pytest.fixture()
def frozen_client() -> TestClient:
    return TestClient(create_app(_config(frozenset({1}))))


@pytest.fixture()
def legacy_client() -> TestClient:
    return TestClient(create_app(_disabled_config()))


def _tokens(client: TestClient) -> dict[int, str]:
    status = client.get("/status").json()
    return {
        int(shard): token for shard, token in status["shard_tokens"].items()
    }


def _trainable_tokens(client: TestClient) -> dict[int, str]:
    status = client.get("/status").json()
    return {
        view["shard_id"]: view["token"]
        for view in status["shards"]
        if view["trainable"]
    }


def _report(
    client: TestClient,
    step: int,
    card: int,
    shard: int,
    gradient: list[float],
    count: int = 10,
) -> dict:
    token = _tokens(client)[shard]
    return {
        "step": step,
        "card_id": card,
        "shard_id": shard,
        "sample_count": count,
        "gradient": gradient,
        "token": token,
    }


def _overflow(
    client: TestClient, step: int, card: int, shard: int
) -> dict:
    return {
        "step": step,
        "card_id": card,
        "shard_id": shard,
        "overflow": True,
        "token": _tokens(client)[shard],
    }


# --------------------------------------------------------------- config tests
def test_freezing_disabled_by_default(legacy_client: TestClient) -> None:
    status = legacy_client.get("/status").json()
    assert status["freezing_enabled"] is False
    assert status["frozen_shards"] == []
    assert status["trainable_shards"] == [0, 1]
    # Original token-less payload still accepted.
    resp = legacy_client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "accepted"


def test_freeze_endpoint_rejected_when_disabled(legacy_client: TestClient) -> None:
    resp = legacy_client.post(
        "/freeze", json={"step": 0, "frozen_shards": [0]}
    )
    assert resp.status_code == 409
    assert resp.json()["error"] == "freezing_disabled"


# ------------------------------------------------------------- token gating
def test_gradient_requires_valid_token(client: TestClient) -> None:
    missing = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
        },
    )
    assert missing.status_code == 422
    assert missing.json()["error"] == "missing_token"

    wrong = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": "deadbeefdeadbeef",
        },
    )
    assert wrong.status_code == 409
    assert wrong.json()["error"] == "invalid_token"

    # A token issued for one shard is not valid for another.
    cross = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 1,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": _tokens(client)[0],
        },
    )
    assert cross.status_code == 409
    assert cross.json()["error"] == "invalid_token"

    ok = client.post("/submit", json=_report(client, 0, 0, 0, [1.0, 1.0]))
    assert ok.status_code == 200
    assert ok.json()["status"] == "accepted"


def test_overflow_requires_valid_token(client: TestClient) -> None:
    missing = client.post(
        "/submit",
        json={"step": 0, "card_id": 0, "shard_id": 0, "overflow": True},
    )
    assert missing.status_code == 422
    assert missing.json()["error"] == "missing_token"

    wrong = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "overflow": True,
            "token": "nope",
        },
    )
    assert wrong.status_code == 409
    assert wrong.json()["error"] == "invalid_token"

    good = client.post("/submit", json=_overflow(client, 0, 0, 0))
    assert good.json()["status"] == "skipped"


def test_status_exposes_trainable_shards_and_tokens(client: TestClient) -> None:
    status = client.get("/status").json()
    assert status["freezing_enabled"] is True
    assert status["frozen_shards"] == []
    assert status["trainable_shards"] == [0, 1]
    assert set(status["shard_tokens"]) == {"0", "1"}
    reports = {r["shard_id"]: r["token"] for r in status["reports"]}
    assert reports == {0: status["shard_tokens"]["0"], 1: status["shard_tokens"]["1"]}
    for view in status["shards"]:
        assert view["trainable"] is True
        assert view["frozen"] is False
        assert view["token"] == status["shard_tokens"][str(view["shard_id"])]


def test_initial_frozen_shards(frozen_client: TestClient) -> None:
    status = frozen_client.get("/status").json()
    assert status["frozen_shards"] == [1]
    assert status["trainable_shards"] == [0]
    assert status["expected_shards"] == 3  # 3 cards x 1 trainable shard
    assert list(status["shard_tokens"]) == ["0"]
    detail = {v["shard_id"]: v for v in status["shards"]}
    assert detail[1]["frozen"] is True
    assert detail[1]["token"] is None
    assert detail[0]["trainable"] is True


# ------------------------------------------------------- freezing mid-step
def test_freeze_drops_buffered_gradients(client: TestClient) -> None:
    # Two cards already reported shard 0; one card also reported shard 1.
    for card in (0, 1):
        client.post("/submit", json=_report(client, 0, card, 0, [1.0, 1.0]))
    client.post("/submit", json=_report(client, 0, 2, 1, [2.0, 2.0]))
    assert client.get("/status").json()["received_shards"] == 3

    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "applied"
    assert body["published"] is False
    assert body["frozen_shards"] == [1]
    assert body["trainable_shards"] == [0]
    # Shard 1's buffered gradient is gone; shard 0's two reports survive.
    assert body["received_shards"] == 2

    # Frozen shard rejects both gradient and overflow reports.
    for payload in (
        {
            "step": 0,
            "card_id": 2,
            "shard_id": 1,
            "sample_count": 10,
            "gradient": [2.0, 2.0],
            "token": client.get("/status").json()["shard_tokens"].get("1", "x"),
        },
        {
            "step": 0,
            "card_id": 2,
            "shard_id": 1,
            "overflow": True,
            "token": client.get("/status").json()["shard_tokens"].get("1", "x"),
        },
    ):
        rejected = client.post("/submit", json=payload)
        assert rejected.status_code == 409
        assert rejected.json()["error"] == "frozen_shard"


def test_never_frozen_shard_keeps_buffer_and_token(client: TestClient) -> None:
    old_token = _tokens(client)[0]
    client.post("/submit", json=_report(client, 0, 0, 0, [1.0, 1.0]))
    client.post("/submit", json=_report(client, 0, 1, 0, [1.0, 1.0]))

    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    body = resp.json()
    # Shard 0 was always trainable: its two reports and token are untouched.
    assert body["received_shards"] == 2
    assert body["shard_tokens"]["0"] == old_token
    # The remaining trainable shard still accepts the old token.
    ok = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 2,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": old_token,
        },
    )
    assert ok.json()["status"] == "updated"


def test_freeze_publishes_when_remaining_shards_complete(
    client: TestClient,
) -> None:
    # Every card reports shard 0; shard 1 has no reports yet.
    for card in range(3):
        client.post("/submit", json=_report(client, 0, card, 0, [1.0, 1.0]))
    assert client.get("/status").json()["received_shards"] == 3

    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    body = resp.json()
    assert body["published"] is True
    assert body["status"] == "updated"
    # Freezing the missing shard completed the step: one SGD over shard 0 only.
    assert body["step"] == 1
    assert body["weights_version"] == 1
    assert body["last_result"]["step"] == 0

    weights = np.array(client.get("/weights").json()["weights"])
    # Shard 0 (indices 0,1) updated by lr * 1.0; shard 1 (2,3) unchanged.
    np.testing.assert_allclose(weights, [0.9, 1.9, 3.0, 4.0])


def test_frozen_weight_slice_stays_unchanged(frozen_client: TestClient) -> None:
    # Only shard 0 is trainable (shard 1 frozen at startup).
    for card, grad in enumerate([1.0, 2.0, 3.0]):
        count = (card + 1) * 10
        frozen_client.post(
            "/submit",
            json=_report(frozen_client, 0, card, 0, [grad, grad], count=count),
        )
    weights_obj = frozen_client.get("/weights").json()
    assert weights_obj["weights_version"] == 1
    # Weighted mean gradient = (1*10 + 2*20 + 3*30) / 60 = 14/6.
    expected = np.array([1.0, 2.0, 3.0, 4.0])
    expected[:2] -= 0.1 * (14.0 / 6.0)
    np.testing.assert_allclose(np.array(weights_obj["weights"]), expected)

    status = frozen_client.get("/status").json()
    assert status["last_result"]["total_samples"] == 60
    assert status["last_result"]["new_version"] == 1


# ------------------------------------------------------- modification guards
def test_freeze_step_mismatch_keeps_progress(client: TestClient) -> None:
    client.post("/submit", json=_report(client, 0, 0, 0, [1.0, 1.0]))
    before = client.get("/status").json()

    older = client.post("/freeze", json={"step": 5, "frozen_shards": [1]})
    assert older.status_code == 409
    assert older.json()["error"] == "step_mismatch"

    after = client.get("/status").json()
    assert after["current_step"] == before["current_step"]
    assert after["frozen_shards"] == before["frozen_shards"]
    assert after["received_shards"] == before["received_shards"]
    assert after["shard_tokens"] == before["shard_tokens"]


def test_freeze_every_shard_rejected(client: TestClient) -> None:
    client.post("/submit", json=_report(client, 0, 0, 0, [1.0, 1.0]))
    before = client.get("/status").json()

    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [0, 1]})
    assert resp.status_code == 409
    assert resp.json()["error"] == "all_shards_frozen"

    after = client.get("/status").json()
    assert after["frozen_shards"] == before["frozen_shards"]
    assert after["received_shards"] == before["received_shards"]


def test_freeze_invalid_shard_id(client: TestClient) -> None:
    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [7]})
    assert resp.status_code == 422
    assert resp.json()["error"] == "bad_shard_id"


def test_frozen_list_persists_across_steps(frozen_client: TestClient) -> None:
    for card in range(3):
        frozen_client.post(
            "/submit", json=_report(frozen_client, 0, card, 0, [1.0, 1.0])
        )
    status = frozen_client.get("/status").json()
    assert status["current_step"] == 1
    assert status["frozen_shards"] == [1]
    assert status["trainable_shards"] == [0]

    # Frozen shard is still rejected on the next step; fetch its token from
    # the shard view since it is not part of the trainable token map.
    frozen_token = next(
        view["token"]
        for view in frozen_client.get("/status").json()["shards"]
        if view["shard_id"] == 1
    )
    assert frozen_token is None
    rejected = frozen_client.post(
        "/submit",
        json={
            "step": 1,
            "card_id": 0,
            "shard_id": 1,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": "whatever",
        },
    )
    assert rejected.status_code == 409
    assert rejected.json()["error"] == "frozen_shard"


# --------------------------------------------------------- unfreeze / rotate
def test_unfreeze_requires_new_token_and_clean_buffer(
    frozen_client: TestClient,
) -> None:
    for card in range(3):
        frozen_client.post(
            "/submit", json=_report(frozen_client, 0, card, 0, [1.0, 1.0])
        )
    # Step 0 finished; s hard 1 was frozen the whole time.
    assert frozen_client.get("/status").json()["current_step"] == 1

    # Unfreeze shard 1 alongside keeping shard 0 trainable.
    resp = frozen_client.post(
        "/freeze", json={"step": 1, "frozen_shards": []}
    )
    body = resp.json()
    assert body["frozen_shards"] == []
    assert body["trainable_shards"] == [0, 1]
    new_token = body["shard_tokens"]["1"]
    assert new_token

    # Shard 1 has no buffered gradient: start from zero on this step.
    assert body["received_shards"] == 0

    wrong = frozen_client.post(
        "/submit",
        json={
            "step": 1,
            "card_id": 0,
            "shard_id": 1,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": "stale-token",
        },
    )
    assert wrong.status_code == 409
    assert wrong.json()["error"] == "invalid_token"

    ok = frozen_client.post(
        "/submit",
        json={
            "step": 1,
            "card_id": 0,
            "shard_id": 1,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "token": new_token,
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "accepted"


def test_unfreeze_then_refreeze_rotates_again(frozen_client: TestClient) -> None:
    first = frozen_client.get("/status").json()["shard_tokens"]["0"]
    frozen_client.post("/freeze", json={"step": 0, "frozen_shards": []})
    second = frozen_client.get("/status").json()["shard_tokens"]["1"]
    frozen_client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    frozen_client.post("/freeze", json={"step": 0, "frozen_shards": []})
    third = frozen_client.get("/status").json()["shard_tokens"]["1"]
    assert second != third
    # Shard 0 was never frozen: token stable throughout.
    assert frozen_client.get("/status").json()["shard_tokens"]["0"] == first


# ------------------------------------------------------------ overflow path
def test_valid_overflow_skips_step_and_keeps_frozen_list(
    client: TestClient,
) -> None:
    client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    token_before = _tokens(client)[0]
    client.post("/submit", json=_report(client, 0, 0, 0, [1.0, 1.0]))

    resp = client.post("/submit", json=_overflow(client, 0, 1, 0))
    body = resp.json()
    assert body["status"] == "skipped"
    assert body["weights_version"] == 0
    assert client.get("/weights").json()["weights"] == [1.0, 2.0, 3.0, 4.0]

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0
    assert status["frozen_shards"] == [1]
    # Trainable token is unchanged by the skip.
    assert status["shard_tokens"]["0"] == token_before


# --------------------------------------------- full step with all shards (off)
def test_all_trainable_step_with_tokens(client: TestClient) -> None:
    gradients = {
        0: [1.0, 1.0, 1.0, 1.0],
        1: [2.0, 2.0, 2.0, 2.0],
        2: [3.0, 3.0, 3.0, 3.0],
    }
    counts = {0: 10, 1: 20, 2: 30}
    last = None
    for card in range(3):
        for shard in range(2):
            start = shard * 2
            last = client.post(
                "/submit",
                json=_report(
                    client,
                    0,
                    card,
                    shard,
                    gradients[card][start : start + 2],
                    counts[card],
                ),
            ).json()
    assert last["status"] == "updated"
    assert last["weights_version"] == 1
    expected = np.array([1.0, 2.0, 3.0, 4.0]) - 0.1 * (14.0 / 6.0)
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, expected)


def test_freeze_alias_endpoint(client: TestClient) -> None:
    resp = client.post(
        "/shards/freeze", json={"step": 0, "shards": [1]}
    )
    assert resp.status_code == 200
    assert resp.json()["frozen_shards"] == [1]


def test_freeze_with_all_trainable_reports_already_present(
    client: TestClient,
) -> None:
    # Both shards fully reported; if no freeze happened the last submit would
    # already have published. Freeze shard 1 now: it is a no-op for progress,
    # the shard-1 gradients are dropped and the step must NOT be re-published.
    for card in range(3):
        for shard in range(2):
            client.post("/submit", json=_report(client, 0, card, shard, [1.0, 1.0]))
    assert client.get("/status").json()["current_step"] == 1

    resp = client.post("/freeze", json={"step": 1, "frozen_shards": [1]})
    body = resp.json()
    assert body["status"] == "applied"
    assert body["published"] is False
    assert body["weights_version"] == 1


def test_freeze_step_mismatch_after_publish_is_rejected(client: TestClient) -> None:
    for card in range(3):
        for shard in range(2):
            client.post("/submit", json=_report(client, 0, card, shard, [1.0, 1.0]))
    # Step 0 is finished; a freeze request still carrying step 0 is rejected.
    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    assert resp.status_code == 409
    assert resp.json()["error"] == "step_mismatch"
    status = client.get("/status").json()
    assert status["frozen_shards"] == []
    assert status["current_step"] == 1


def test_freeze_inside_active_step_publishes_only_remaining(client: TestClient) -> None:
    # Cards report shard 0 fully and shard 1 partially; freezing shard 1 must
    # publish because the remaining trainable shard is complete.
    for card in range(3):
        client.post("/submit", json=_report(client, 0, card, 0, [2.0, 2.0], count=5))
    client.post("/submit", json=_report(client, 0, 0, 1, [9.0, 9.0]))

    resp = client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    body = resp.json()
    assert body["published"] is True
    assert body["weights_version"] == 1
    weights = np.array(client.get("/weights").json()["weights"])
    # Only shard 0 trained: w0,w1 -= 0.1*2.0; shard 1 untouched.
    np.testing.assert_allclose(weights, [0.8, 1.8, 3.0, 4.0])


def test_concurrent_freeze_and_submits(client: TestClient) -> None:
    from concurrent.futures import ThreadPoolExecutor

    # Queue a full trainable set first (all shards for every card).
    for card in range(3):
        for shard in range(2):
            client.post("/submit", json=_report(client, 0, card, shard, [1.0, 1.0]))
    # That already finished step 0; use the fresh step 1 with partial reports.
    tokens = _tokens(client)

    def post(card: int, shard: int):
        return client.post(
            "/submit",
            json={
                "step": 1,
                "card_id": card,
                "shard_id": shard,
                "sample_count": 10,
                "gradient": [1.0, 1.0],
                "token": tokens[shard],
            },
        )

    jobs = [(card, shard) for card in range(3) for shard in range(2)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        responses = list(pool.map(lambda args: post(*args), jobs))

    status = client.get("/status").json()
    assert status["current_step"] == 2
    # Freeze on the new step must name step 2.
    freeze = client.post("/freeze", json={"step": 2, "frozen_shards": [1]})
    assert freeze.status_code == 200
    assert freeze.json()["frozen_shards"] == [1]
    assert len([r for r in responses if r.status_code == 200]) == len(jobs)


def test_token_accepted_from_header_and_aliases(client: TestClient) -> None:
    token = _tokens(client)[0]

    by_header = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
        },
        headers={"X-Report-Token": token},
    )
    assert by_header.json()["status"] == "accepted"

    by_alias = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 1,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "marker": token,
        },
    )
    assert by_alias.json()["status"] == "accepted"

    by_number = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 2,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "report_token": 12345,
        },
    )
    assert by_number.status_code == 409
    assert by_number.json()["error"] == "invalid_token"


def test_freeze_request_accepts_aliases(client: TestClient) -> None:
    resp = client.post("/freeze", json={"step": 0, "shard_ids": [1]})
    assert resp.status_code == 200
    assert resp.json()["frozen_shards"] == [1]

    resp = client.post("/freeze", json={"step": 0, "frozen": []})
    assert resp.status_code == 200
    assert resp.json()["frozen_shards"] == []


def test_frozen_shard_overflow_rejected_without_publishing(
    client: TestClient,
) -> None:
    client.post("/freeze", json={"step": 0, "frozen_shards": [1]})
    # A full set of trainable reports is buffered, but not yet published.
    for card in range(3):
        client.post("/submit", json=_report(client, 0, card, 0, [1.0, 1.0]))
    assert client.get("/status").json()["current_step"] == 1

    # Step 1: buffer one report then try to overflow on the frozen shard.
    client.post("/submit", json=_report(client, 1, 0, 0, [1.0, 1.0]))
    baseline = client.get("/status").json()
    resp = client.post(
        "/submit",
        json={
            "step": 1,
            "card_id": 1,
            "shard_id": 1,
            "overflow": True,
            "token": baseline["shard_tokens"]["0"],
        },
    )
    assert resp.status_code == 409
    assert resp.json()["error"] == "frozen_shard"
    after = client.get("/status").json()
    assert after["current_step"] == 1
    assert after["received_shards"] == 1
