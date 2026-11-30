"""Example training-side client for the aggregation API.

Simulates ``num_cards`` workers that push shard gradients for a few steps,
including one mixed-precision overflow and one owner-driven shard freeze.
The server itself is single-task; this script only demonstrates the calling
protocol.

Usage:
    python examples/training_client.py [base_url]
"""

from __future__ import annotations

import sys

import numpy as np
import requests


def _status(base_url: str) -> dict:
    return requests.get(f"{base_url}/status", timeout=10).json()


def _tokens(status: dict) -> dict[int, str | None]:
    """Map every shard id to its report token (None when frozen)."""
    return {
        view["shard_id"]: view["token"] for view in status.get("shards", [])
    }


def main(base_url: str = "http://localhost:8000") -> None:
    status = _status(base_url)
    num_cards = status["num_cards"]
    num_shards = status["num_shards"]
    freezing = status.get("freezing_enabled", False)
    shard_size = (
        len(requests.get(f"{base_url}/weights", timeout=10).json()["weights"])
        // num_shards
    )
    print(
        f"task: {num_cards} cards x {num_shards} shards "
        f"(shard_size={shard_size}), current step {status['current_step']}, "
        f"freezing {'enabled' if freezing else 'disabled'}"
    )

    rng = np.random.default_rng(42)
    first_step = status["current_step"]

    for step in range(first_step, first_step + 3):
        # Card 1 overflows on the second simulated step.
        if step == first_step + 1:
            tokens = _tokens(_status(base_url))
            shard_id = next(
                (s for s, token in tokens.items() if token is not None), 0
            )
            resp = requests.post(
                f"{base_url}/submit",
                json={
                    "step": step,
                    "card_id": 1,
                    "shard_id": shard_id,
                    "overflow": True,
                    "token": tokens[shard_id],
                },
                timeout=10,
            )
            resp.raise_for_status()
            print(f"step {step}: card 1 overflow -> {resp.json()['status']}")
            continue

        # Owner freezes the last shard for one of the steps (layered tuning).
        if freezing and step == first_step + 2:
            frozen = [
                s for s in range(num_shards) if s != 0
            ][:1]
            # The current trainable set is replaced; every other shard trains.
            resp = requests.post(
                f"{base_url}/freeze",
                json={"step": step, "frozen_shards": frozen},
                timeout=10,
            )
            resp.raise_for_status()
            print(f"step {step}: freeze {frozen} -> {resp.json()['status']}")

        # Always re-read /status: tokens may have rotated for any shard that
        # changed between frozen and trainable.
        status = _status(base_url)
        tokens = _tokens(status)
        order = [
            (card, shard)
            for shard in status["trainable_shards"]
            for card in range(num_cards)
        ]
        rng.shuffle(order)
        for card, shard in order:
            payload = {
                "step": step,
                "card_id": card,
                "shard_id": shard,
                "sample_count": int(rng.integers(32, 256)),
                "gradient": rng.normal(size=shard_size).tolist(),
                "token": tokens[shard],
            }
            resp = requests.post(f"{base_url}/submit", json=payload, timeout=10)
            resp.raise_for_status()
            body = resp.json()
            if body["status"] in ("updated", "skipped"):
                print(f"step {step}: {body['status']} -> next step {body['step']}")
                break

    final = _status(base_url)
    weights = requests.get(f"{base_url}/weights", timeout=10).json()
    print("final status:", final)
    print("frozen shards:", final["frozen_shards"])
    print("published weights version:", weights["weights_version"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
