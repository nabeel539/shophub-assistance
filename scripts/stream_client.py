"""Minimal SSE streaming demonstration client for ShopHub Chat API (R6)."""

from __future__ import annotations

import argparse
import json
import sys

import httpx


def stream_chat(base_url: str, token: str, message: str, thread_id: str | None = None) -> None:
    payload: dict[str, str] = {"message": message}
    if thread_id:
        payload["thread_id"] = thread_id

    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=30.0) as client:
        with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/stream", json=payload, headers=headers
        ) as resp:
            if resp.status_code != 200:
                print(f"HTTP {resp.status_code}: {resp.read().decode()}", file=sys.stderr)
                raise SystemExit(1)

            event_name = "message"
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    raw_data = line[len("data:") :].strip()
                    data = json.loads(raw_data)
                    print(f"[{event_name}] {json.dumps(data)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopHub SSE Chat Stream Demo")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Orchestrator base URL")
    parser.add_argument("--token", default="mock-token-merchant-a", help="Bearer token")
    parser.add_argument(
        "--message",
        default="Which paid orders have not shipped in 3 days?",
        help="User prompt",
    )
    parser.add_argument("--thread-id", default=None, help="Optional thread ID to continue")
    args = parser.parse_args()
    stream_chat(args.url, args.token, args.message, args.thread_id)


if __name__ == "__main__":
    main()
