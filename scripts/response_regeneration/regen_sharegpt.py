#!/usr/bin/env python3
"""Regenerate ShareGPT assistant turns against a running vLLM chat endpoint.

Walks each conversation in order and uses the newly generated assistant text as
history for later turns, so the written conversation is coherent. Resume skips
ids already present in the output JSONL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any

import aiohttp
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate ShareGPT gpt turns via vLLM chat completions."
    )
    parser.add_argument("--input", required=True, help="Source ShareGPT JSONL")
    parser.add_argument("--output", required=True, help="Destination ShareGPT JSONL")
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8010/v1/chat/completions",
        help="vLLM chat completions URL",
    )
    parser.add_argument("--model", default=None, help="Model name; auto-detect if omitted")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--sampling-params",
        default='{"temperature": 0, "top_p": 1.0, "top_k": -1, "chat_template_kwargs": {"enable_thinking": false}}',
        help="JSON object merged into each chat-completion request",
    )
    args = parser.parse_args()
    try:
        args.sampling_params = json.loads(args.sampling_params)
    except json.JSONDecodeError as exc:
        parser.error(f"--sampling-params is not valid JSON: {exc}")
    if not isinstance(args.sampling_params, dict):
        parser.error("--sampling-params must be a JSON object")
    return args


def load_seen(path: str) -> set[str]:
    seen: set[str] = set()
    if not os.path.isfile(path):
        return seen
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = row.get("id")
            if key not in (None, ""):
                seen.add(str(key))
    return seen


def turn_role(turn: dict[str, Any]) -> str | None:
    role = turn.get("from") or turn.get("role")
    if role in ("human", "user"):
        return "user"
    if role in ("gpt", "assistant"):
        return "assistant"
    if role in ("system", "tool"):
        return role
    return None


def turn_content(turn: dict[str, Any]) -> str:
    content = turn.get("value")
    if content is None:
        content = turn.get("content")
    return "" if content is None else str(content)


async def detect_model(endpoint: str) -> str:
    models_url = endpoint.replace("/v1/chat/completions", "/v1/models")
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(models_url) as response:
            response.raise_for_status()
            data = await response.json()
    models = data.get("data") or []
    if not models:
        raise ValueError(f"no models listed at {models_url}")
    return models[0]["id"]


async def post_chat(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict[str, Any],
    *,
    max_retries: int = 6,
) -> dict[str, Any]:
    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            async with session.post(endpoint, json=payload) as response:
                body = await response.text()
                if response.status in {408, 409, 425, 429} or response.status >= 500:
                    raise RuntimeError(f"HTTP {response.status}: {body[:500]}")
                if not response.ok:
                    raise ValueError(f"HTTP {response.status}: {body[:500]}")
                return json.loads(body)
        except (TimeoutError, aiohttp.ClientError, RuntimeError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(f"chat request failed after retries: {last_error}")


def assistant_text(data: dict[str, Any]) -> str:
    message = data["choices"][0]["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if reasoning and content:
        return f"<think>\n{reasoning}\n</think>\n\n{content}"
    return content


async def regenerate_row(
    session: aiohttp.ClientSession,
    row: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    max_tokens: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    new_conversations: list[dict[str, str]] = []
    for turn in row.get("conversations") or []:
        role = turn_role(turn)
        content = turn_content(turn)
        if role is None:
            continue
        if role != "assistant":
            history.append({"role": role, "content": content})
            new_conversations.append(
                {"from": "human" if role == "user" else role, "value": content}
            )
            continue
        remaining = max_tokens
        data = None
        last_error: Exception | None = None
        while remaining >= 16:
            payload = {
                **sampling_params,
                "model": model,
                "messages": history,
                "max_tokens": remaining,
            }
            try:
                data = await post_chat(session, endpoint, payload)
                break
            except ValueError as exc:
                last_error = exc
                msg = str(exc)
                if "maximum context length" not in msg.lower():
                    raise
                remaining = remaining // 2
        if data is None:
            raise last_error or ValueError("chat request failed")
        text = assistant_text(data).strip()
        if not text:
            raise ValueError("empty assistant generation")
        history.append({"role": "assistant", "content": text})
        new_conversations.append({"from": "gpt", "value": text})
    if not any(item["from"] == "gpt" for item in new_conversations):
        raise ValueError("conversation has no regenerated gpt turn")
    out = dict(row)
    out["conversations"] = new_conversations
    out["regeneration"] = {
        "temperature": sampling_params.get("temperature"),
        "sampling_params": sampling_params,
        "endpoint": endpoint,
        "model": model,
    }
    return out


async def worker(
    session: aiohttp.ClientSession,
    queue: asyncio.Queue,
    args: argparse.Namespace,
    out_fh,
    err_fh,
    stats: dict[str, Any],
    progress: tqdm,
) -> None:
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        try:
            regenerated = await regenerate_row(
                session,
                item,
                endpoint=args.endpoint,
                model=args.model,
                max_tokens=args.max_tokens,
                sampling_params=args.sampling_params,
            )
            out_fh.write(json.dumps(regenerated, ensure_ascii=False) + "\n")
            out_fh.flush()
            stats["ok"] += 1
        except Exception as exc:  # noqa: BLE001
            err_fh.write(
                json.dumps(
                    {"id": item.get("id"), "error": repr(exc)},
                    ensure_ascii=False,
                )
                + "\n"
            )
            err_fh.flush()
            stats["errors"] += 1
        finally:
            elapsed = time.perf_counter() - stats["start"]
            progress.set_postfix(
                {
                    "ok": stats["ok"],
                    "err": stats["errors"],
                    "rps": f"{(stats['ok'] + stats['errors']) / elapsed:.2f}"
                    if elapsed > 0
                    else "0",
                },
                refresh=False,
            )
            progress.update(1)
            queue.task_done()


async def main() -> None:
    args = parse_args()
    if args.model is None:
        args.model = await detect_model(args.endpoint)
    print(f"endpoint: {args.endpoint}")
    print(f"model: {args.model}")
    print(f"sampling: {args.sampling_params}")
    print(f"input: {args.input}")
    print(f"output: {args.output}")

    seen = load_seen(args.output) if args.resume else set()
    if seen:
        print(f"resume: skipping {len(seen)} completed ids")

    rows: list[dict[str, Any]] = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row.get("id", ""))
            if args.resume and row_id in seen:
                continue
            rows.append(row)
            if args.limit is not None and len(rows) >= args.limit:
                break
    print(f"to generate: {len(rows)}")
    if not rows:
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    error_path = os.path.splitext(args.output)[0] + ".errors.jsonl"
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=90, sock_read=None)
    connector = aiohttp.TCPConnector(limit=None, force_close=False)
    stats = {"ok": 0, "errors": 0, "start": time.perf_counter()}
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        with (
            open(args.output, "a", encoding="utf-8") as out_fh,
            open(error_path, "a", encoding="utf-8") as err_fh,
            tqdm(total=len(rows), desc="Regenerating", unit="conv", dynamic_ncols=True) as progress,
        ):
            queue: asyncio.Queue = asyncio.Queue(maxsize=args.concurrency * 2)
            workers = [
                asyncio.create_task(
                    worker(session, queue, args, out_fh, err_fh, stats, progress)
                )
                for _ in range(args.concurrency)
            ]
            for row in rows:
                await queue.put(row)
            for _ in workers:
                await queue.put(None)
            await asyncio.gather(*workers)

    elapsed = time.perf_counter() - stats["start"]
    print(
        f"done in {elapsed:.1f}s: ok={stats['ok']} errors={stats['errors']} "
        f"errors_file={error_path}"
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
