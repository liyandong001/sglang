#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用法:
    python3 check-fail-fast-sse.py <payload.json> [-n 50] [-v]

用途:
    修复 DeepSeek V4 malformed DSML tool call 后，用这个脚本确认异常不再
    静默变成 finish_reason=stop。

判定:
    - with_tool_call:
        SSE 正常出现 tool_calls / function_call。
    - tool_call_parse_error_502:
        出现 OpenAI 风格 error，code=502/type=BadGatewayError，且 message
        包含 tool call 解析失败语义。这是修复后的预期异常形态，上游可以重试。
    - silent_missing_tool_call:
        没有 tool_calls，也没有 fail-fast error，通常就是旧问题。

退出码:
    0: 没有 silent_missing_tool_call，也没有其他请求异常。
    3: 仍出现 silent_missing_tool_call。
    4: 出现其他 HTTP / SSE / 请求异常。

环境变量（可覆盖默认值）:
    OPENAPI_URL    默认 http://11.152.14.220:81/openapi/chat/completions
    OPENAPI_TOKEN  默认 xxxxx
    OPENAPI_WSID   默认 10656
"""

import argparse
import copy
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

DEFAULT_URL = os.environ.get(
    "OPENAPI_URL", "http://11.152.14.220:81/openapi/chat/completions"
)
DEFAULT_TOKEN = os.environ.get("OPENAPI_TOKEN", "xxxx")
DEFAULT_WSID = os.environ.get("OPENAPI_WSID", "10656")
REQUEST_TIMEOUT_SECONDS = 600

FAIL_FAST_KEYWORDS = (
    "tool call",
    "tool_call",
    "Malformed deepseek",
    "Failed to parse tool call",
)


@dataclass
class RunResult:
    query_id: str
    kind: str
    has_tool_call: bool = False
    finish_reason: Any = None
    first_tool_call_chunk: int = -1
    chunk_count: int = 0
    answer_chars: int = 0
    reasoning_chars: int = 0
    response_id: str | None = None
    http_status: int | None = None
    error_type: str | None = None
    error_code: Any = None
    error_message: str | None = None
    elapsed: float = 0.0
    dump_path: str | None = None
    raw_lines: list[str] = field(default_factory=list)

def _extract_error(obj: Any) -> dict | None:
    if not isinstance(obj, dict):
        return None
    err = obj.get("error")
    if isinstance(err, dict):
        return err
    if "message" in obj and ("code" in obj or "type" in obj):
        return obj
    return None


def _is_fail_fast_tool_call_error(err: dict | None) -> bool:
    if not err:
        return False
    code = err.get("code")
    err_type = err.get("type")
    message = str(err.get("message") or "")
    message_lower = message.lower()
    code_is_502 = code == 502 or str(code) == "502"
    type_matches = err_type == "BadGatewayError"
    message_matches = any(
        keyword.lower() in message_lower for keyword in FAIL_FAST_KEYWORDS
    )
    return code_is_502 and type_matches and message_matches


def _dump_sse(dump_dir: str, result: RunResult, meta: dict[str, Any]) -> str:
    os.makedirs(dump_dir, exist_ok=True)
    path = os.path.join(dump_dir, f"{result.query_id}.{result.kind}.sse")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# query_id={result.query_id}\n")
        for k, v in meta.items():
            f.write(f"# {k}={v}\n")
        f.write("# ---- raw sse/http body below ----\n")
        for line in result.raw_lines:
            f.write(line)
            f.write("\n")
    result.dump_path = path
    return path


def _classify_missing_or_error(result: RunResult) -> str:
    err = {
        "message": result.error_message,
        "type": result.error_type,
        "code": result.error_code,
    }
    if _is_fail_fast_tool_call_error(err):
        return "tool_call_parse_error_502"

    if result.error_message or (
        result.http_status is not None and result.http_status != 200
    ):
        return "other_error"

    if result.has_tool_call:
        return "with_tool_call"

    return "silent_missing_tool_call"


def _consume_sse_response(response, result: RunResult, verbose: bool) -> None:
    for raw in response.iter_lines(decode_unicode=True):
        if raw is None:
            continue

        result.raw_lines.append(raw)
        if raw == "" or not raw.startswith("data:"):
            continue

        data = raw[len("data:") :].strip()
        if data == "[DONE]":
            break

        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            if verbose:
                print(f"[WARN] non-json sse data: {data[:300]}", file=sys.stderr)
            continue

        err = _extract_error(chunk)
        if err:
            result.error_message = str(err.get("message") or "")
            result.error_type = err.get("type")
            result.error_code = err.get("code")
            continue

        result.chunk_count += 1
        if isinstance(chunk, dict) and chunk.get("id"):
            result.response_id = chunk.get("id")

        choices = chunk.get("choices") or []
        if not choices:
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}
        if delta.get("tool_calls") or delta.get("function_call"):
            if not result.has_tool_call:
                result.first_tool_call_chunk = result.chunk_count
            result.has_tool_call = True

        if isinstance(delta.get("content"), str):
            result.answer_chars += len(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            result.reasoning_chars += len(delta["reasoning_content"])

        finish_reason = choice.get("finish_reason")
        if finish_reason:
            result.finish_reason = finish_reason

        if verbose:
            print(
                f"  chunk#{result.chunk_count} delta_keys={list(delta.keys())} "
                f"finish={finish_reason}",
                file=sys.stderr,
            )


def run_once(
    base_payload: dict,
    url: str,
    token: str,
    wsid: str,
    idx: int,
    total: int,
    dump_dir: str,
    verbose: bool,
) -> RunResult:
    payload = copy.deepcopy(base_payload)
    query_id = uuid.uuid4().hex
    payload["query_id"] = query_id
    payload["rid"] = query_id
    payload["stream"] = True

    result = RunResult(query_id=query_id, kind="unknown")
    t0 = time.time()

    import requests

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Wsid": str(wsid),
        "Accept": "text/event-stream",
    }

    try:
        with requests.post(
            url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            result.http_status = response.status_code

            if response.status_code != 200:
                body = response.text[:10000]
                result.raw_lines.append(body)
                try:
                    body_obj = json.loads(body)
                except json.JSONDecodeError:
                    body_obj = None
                err = _extract_error(body_obj)
                if err:
                    result.error_message = str(err.get("message") or "")
                    result.error_type = err.get("type")
                    result.error_code = err.get("code")
                else:
                    result.error_message = body[:1000]
            else:
                _consume_sse_response(response, result, verbose)
    except Exception as e:
        result.error_message = repr(e)
        result.error_type = "client_exception"
        result.error_code = None

    result.elapsed = time.time() - t0
    result.kind = _classify_missing_or_error(result)

    if result.kind in ("tool_call_parse_error_502", "silent_missing_tool_call"):
        path = _dump_sse(
            dump_dir,
            result,
            {
                "iter": f"{idx}/{total}",
                "kind": result.kind,
                "http_status": result.http_status,
                "response_id": result.response_id,
                "finish_reason": result.finish_reason,
                "chunks": result.chunk_count,
                "reasoning_chars": result.reasoning_chars,
                "answer_chars": result.answer_chars,
                "error_type": result.error_type,
                "error_code": result.error_code,
                "error_message": result.error_message,
                "elapsed": f"{result.elapsed:.2f}s",
            },
        )
        print(
            f"[DUMP] iter={idx}/{total} query_id={query_id} "
            f"kind={result.kind} -> {path}",
            file=sys.stderr,
        )
        print(query_id)
        sys.stdout.flush()

    return result


def print_stat(idx: int, total: int, result: RunResult) -> None:
    print(
        f"[STAT] iter={idx}/{total} query_id={result.query_id} "
        f"kind={result.kind} http={result.http_status} chunks={result.chunk_count} "
        f"finish_reason={result.finish_reason} has_tool_call={result.has_tool_call} "
        f"first_tc_chunk={result.first_tool_call_chunk} "
        f"error_type={result.error_type} error_code={result.error_code} "
        f"elapsed={result.elapsed:.2f}s",
        file=sys.stderr,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Call ChatCompletions SSE repeatedly and verify malformed DeepSeek V4 "
            "tool calls fail fast instead of silently finishing with stop."
        )
    )
    parser.add_argument("file", help="payload json file")
    parser.add_argument("-n", "--repeat", type=int, default=1)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--token", default=DEFAULT_TOKEN)
    parser.add_argument("--wsid", default=DEFAULT_WSID)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument(
        "--dump-dir",
        default="./sse_dumps",
        help="directory to dump raw SSE files for tool_call_parse_error_502 "
        "and silent_missing_tool_call",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.repeat < 1:
        print("[ERROR] --repeat must be >= 1", file=sys.stderr)
        return 2

    try:
        with open(args.file, "r", encoding="utf-8") as f:
            base_payload = json.load(f)
    except Exception as e:
        print(f"[ERROR] load {args.file}: {e}", file=sys.stderr)
        return 1

    print(
        f"[INFO] payload={args.file} repeat={args.repeat} url={args.url} "
        f"dump_dir={args.dump_dir}",
        file=sys.stderr,
    )

    counts = {
        "with_tool_call": 0,
        "tool_call_parse_error_502": 0,
        "silent_missing_tool_call": 0,
        "other_error": 0,
    }
    dumped_query_ids: list[str] = []

    for idx in range(1, args.repeat + 1):
        result = run_once(
            base_payload=base_payload,
            url=args.url,
            token=args.token,
            wsid=args.wsid,
            idx=idx,
            total=args.repeat,
            dump_dir=args.dump_dir,
            verbose=args.verbose,
        )
        counts[result.kind] = counts.get(result.kind, 0) + 1
        if result.dump_path:
            dumped_query_ids.append(result.query_id)
        print_stat(idx, args.repeat, result)

        if args.sleep > 0 and idx < args.repeat:
            time.sleep(args.sleep)

    print(
        "[SUMMARY] "
        + " ".join(f"{key}={value}" for key, value in counts.items())
        + f" total={args.repeat}",
        file=sys.stderr,
    )

    if dumped_query_ids:
        print(
            "[SUMMARY_DUMPS] query_ids=" + ",".join(dumped_query_ids),
            file=sys.stderr,
        )

    if counts["silent_missing_tool_call"] > 0:
        print(
            "[RESULT] FAIL: still observed silent missing tool_call.",
            file=sys.stderr,
        )
        return 3

    if counts["other_error"] > 0:
        print(
            "[RESULT] FAIL: observed other errors.",
            file=sys.stderr,
        )
        return 4

    print(
        "[RESULT] PASS: no silent missing tool_call observed; malformed cases, "
        "if any, were surfaced as retryable errors.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
