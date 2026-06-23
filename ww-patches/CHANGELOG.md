# WW 私有补丁变更记录

## 2026-06-23 - DeepSeek V4 malformed tool call fail-fast

### 背景

DeepSeek V4 有时会输出“看起来像 tool call”的 DSML，但 `invoke name`
格式是坏的。例如模型把命令内容放进 `name` 属性里，并且里面包含未转义
的 JSON 双引号。此时 DSML parser 无法把模型输出转换成 OpenAI
`tool_calls`。

原有行为会静默返回一个普通 completion，`finish_reason=stop`。业务侧收不到
`tool_calls`，上游重试逻辑也不知道这是一次模型/tool-call 协议输出失败。

### 私有行为

新增一个默认关闭的 fail-fast 开关：

```bash
SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR=true
```

开启后，如果模型输出有 tool-call 意图，但无法解析成合法 tool calls：

- 非流式请求返回 OpenAI 风格错误响应，HTTP 状态码为 `502`，
  `type=BadGatewayError`。
- 流式请求在 SSE 中发送 error payload，`code=502`，
  `type=BadGatewayError`，并在 error payload 顶层带上同一个 `id`，
  然后发送 `data: [DONE]`。
- 这类 malformed tool-call 路径不会再发送最终的 `finish_reason=stop`。
- 服务端日志会打印请求 id (`rid`)、parser 名称、是否流式、状态码和解析错误信息。

这个补丁刻意选择 fail-fast，而不是自动修复模型输出。上游调用方看到明确的
502 错误后，可以按重试策略重新请求。

### 影响文件

- `python/sglang/srt/environ.py`
- `python/sglang/srt/function_call/core_types.py`
- `python/sglang/srt/function_call/function_call_parser.py`
- `python/sglang/srt/function_call/deepseekv32_detector.py`
- `python/sglang/srt/entrypoints/openai/serving_base.py`
- `python/sglang/srt/entrypoints/openai/serving_chat.py`
- `test/registered/unit/function_call/test_deepseekv4_tool_call_fail_fast.py`
- `test/registered/unit/entrypoints/openai/test_serving_chat.py`
- `experiments/ds-v4-tool-call-error/check-fail-fast-sse.py`

### 验证方式

```bash
export SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR=true

python3 test/registered/unit/function_call/test_deepseekv4_tool_call_fail_fast.py

python3 test/registered/unit/entrypoints/openai/test_serving_chat.py \
  ServingChatTestCase.test_non_streaming_tool_call_parse_error_returns_error_response

python3 test/registered/unit/entrypoints/openai/test_serving_chat.py \
  ServingChatTestCase.test_streaming_tool_call_parse_error_emits_sse_error
```

端到端压测验证：

```bash
python3 experiments/ds-v4-tool-call-error/check-fail-fast-sse.py \
  experiments/ds-v4-tool-call-error/notool_call.json.bingo \
  -n 1000 \
  --url http://<host>:<port>/v1/chat/completions \
  --token EMPTY \
  --wsid '' \
  --dump-dir ./sse_dumps
```

脚本会统计：

- `with_tool_call`：正常解析出 tool calls。
- `tool_call_parse_error_502`：修复后的预期异常，会 dump 原始 SSE。
- `silent_missing_tool_call`：旧问题形态，会 dump 原始 SSE，应该为 0。
- `other_error`：其他请求或 SSE 错误。

人工验证期间曾临时在 `serving_chat.py` 注入坏 DSML 以确认两种开关行为；
该测试注入逻辑已删除，不属于最终补丁。

### 合并社区上游代码时的检查项

- 检查上游是否改了 `deepseekv32_detector.py` 或 `deepseekv4_detector.py`
  里的 DeepSeek DSML 解析逻辑。
- 检查上游是否改了 `serving_chat.py` 里的 OpenAI chat streaming 错误处理。
- 保留默认关闭语义：`SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR=false`。
- 保留重试语义：malformed tool-call 协议输出应该映射到
  `502 BadGatewayError`，不能静默变成 `finish_reason=stop`。
- 保留解析失败日志里的 `rid`。
- 保留流式 error payload 顶层 `id`，方便上游关联同一次 SSE。
- 重新执行上面的验证命令。
