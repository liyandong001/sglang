# WW 私有补丁说明

这个目录用于记录本 fork 里维护的私有改动。这些改动通常不预期由
SGLang 社区上游长期维护，但对我们的业务行为是必要的。

每次新增、删除、调整或 rebase 私有逻辑时，都应该更新
`CHANGELOG.md`。每条记录建议包含：

- 为什么需要这个补丁
- 对用户或上游调用方可见的行为变化
- 涉及的配置项或环境变量
- 改动过的文件
- 单测或人工验证方式
- 后续合并社区上游代码时需要重点检查什么

目标是让后续合并社区上游代码时更可控：先读这个目录，确认哪些私有行为
必须保留，再按记录重新验证。

## 当前私有补丁

### DeepSeek V4 malformed tool call fail-fast

当 DeepSeek V4 输出有 tool-call 意图但 DSML 格式损坏时，默认仍保持社区
旧行为；开启下面的环境变量后，服务端会 fail-fast：

```bash
SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR=true
```

开启后：

- 非流式返回 `502 BadGatewayError`。
- 流式发送 SSE error payload，`code=502`，并保留顶层 `id` 方便上游关联
  前序 chunk 和服务端日志。
- 服务端日志可搜索 `Tool call parse error`，日志中包含 `rid`、parser、
  stream 和 status code。
- 相关验证脚本在 `experiments/ds-v4-tool-call-error/check-fail-fast-sse.py`。
