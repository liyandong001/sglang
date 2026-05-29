#!/bin/bash

# 定义要检查的 URL
URL="http://localhost:${PORT}/health"

# 使用 curl 获取 HTTP 状态码
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" $URL)

# 检查 HTTP 状态码
if [ "$HTTP_STATUS" -eq 200 ]; then
    echo "Health check passed with status code 200"
    exit 0
else
    echo "Health check failed with status code $HTTP_STATUS"
    exit -1
fi