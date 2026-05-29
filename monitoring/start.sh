#!/bin/sh
set -eu

PROMETHEUS_BIN="${PROMETHEUS_BIN:-/usr/bin/prometheus}"
PROMETHEUS_CONFIG_FILE="${PROMETHEUS_CONFIG_FILE:-/prometheus/prometheus.yml}"
SHARED_STORAGE_ROOT="${SHARED_STORAGE_ROOT:-/mnt/wwfs_deamon/ml_platform}"
PROMETHEUS_DATA_DIR="${PROMETHEUS_DATA_DIR:-${SHARED_STORAGE_ROOT}/prometheus}"
PROMETHEUS_RETENTION_TIME="${PROMETHEUS_RETENTION_TIME:-15d}"
PROMETHEUS_WEB_LISTEN_ADDRESS="${PROMETHEUS_WEB_LISTEN_ADDRESS:-0.0.0.0:9090}"
PROMETHEUS_CONSOLE_LIBRARIES="${PROMETHEUS_CONSOLE_LIBRARIES:-/usr/share/prometheus/console_libraries}"
PROMETHEUS_CONSOLE_TEMPLATES="${PROMETHEUS_CONSOLE_TEMPLATES:-/usr/share/prometheus/consoles}"
GRAFANA_BIN="${GRAFANA_BIN:-/usr/share/grafana/bin/grafana}"
GRAFANA_HOME_PATH="${GRAFANA_HOME_PATH:-/usr/share/grafana}"
GRAFANA_CONFIG_FILE="${GRAFANA_CONFIG_FILE:-/grafana/grafana.ini}"
GRAFANA_DATA_DIR="${GRAFANA_DATA_DIR:-/grafana/data}"
GRAFANA_LOG_DIR="${GRAFANA_LOG_DIR:-/grafana/log}"
GRAFANA_PLUGINS_DIR="${GRAFANA_PLUGINS_DIR:-/grafana/plugins}"
GRAFANA_PROVISIONING_DIR="${GRAFANA_PROVISIONING_DIR:-/grafana/provisioning}"
GRAFANA_HTTP_ADDR="${GRAFANA_HTTP_ADDR:-0.0.0.0}"
GRAFANA_HTTP_PORT="${GRAFANA_HTTP_PORT:-3000}"

mkdir -p "${PROMETHEUS_DATA_DIR}" \
  "${GRAFANA_DATA_DIR}" \
  "${GRAFANA_LOG_DIR}" \
  "${GRAFANA_PLUGINS_DIR}"

"${GRAFANA_BIN}" server \
  --homepath="${GRAFANA_HOME_PATH}" \
  --config="${GRAFANA_CONFIG_FILE}" \
  --packaging=docker \
  cfg:server.http_addr="${GRAFANA_HTTP_ADDR}" \
  cfg:server.http_port="${GRAFANA_HTTP_PORT}" \
  cfg:paths.data="${GRAFANA_DATA_DIR}" \
  cfg:paths.logs="${GRAFANA_LOG_DIR}" \
  cfg:paths.plugins="${GRAFANA_PLUGINS_DIR}" \
  cfg:paths.provisioning="${GRAFANA_PROVISIONING_DIR}" &

exec "${PROMETHEUS_BIN}" \
  --config.file="${PROMETHEUS_CONFIG_FILE}" \
  --storage.tsdb.path="${PROMETHEUS_DATA_DIR}" \
  --storage.tsdb.retention.time="${PROMETHEUS_RETENTION_TIME}" \
  --web.listen-address="${PROMETHEUS_WEB_LISTEN_ADDRESS}" \
  --web.console.libraries="${PROMETHEUS_CONSOLE_LIBRARIES}" \
  --web.console.templates="${PROMETHEUS_CONSOLE_TEMPLATES}" \
  --web.enable-lifecycle \
  --web.enable-admin-api \
  "$@"
