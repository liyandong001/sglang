#!/usr/bin/env python3
import argparse
import json

from flask import Flask, jsonify


DEFAULT_WORKER_TARGET_GROUPS = [
    {
        "targets": ["29.119.97.104:5001"],
        "labels": {
            "runtime_role": "prefill",
            "worker_id": "prefill-worker-0",
            "task_id": "mock-prefill-0",
            "node_ip": "29.119.97.104",
        },
    },
    {
        "targets": ["29.119.97.114:5002"],
        "labels": {
            "runtime_role": "decode",
            "worker_id": "decode-worker-0",
            "task_id": "mock-decode-0",
            "node_ip": "29.119.97.114",
        },
    },
    {
        "targets": ["29.119.97.114:5003"],
        "labels": {
            "runtime_role": "decode",
            "worker_id": "decode-worker-1",
            "task_id": "mock-decode-1",
            "node_ip": "29.119.97.114",
        },
    },
]
DEFAULT_SMG_TARGETS = ["29.119.97.104:29000"]

DEFAULT_WORKER_LABELS = {
    "cluster": "local-test",
    "deployment": "sglang-pd-local",
    "model_name": "Qwen3.5-35B-A3B-Memstream-SFT",
    "engine": "sglang",
    "runtime_role": "regular",
    "gpu_type": "H20",
    "worker_id": "mock-worker-0",
    "state": "ready",
}

DEFAULT_SMG_LABELS = {
    "cluster": "local-test",
    "deployment": "mock-smg",
    "smg_group": "mock-router",
    "smg_id": "mock-smg-0",
    "state": "ready",
}

STATE = {
    "worker_target_groups": [],
    "smg_targets": DEFAULT_SMG_TARGETS,
    "smg_labels": DEFAULT_SMG_LABELS,
}

app = Flask(__name__)


def parse_labels(label_args):
    labels = {}
    for item in label_args:
        if "=" not in item:
            raise ValueError(f"invalid label {item!r}, expected key=value")
        key, value = item.split("=", 1)
        labels[key] = value
    return labels


def normalize_targets(targets):
    return [target.strip() for target in targets if target.strip()]


def build_target_groups(default_groups, common_labels, label_overrides=None):
    target_groups = []
    label_overrides = label_overrides or {}
    for group in default_groups:
        labels = dict(common_labels)
        labels.update(group.get("labels", {}))
        labels.update(label_overrides)
        targets = normalize_targets(group.get("targets", []))
        if targets:
            target_groups.append({"targets": targets, "labels": labels})
    return target_groups


STATE["worker_target_groups"] = build_target_groups(
    DEFAULT_WORKER_TARGET_GROUPS, DEFAULT_WORKER_LABELS
)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/prometheus/worker-targets", methods=["GET"])
def worker_targets():
    return jsonify(STATE["worker_target_groups"])


@app.route("/prometheus/smg-targets", methods=["GET"])
def smg_targets():
    return jsonify(
        [
            {
                "targets": STATE["smg_targets"],
                "labels": STATE["smg_labels"],
            }
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Mock Prometheus HTTP SD endpoint.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--worker-target", action="append", default=[])
    parser.add_argument("--smg-target", action="append", default=[])
    parser.add_argument("--worker-label", action="append", default=[])
    parser.add_argument("--smg-label", action="append", default=[])
    args = parser.parse_args()

    worker_label_overrides = parse_labels(args.worker_label)
    worker_labels = dict(DEFAULT_WORKER_LABELS)
    worker_labels.update(worker_label_overrides)

    smg_labels = dict(DEFAULT_SMG_LABELS)
    smg_labels.update(parse_labels(args.smg_label))

    worker_targets = normalize_targets(args.worker_target)
    if worker_targets:
        STATE["worker_target_groups"] = [
            {"targets": worker_targets, "labels": worker_labels}
        ]
    else:
        STATE["worker_target_groups"] = build_target_groups(
            DEFAULT_WORKER_TARGET_GROUPS,
            DEFAULT_WORKER_LABELS,
            worker_label_overrides,
        )
    STATE["smg_targets"] = normalize_targets(args.smg_target) or DEFAULT_SMG_TARGETS
    STATE["smg_labels"] = smg_labels

    print(f"Mock HTTP SD listening on {args.host}:{args.port}", flush=True)
    print(
        "worker target groups: "
        + json.dumps(STATE["worker_target_groups"], ensure_ascii=False),
        flush=True,
    )
    print(f"smg targets: {STATE['smg_targets']}", flush=True)

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
