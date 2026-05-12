#!/usr/bin/env python3
import argparse

from flask import Flask, jsonify


DEFAULT_WORKER_TARGETS = ["29.163.146.82:8021"]
DEFAULT_SMG_TARGETS = ["29.119.97.104:5001"]

DEFAULT_WORKER_LABELS = {
    "cluster": "local-test",
    "deployment": "mock-worker",
    "model_name": "mock-model",
    "engine": "sglang",
    "runtime_role": "regular",
    "gpu_type": "mock",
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
    "worker_targets": DEFAULT_WORKER_TARGETS,
    "worker_labels": DEFAULT_WORKER_LABELS,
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


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/prometheus/worker-targets", methods=["GET"])
def worker_targets():
    return jsonify(
        [
            {
                "targets": STATE["worker_targets"],
                "labels": STATE["worker_labels"],
            }
        ]
    )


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

    worker_labels = dict(DEFAULT_WORKER_LABELS)
    worker_labels.update(parse_labels(args.worker_label))

    smg_labels = dict(DEFAULT_SMG_LABELS)
    smg_labels.update(parse_labels(args.smg_label))

    STATE["worker_targets"] = args.worker_target or DEFAULT_WORKER_TARGETS
    STATE["worker_labels"] = worker_labels
    STATE["smg_targets"] = args.smg_target or DEFAULT_SMG_TARGETS
    STATE["smg_labels"] = smg_labels

    print(f"Mock HTTP SD listening on {args.host}:{args.port}", flush=True)
    print(f"worker targets: {STATE['worker_targets']}", flush=True)
    print(f"smg targets: {STATE['smg_targets']}", flush=True)

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
