#!/usr/bin/env python3
"""Offline merge SGLang torch profiler Chrome traces.

The merged layout is ordered for Perfetto readability:
  1. CPU/Python processes
  2. GPU/CUDA device and stream tracks
  3. PyTorch Profiler span tracks

Each section is ordered by TP/DP/PP/EP rank.

Examples:
  python3 experiments/_shared/profiling/merge_profile_traces.py /mnt/wwfs_deamon/ml_platform/profile/1779181461.9900658
  python3 experiments/_shared/profiling/merge_profile_traces.py /mnt/wwfs_deamon/ml_platform/profile/1779181461.9900658 --stage EXTEND
  python3 experiments/_shared/profiling/merge_profile_traces.py /mnt/wwfs_deamon/ml_platform/profile/1779181461.9900658 --all
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


TRACE_SUFFIX = ".trace.json.gz"
CPU_SECTION = 0
GPU_SECTION = 1
SPAN_SECTION = 2
OTHER_SECTION = 3
RANK_RE = re.compile(
    r"^(?P<profile_id>.+)-TP-\d+(?:-DP-\d+)?(?:-PP-\d+)?(?:-EP-\d+)?"
    r"(?P<stage>-[^.]+)?\.trace\.json\.gz$"
)


class ProfileMerger:
    """Standalone merger for SGLang Chrome traces from TP/DP/PP/EP ranks."""

    def __init__(self, output_dir: str, profile_id: str, trace_files: List[str]):
        self.output_dir = output_dir
        self.profile_id = profile_id
        self.trace_files = trace_files
        self.merged_trace_path = os.path.join(
            output_dir, f"merged-{profile_id}.trace.json.gz"
        )
        self.rank_types = ["tp", "dp", "pp", "ep"]
        self.sort_index_multipliers = {
            "dp_rank": 100_000_000,
            "ep_rank": 1_000_000,
            "pp_rank": 10_000,
            "tp_rank": 100,
        }
        self.pid_sort_index_threshold = 1000

    def merge_chrome_traces(self) -> str:
        if not self.trace_files:
            raise ValueError("No trace files to merge.")

        merged_trace: Dict[str, Any] = {"traceEvents": []}
        all_device_properties = []

        for trace_file in sorted(self.trace_files, key=self._get_rank_sort_key):
            rank_info = self._extract_rank_info(trace_file)
            output = self._handle_file(trace_file, rank_info)
            merged_trace["traceEvents"].extend(output.get("traceEvents", []))

            if "deviceProperties" in output:
                all_device_properties.extend(output["deviceProperties"])
                del output["deviceProperties"]

            for key, value in output.items():
                if key != "traceEvents" and key not in merged_trace:
                    merged_trace[key] = value

        if all_device_properties:
            merged_trace["deviceProperties"] = all_device_properties

        with gzip.open(self.merged_trace_path, "wb") as f:
            f.write(json.dumps(merged_trace).encode("utf-8"))

        return self.merged_trace_path

    def _extract_rank_info(self, filename: str) -> Dict[str, int]:
        basename = os.path.basename(filename)
        rank_info = {}

        for rank_type in self.rank_types:
            match = re.search(rf"{rank_type.upper()}-(\d+)", basename)
            if match:
                rank_info[f"{rank_type}_rank"] = int(match.group(1))

        return rank_info

    def _create_rank_label(self, rank_info: Dict[str, int]) -> str:
        parts = []
        for rank_type in self.rank_types:
            rank_key = f"{rank_type}_rank"
            if rank_key in rank_info:
                parts.append(f"{rank_type.upper()}{rank_info[rank_key]:02d}")

        return f"[{'-'.join(parts)}]" if parts else "[Unknown]"

    def _handle_file(self, path: str, rank_info: Dict[str, int]) -> Dict[str, Any]:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            trace = json.load(f)

        if isinstance(trace, list):
            output: Dict[str, Any] = {"traceEvents": trace}
        else:
            output = {key: value for key, value in trace.items() if key != "traceEvents"}
            output["traceEvents"] = trace.get("traceEvents", [])

        process_names, process_sort_indexes = self._collect_process_metadata(
            output.get("traceEvents", [])
        )
        output["traceEvents"] = self._process_events(
            output.get("traceEvents", []),
            rank_info,
            process_names,
            process_sort_indexes,
        )
        return output

    def _collect_process_metadata(
        self, events: List[Dict[str, Any]]
    ) -> Tuple[Dict[Any, str], Dict[Any, int]]:
        process_names: Dict[Any, str] = {}
        process_sort_indexes: Dict[Any, int] = {}

        for event in events:
            if event.get("ph") != "M":
                continue

            pid = event.get("pid")
            args = event.get("args") or {}
            if event.get("name") == "process_name":
                name = args.get("name")
                if name is not None:
                    process_names[pid] = str(name)
            elif event.get("name") == "process_sort_index":
                sort_index = self._maybe_cast_int(args.get("sort_index"))
                if sort_index is not None:
                    process_sort_indexes[pid] = sort_index

        return process_names, process_sort_indexes

    def _process_events(
        self,
        events: List[Dict[str, Any]],
        rank_info: Dict[str, int],
        process_names: Dict[Any, str],
        process_sort_indexes: Dict[Any, int],
    ) -> List[Dict[str, Any]]:
        rank_label = self._create_rank_label(rank_info)
        seen_pids = set()
        pids_with_sort_index = set()
        pids_with_process_name = set()

        for event in events:
            original_pid = event.get("pid")
            process_name = process_names.get(original_pid)
            merged_pid = self._merged_pid(rank_label, original_pid, process_name)

            if event.get("name") == "process_name":
                event.setdefault("args", {})
                event["args"]["name"] = self._display_process_name(
                    rank_label, original_pid, process_name
                )
                pids_with_process_name.add(original_pid)

            if event.get("name") == "process_sort_index":
                event.setdefault("args", {})
                event["args"]["sort_index"] = self._calculate_sort_index(
                    rank_info,
                    original_pid,
                    process_name,
                    process_sort_indexes.get(original_pid),
                )

            if "pid" in event:
                seen_pids.add(original_pid)
                event["pid"] = merged_pid

            if event.get("name") == "process_sort_index" and "pid" in event:
                pids_with_sort_index.add(original_pid)

        for original_pid in sorted(seen_pids - pids_with_process_name, key=str):
            process_name = process_names.get(original_pid)
            events.append(
                {
                    "ph": "M",
                    "name": "process_name",
                    "pid": self._merged_pid(rank_label, original_pid, process_name),
                    "args": {
                        "name": self._display_process_name(
                            rank_label, original_pid, process_name
                        )
                    },
                }
            )

        for original_pid in sorted(seen_pids - pids_with_sort_index, key=str):
            process_name = process_names.get(original_pid)
            events.append(
                {
                    "ph": "M",
                    "name": "process_sort_index",
                    "pid": self._merged_pid(rank_label, original_pid, process_name),
                    "args": {
                        "sort_index": self._calculate_sort_index(
                            rank_info,
                            original_pid,
                            process_name,
                            process_sort_indexes.get(original_pid),
                        )
                    },
                }
            )

        return events

    def _calculate_sort_index(
        self,
        rank_info: Dict[str, int],
        pid,
        process_name: Optional[str],
        original_sort_index: Optional[int],
    ) -> int:
        section = self._classify_process(pid, process_name)
        rank_index = self._rank_index(rank_info)
        pid_int = self._maybe_cast_int(pid)

        if original_sort_index is not None:
            local_index = original_sort_index % 1_000_000
        elif pid_int is not None:
            local_index = abs(pid_int) + 10_000
        else:
            local_index = abs(hash(str(pid))) % 100_000

        return section * 1_000_000_000 + rank_index * 1_000_000 + local_index

    def _classify_process(self, pid, process_name: Optional[str]) -> int:
        text = f"{pid} {process_name or ''}".lower()
        if "spans" in text or "pytorch profiler" in text:
            return SPAN_SECTION

        pid_int = self._maybe_cast_int(pid)
        if pid_int is None:
            return OTHER_SECTION
        if abs(pid_int) >= self.pid_sort_index_threshold:
            return CPU_SECTION
        return GPU_SECTION

    def _rank_index(self, rank_info: Dict[str, int]) -> int:
        return (
            rank_info.get("dp_rank", 0) * 100_000
            + rank_info.get("ep_rank", 0) * 1_000
            + rank_info.get("pp_rank", 0) * 100
            + rank_info.get("tp_rank", 0)
        )

    def _get_rank_sort_key(self, path: str) -> Tuple[int, int, int, int]:
        rank_info = self._extract_rank_info(path)
        return tuple(
            rank_info.get(f"{rank_type}_rank", 0)
            for rank_type in ["dp", "ep", "pp", "tp"]
        )

    @staticmethod
    def _maybe_cast_int(value) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _merged_pid(self, rank_label: str, pid, process_name: Optional[str]) -> str:
        return f"{rank_label} pid={pid}"

    def _display_process_name(
        self, rank_label: str, pid, process_name: Optional[str]
    ) -> str:
        friendly = self._friendly_process_key(pid, process_name)
        return f"{rank_label} {friendly}"

    def _friendly_process_key(self, pid, process_name: Optional[str]) -> str:
        text = f"{pid} {process_name or ''}".lower()
        if "spans" in text or "pytorch profiler" in text:
            return "Spans"

        pid_int = self._maybe_cast_int(pid)
        if pid_int is None:
            return str(pid)
        if pid_int < 0 or pid_int >= self.pid_sort_index_threshold:
            return "CPU"
        if 0 <= pid_int < self.pid_sort_index_threshold:
            return f"GPU{pid_int}"
        return str(pid)


def normalize_stage(stage: Optional[str]) -> Optional[str]:
    if stage is None:
        return None

    stage = stage.strip()
    aliases = {
        "prefill": "EXTEND",
        "extend": "EXTEND",
        "decode": "DECODE",
    }
    return aliases.get(stage.lower(), stage)


def parse_trace_file(path: Path):
    match = RANK_RE.match(path.name)
    if match is None:
        return None

    stage = match.group("stage")
    return {
        "path": path,
        "profile_id": match.group("profile_id"),
        "stage": stage[1:] if stage else None,
    }


def discover_trace_files(profile_dir: Path):
    traces = []
    for path in profile_dir.iterdir():
        if not path.name.endswith(TRACE_SUFFIX):
            continue
        if path.name.startswith("merged-"):
            continue
        if "-TP-" not in path.name:
            continue

        item = parse_trace_file(path)
        if item is not None:
            traces.append(item)

    return sorted(traces, key=lambda x: x["path"].name)


def group_key(item, split_by_stage: bool):
    if split_by_stage:
        return item["profile_id"], item["stage"]
    return item["profile_id"], None


def choose_groups(traces, profile_id: Optional[str], stage: Optional[str], merge_all: bool):
    selected = traces
    if profile_id is not None:
        selected = [x for x in selected if x["profile_id"] == profile_id]
    if stage is not None:
        selected = [x for x in selected if x["stage"] == stage]

    if not selected:
        raise SystemExit("No matching trace files found.")

    split_by_stage = stage is not None
    groups = defaultdict(list)
    for item in selected:
        groups[group_key(item, split_by_stage)].append(str(item["path"]))

    if merge_all:
        return dict(groups)

    if len(groups) == 1:
        return dict(groups)

    print("Multiple profile groups found. Re-run with --all, --profile-id, or --stage.")
    print()
    for (pid, group_stage), files in sorted(groups.items()):
        stage_label = group_stage or "all-stages"
        print(f"  profile_id={pid} stage={stage_label} files={len(files)}")
    raise SystemExit(2)


def merge_group(profile_dir: Path, profile_id: str, stage: Optional[str], files: Iterable[str]):
    files = sorted(files)
    merged_profile_id = f"{profile_id}-{stage}" if stage else profile_id
    merger = ProfileMerger(str(profile_dir), merged_profile_id, files)
    merged_path = merger.merge_chrome_traces()
    return merged_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline merge SGLang torch profiler trace files in a profile directory."
    )
    parser.add_argument(
        "profile_dir",
        help="Directory containing *-TP-*.trace.json.gz files.",
    )
    parser.add_argument(
        "--profile-id",
        default=None,
        help="Profile id/prefix before -TP-. If omitted, infer from files.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        help="Only merge one stage, e.g. EXTEND, DECODE, prefill, or decode.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Merge all discovered profile groups in the directory.",
    )
    args = parser.parse_args()

    profile_dir = Path(args.profile_dir).expanduser().resolve()
    if not profile_dir.is_dir():
        raise SystemExit(f"Profile directory does not exist: {profile_dir}")

    stage = normalize_stage(args.stage)
    traces = discover_trace_files(profile_dir)
    if not traces:
        raise SystemExit(f"No trace files found in: {profile_dir}")

    groups = choose_groups(traces, args.profile_id, stage, args.all)

    print(f"Profile dir: {profile_dir}")
    for (profile_id, group_stage), files in sorted(groups.items()):
        stage_label = group_stage or "all-stages"
        print()
        print(f"Merging profile_id={profile_id} stage={stage_label} files={len(files)}")
        for file in files:
            print(f"  {os.path.basename(file)}")

        merged_path = merge_group(profile_dir, profile_id, group_stage, files)
        print(f"  -> {merged_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
