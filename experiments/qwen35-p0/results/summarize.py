"""Recount the public Qwen3.5 P0 evaluation labels without loading a model."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
RUNS = ("sft", "old_grpo48", "p0_g48", "g192_seed42", "g192_seed43", "g349_seed42")
SPLIT_SIZES = {"dev100": 100, "holdout88": 88}
RUN_SPLITS = {(run, split) for run in RUNS for split in SPLIT_SIZES}
RUN_SPLITS.remove(("old_grpo48", "dev100"))
METRICS = (
    "format_valid", "repair_pass", "has_valid_counterexample",
    "all_reference_pass", "joint_success", "strict_success",
)
STAGES = ("initial", "final")
LABELS = tuple(f"{stage}_{metric}" for stage in STAGES for metric in METRICS)
INITIAL_TEST_GATE = "initial_valid_tests_passed"
FIELDS = ("run", "split", "task_id", "case_id", *LABELS, INITIAL_TEST_GATE)


def read_labels(path: Path) -> dict:
    groups = defaultdict(dict)
    task_ids = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected evaluation label schema")
        for row in reader:
            group = row["run"], row["split"]
            if group not in RUN_SPLITS:
                raise ValueError(f"Unexpected group: {group}")
            task_id, case_id = row["task_id"], row["case_id"]
            if not re.fullmatch(r"(?:MBPP|HumanEval)/\d+", task_id or ""):
                raise ValueError(f"Invalid task ID at CSV line {reader.line_num}")
            if not re.fullmatch(r"[0-9a-f]{64}", case_id or ""):
                raise ValueError(f"Invalid case ID at CSV line {reader.line_num}")
            if task_id in task_ids[group] or case_id in groups[group]:
                raise ValueError(f"Duplicate task or case in {group}: {task_id}")
            if None in row or any(row[key] not in ("0", "1") for key in (*LABELS, INITIAL_TEST_GATE)):
                raise ValueError(f"Invalid binary label at CSV line {reader.line_num}")
            labels = {key: int(row[key]) for key in (*LABELS, INITIAL_TEST_GATE)}
            for stage in STAGES:
                format_valid, repair, valid_test, all_ref, joint, strict = (
                    labels[f"{stage}_{name}"] for name in METRICS
                )
                if not format_valid and any((repair, valid_test, all_ref, joint, strict)):
                    raise ValueError(f"Successful label on invalid format: {group} {task_id}")
                if joint and not (repair and valid_test):
                    raise ValueError(f"Joint success without repair and valid test: {group} {task_id}")
                if strict != (joint and all_ref):
                    raise ValueError(f"Inconsistent strict label: {group} {task_id}")
            if not labels["initial_has_valid_counterexample"] and not labels[INITIAL_TEST_GATE]:
                raise ValueError(f"Initial-test gate failed with no initial valid tests: {group} {task_id}")
            if any(labels[f"initial_{m}"] != labels[f"final_{m}"] for m in ("format_valid", "repair_pass")):
                raise ValueError(f"Pure SCEG changed repair or format: {group} {task_id}")
            groups[group][case_id] = (task_id, labels)
            task_ids[group].add(task_id)
    if set(groups) != RUN_SPLITS:
        raise ValueError("Missing evaluation groups")
    return groups


def recount(path: Path) -> dict:
    groups = read_labels(path)
    case_identity = {}
    summaries = {}
    for (run, split), rows in sorted(groups.items()):
        identity = {case_id: task_id for case_id, (task_id, _) in rows.items()}
        size = SPLIT_SIZES[split]
        if len(rows) != size or case_identity.setdefault(split, identity) != identity:
            raise ValueError(f"Different or incomplete case set: {run}/{split}")
        pairs = [labels for _, labels in rows.values()]
        metrics = {}
        for metric in METRICS:
            before = f"initial_{metric}"
            after = f"final_{metric}"
            metrics[metric] = {
                "initial": sum(row[before] for row in pairs),
                "final": sum(row[after] for row in pairs),
                "gained": sum(row[after] > row[before] for row in pairs),
                "lost": sum(row[after] < row[before] for row in pairs),
            }
        conservative = {
            metric: sum(row[f"final_{metric}"] and row[INITIAL_TEST_GATE] for row in pairs)
            for metric in ("joint_success", "strict_success")
        }
        summaries.setdefault(run, {})[split] = {
            "records": size,
            "metrics": metrics,
            "conservative_final": conservative,
        }
    return {
        "run_split_groups": len(groups),
        "records": sum(len(rows) for rows in groups.values()),
        "runs": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "per_task_metrics.csv")
    parser.add_argument("--check", action="store_true", help="Compare against the released summary")
    args = parser.parse_args()
    summary = recount(args.input)
    if args.check:
        expected = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
        if summary != expected:
            raise ValueError("Published summary differs from per-task labels")
        print(f"Verified: {summary['records']:,} labels in {summary['run_split_groups']} run/split groups.")
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
