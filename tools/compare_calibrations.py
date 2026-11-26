"""Compare two saved calibrations against the same frozen reference set."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loader import load
from tools.analyze_calibration import analyze


def compare(before, after, cases):
    left = analyze(before, cases)
    right = analyze(after, cases)
    previous = {row["id"]: row for row in left["cases"]}
    fixed, introduced, persistent, changed = [], [], [], []
    for row in right["cases"]:
        prior = previous[row["id"]]
        if not prior["agreement"] and row["agreement"]:
            fixed.append(row["id"])
        elif prior["agreement"] and not row["agreement"]:
            introduced.append(row["id"])
        elif not prior["agreement"] and not row["agreement"]:
            persistent.append(row["id"])
        if prior["judge_majority"] != row["judge_majority"]:
            changed.append(row["id"])
    keys = ["judge_model", "temperature", "runs", "rubric_version",
            "max_output_tokens", "judge_prompt_version", "judge_prompt_hash"]
    configuration_changes = {key: {"before": before.get(key), "after": after.get(key)}
                             for key in keys if before.get(key) != after.get(key)}
    groups = {key: {"before": left["groups"][key], "after": right["groups"][key]}
              for key in left["groups"]}
    origins = {key: {"before": left["label_origins"][key],
                     "after": right["label_origins"][key]}
               for key in left["label_origins"]}
    before_quotes = [j["quote"] for r in before["cases"] for j in r["judgments"]]
    after_quotes = [j["quote"] for r in after["cases"] for j in r["judgments"]]
    return {
        "agreement_before": left["agreement"], "agreement_after": right["agreement"],
        "self_consistency_before": left["self_consistency"],
        "self_consistency_after": right["self_consistency"],
        "groups": groups, "label_origins": origins,
        "fixed_errors": fixed, "introduced_errors": introduced,
        "persistent_errors": persistent, "changed_majorities": changed,
        "confusion_matrix_before": left["confusion_matrix"],
        "confusion_matrix_after": right["confusion_matrix"],
        "missed_defects_before": left["missed_defects"],
        "missed_defects_after": right["missed_defects"],
        "false_alarms_before": left["false_alarms"],
        "false_alarms_after": right["false_alarms"],
        "invalid_evidence_before": left["invalid_evidence_cases"],
        "invalid_evidence_after": right["invalid_evidence_cases"],
        "configuration_changes": configuration_changes,
        "average_quote_characters_before": sum(map(len, before_quotes)) / len(before_quotes),
        "average_quote_characters_after": sum(map(len, after_quotes)) / len(after_quotes),
        "non_one_turn_indices_before": sum(j["evidence_turn"] != 1
                                            for r in before["cases"] for j in r["judgments"]),
        "non_one_turn_indices_after": sum(j["evidence_turn"] != 1
                                           for r in after["cases"] for j in r["judgments"]),
        "intervals_overlap": max(left["agreement"]["wilson_95"][0],
                                 right["agreement"]["wilson_95"][0]) <= min(
                                     left["agreement"]["wilson_95"][1],
                                     right["agreement"]["wilson_95"][1]),
        "scope": "Same-set measurement after instruction development; not independent held-out validation."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "sets/l09_labels.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256(args.labels.read_bytes()).hexdigest()[:12]
    if before["set_hash"] != expected_hash or after["set_hash"] != expected_hash:
        parser.error("Both reports must match the same frozen label file")
    result = compare(before, after, load(args.labels))
    result.update({"before_report": str(args.before), "after_report": str(args.after),
                   "labels": str(args.labels), "set_hash": expected_hash})
    output = args.output or args.after.with_name("comparison-" + args.after.name)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key in ["agreement_before", "agreement_after", "self_consistency_before",
                "self_consistency_after", "fixed_errors", "introduced_errors", "persistent_errors"]:
        print(key, result[key])
    print("comparison ->", output)


if __name__ == "__main__":
    main()
