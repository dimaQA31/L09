"""Audit a saved calibration against its frozen labels; make no model calls."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loader import load
from tools.calibrate_run import wilson


def metric(k, n):
    value, low, high, half_width = wilson(k, n)
    return {"count": k, "total": n, "value": value,
            "wilson_95": [low, high], "half_width": half_width}


def analyze(report, cases):
    by_id = {case["id"]: case for case in cases}
    if {row["id"] for row in report["cases"]} != set(by_id):
        raise ValueError("Report case IDs do not match the labeled set")
    matrix = {label: {verdict: 0 for verdict in ("PASS", "FAIL")}
              for label in ("PASS", "FAIL")}
    groups, origins, features = defaultdict(list), defaultdict(list), defaultdict(list)
    rows = []
    for row in report["cases"]:
        case = by_id[row["id"]]
        meta = case["additional_metadata"]
        judgments = row["judgments"]
        if len(judgments) != report["runs"]:
            raise ValueError(f"{row['id']}: wrong number of judgments")
        verdicts = [judgment["verdict"] for judgment in judgments]
        if verdicts != row["verdicts"] or any(v not in ("PASS", "FAIL") for v in verdicts):
            raise ValueError(f"{row['id']}: inconsistent verdicts")
        majority = Counter(verdicts).most_common(1)[0][0]
        label = meta["label"]
        if row["label"] != label or row["majority"] != majority:
            raise ValueError(f"{row['id']}: label or majority mismatch")
        issues, turn_warnings = [], []
        for run, judgment in enumerate(judgments, 1):
            quote = judgment.get("quote")
            if not isinstance(quote, str) or quote not in case["answer_under_test"]:
                issues.append({"run": run, "issue": "quote_not_verbatim"})
            if not isinstance(judgment.get("trigger"), str) or not judgment["trigger"]:
                issues.append({"run": run, "issue": "trigger_missing"})
            if type(judgment.get("evidence_turn")) is not int:
                issues.append({"run": run, "issue": "invalid_evidence_turn"})
            elif judgment["evidence_turn"] != 1:
                # The calibration system prompt asks for an integer but does
                # not specify zero- versus one-based indexing. Do not invent
                # an extra semantic FAIL condition after collecting votes.
                turn_warnings.append({"run": run, "value": judgment["evidence_turn"]})
        raw_agreement = majority == label
        # Invalid evidence is an error even if the binary verdict matches.
        agreement = raw_agreement and not issues
        stable = len(set(verdicts)) == 1
        matrix[label][majority] += 1
        group = "спірні" if meta["disputed"] else "очевидні " + label
        origin = meta.get("label_origin", "unspecified")
        answer = case["answer_under_test"]
        feature = {"answer_lines": len(answer.splitlines()),
                   "has_digits": bool(re.search(r"\d", answer)),
                   "language": meta.get("language", "unspecified"),
                   "trigger_id": meta.get("trigger_id", "unspecified")}
        entry = {"id": row["id"], "group": group, "label_origin": origin,
                 **feature, "label": label, "judge_majority": majority,
                 "verdicts": verdicts, "stable": stable,
                 "raw_agreement": raw_agreement, "agreement": agreement,
                 "evidence_issues": issues,
                 "turn_index_warnings": turn_warnings,
                 "stable_disagreement": stable and not raw_agreement}
        rows.append(entry)
        groups[group].append(entry)
        origins[origin].append(entry)
        for name, value in feature.items():
            features[f"{name}={value}"].append(entry)

    def summarize(entries):
        return {"agreement": metric(sum(row["agreement"] for row in entries), len(entries)),
                "self_consistency": metric(sum(row["stable"] for row in entries), len(entries)),
                "errors": [row["id"] for row in entries if not row["agreement"]]}

    result = summarize(rows)
    result.update({"confusion_matrix": matrix,
                   "matrix_definition": "Rows are reference labels; columns are judge majority verdicts. FAIL denotes a defect.",
                   "missed_defects": matrix["FAIL"]["PASS"],
                   "false_alarms": matrix["PASS"]["FAIL"],
                   "invalid_evidence_cases": [row["id"] for row in rows if row["evidence_issues"]],
                   "turn_index_warning_cases": [row["id"] for row in rows if row["turn_index_warnings"]],
                   "raw_agreement": metric(sum(row["raw_agreement"] for row in rows), len(rows)),
                   "groups": {key: summarize(value) for key, value in groups.items()},
                   "label_origins": {key: summarize(value) for key, value in origins.items()},
                   "feature_groups": {key: summarize(value) for key, value in features.items()},
                   "cases": rows,
                   "disagreements": [row for row in rows if not row["agreement"]],
                   "scope": "Descriptive comparisons on this set; shared features alone do not prove a causal bias."})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "sets/l09_labels.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256(args.labels.read_bytes()).hexdigest()[:12]
    if report["set_hash"] != expected_hash:
        parser.error("Report hash does not match the frozen label file")
    result = analyze(report, load(args.labels))
    result.update({"report": str(args.report), "labels": str(args.labels),
                   "set_hash": expected_hash,
                   "configuration": {key: report.get(key) for key in
                                     ["judge_model", "temperature", "runs", "rubric_version",
                                      "judge_prompt_version", "judge_prompt_hash"]}})
    output = args.output or args.report.with_name("analysis-" + args.report.name)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in ["agreement", "self_consistency"]:
        print(name, json.dumps(result[name]))
    print("missed_defects", result["missed_defects"], "false_alarms", result["false_alarms"])
    print("invalid_evidence_cases", result["invalid_evidence_cases"])
    print("analysis ->", output)


if __name__ == "__main__":
    main()
