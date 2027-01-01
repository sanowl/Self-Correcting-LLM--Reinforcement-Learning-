#!/usr/bin/env python3
"""Score independently labelled first and second attempts; no model/GPU required."""
import argparse
import json
from pathlib import Path


DEMO_RECORDS = [
    {"first_correct": False, "second_correct": True},
    {"first_correct": True, "second_correct": False},
    {"first_correct": False, "second_correct": False},
    {"first_correct": True, "second_correct": True},
]


def score_attempts(records):
    """Compute paired metrics from boolean correctness labels."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array of paired attempts")
    first_correct = second_correct = corrected = regressed = 0
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Record {index} must be an object")
        first, second = row.get("first_correct"), row.get("second_correct")
        if type(first) is not bool or type(second) is not bool:
            raise ValueError(f"Record {index} must contain two boolean correctness labels")
        first_correct += first
        second_correct += second
        corrected += not first and second
        regressed += first and not second
    n = len(records)
    return {
        "examples": n,
        "accuracy_first": first_correct / n,
        "accuracy_second": second_correct / n,
        "accuracy_delta": (second_correct - first_correct) / n,
        "incorrect_to_correct_count": corrected,
        "correct_to_incorrect_count": regressed,
        "correction_rate_given_first_incorrect": corrected / (n - first_correct)
        if first_correct < n else None,
        "regression_rate_given_first_correct": regressed / first_correct
        if first_correct > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Use four synthetic pairs")
    group.add_argument("--input", type=Path, help="JSON array of labelled pairs")
    args = parser.parse_args()
    try:
        records = DEMO_RECORDS if args.demo else json.loads(args.input.read_text(encoding="utf-8"))
        report = score_attempts(records)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "source": "synthetic fixture (not model outputs)" if args.demo else str(args.input),
        **report,
    }, indent=2))


if __name__ == "__main__":
    main()
