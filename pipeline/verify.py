"""Step 6: Compare predicted JSON against the original drawing for verification."""

import json
from typing import Dict, Any, List


def summarise_output(output: Dict[str, Any]) -> Dict[str, int]:
    """Return counts of each entity category in the output."""
    counts: Dict[str, int] = {}
    for key in ("pipe", "pipeComponent", "signal", "equipment",
                "label", "nozzle", "instrument", "OPC",
                "itemnote", "UnUsedText"):
        items = output.get(key, [])
        counts[key] = len(items) if isinstance(items, list) else 0
    return counts


def compare_outputs(
    predicted: Dict[str, Any],
    target: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare predicted output against a target for discrepancy analysis."""
    pred_counts = summarise_output(predicted)
    tgt_counts = summarise_output(target)

    diffs: Dict[str, Any] = {"count_diffs": {}, "missing_categories": [], "extra_categories": []}

    all_keys = set(pred_counts.keys()) | set(tgt_counts.keys())
    for key in sorted(all_keys):
        pc = pred_counts.get(key, 0)
        tc = tgt_counts.get(key, 0)
        if pc != tc:
            diffs["count_diffs"][key] = {"predicted": pc, "target": tc, "diff": pc - tc}

    for key in tgt_counts:
        if tgt_counts[key] > 0 and pred_counts.get(key, 0) == 0:
            diffs["missing_categories"].append(key)

    for key in pred_counts:
        if pred_counts[key] > 0 and tgt_counts.get(key, 0) == 0:
            diffs["extra_categories"].append(key)

    return diffs


def print_verification_report(
    predicted: Dict[str, Any],
    target_path: str = "",
) -> None:
    """Print a summary verification report."""
    counts = summarise_output(predicted)
    total = sum(counts.values())

    print("\n=== Verification Report ===")
    print(f"Total entities: {total}")
    for key, count in sorted(counts.items()):
        print(f"  {key}: {count}")

    if target_path:
        try:
            with open(target_path, "r", encoding="utf-8-sig") as f:
                target = json.load(f)
            diffs = compare_outputs(predicted, target)

            if diffs["count_diffs"]:
                print("\nCount differences vs target:")
                for key, info in diffs["count_diffs"].items():
                    print(f"  {key}: predicted={info['predicted']}, "
                          f"target={info['target']} (diff={info['diff']:+d})")
            else:
                print("\nAll category counts match target!")

            if diffs["missing_categories"]:
                print(f"\nMissing categories: {', '.join(diffs['missing_categories'])}")
            if diffs["extra_categories"]:
                print(f"Extra categories: {', '.join(diffs['extra_categories'])}")
        except FileNotFoundError:
            print(f"\nTarget file not found: {target_path}")
        except json.JSONDecodeError:
            print(f"\nCould not parse target file: {target_path}")

    print("=== End Report ===\n")
