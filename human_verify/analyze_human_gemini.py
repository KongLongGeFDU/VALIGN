#!/usr/bin/env python3
"""Compare three human annotations directly with the Gemini reference labels.

For each packet, and descriptively for both packets pooled, report:
  - relevance: agreement, Cohen's kappa, and Matthews correlation (phi)
  - stance: agreement, Cohen's kappa, and Cramer's V
  - conditional yes/no stance when both raters mark an item relevant

The three-human result is a per-item majority vote. A stance item is omitted
from the majority comparison only if the three humans choose three different
stance labels. Fleiss' kappa and unanimity summarize agreement among humans.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACKETS = ("random_240", "stratified_240")
HUMANS = ("human1", "human2", "human3")
REL_CATEGORIES = ("true", "false")
STANCE_CATEGORIES = ("yes", "no", "none")


def norm_relevance(value: str) -> str:
    value = (value or "").strip().lower()
    if value in {"true", "1", "yes"}:
        return "true"
    if value in {"false", "0", "no"}:
        return "false"
    return ""


def norm_stance(value: str) -> str:
    value = (value or "").strip().lower()
    return value if value in STANCE_CATEGORIES else ""


def load_labels(
    path: Path,
    relevance_column: str,
    stance_column: str,
) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            item_id = (row.get("item_id") or "").strip()
            if not item_id:
                raise ValueError(f"{path}:{line_number}: missing item_id")
            if item_id in labels:
                raise ValueError(f"{path}:{line_number}: duplicate item_id {item_id}")
            relevance = norm_relevance(row.get(relevance_column, ""))
            stance = norm_stance(row.get(stance_column, ""))
            if not relevance:
                raise ValueError(f"{path}:{line_number}: invalid relevance label")
            if not stance:
                raise ValueError(f"{path}:{line_number}: invalid stance label")
            if relevance == "false" and stance != "none":
                raise ValueError(
                    f"{path}:{line_number}: irrelevant item must use stance=none"
                )
            labels[item_id] = {
                "relevant": relevance,
                "stance": stance,
            }
    return labels


def load_all() -> tuple[
    dict[str, dict[str, dict[str, str]]],
    dict[str, dict[str, dict[str, dict[str, str]]]],
    dict[str, dict[str, str]],
]:
    gemini = {}
    humans = {human: {} for human in HUMANS}
    languages = {}
    for packet in PACKETS:
        reference_path = HERE / packet / "gemini_results.csv"
        gemini[packet] = load_labels(
            reference_path,
            "gemini_relevant",
            "gemini_stance",
        )
        with reference_path.open(encoding="utf-8-sig", newline="") as handle:
            languages[packet] = {
                row["item_id"].strip(): row["language"].strip()
                for row in csv.DictReader(handle)
            }
        expected_ids = set(gemini[packet])
        if set(languages[packet]) != expected_ids:
            raise ValueError(f"{reference_path}: language metadata mismatch")
        for human in HUMANS:
            path = HERE / "human_results" / human / f"{packet}.csv"
            humans[human][packet] = load_labels(path, "relevant", "stance")
            actual_ids = set(humans[human][packet])
            if actual_ids != expected_ids:
                missing = len(expected_ids - actual_ids)
                extra = len(actual_ids - expected_ids)
                raise ValueError(
                    f"{path}: item_id mismatch (missing={missing}, extra={extra})"
                )
    return gemini, humans, languages


def agreement(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    return sum(left == right for left, right in pairs) / len(pairs)


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    count = len(pairs)
    categories = {label for pair in pairs for label in pair}
    observed = agreement(pairs)
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    expected = sum(
        (left_counts[category] / count) * (right_counts[category] / count)
        for category in categories
    )
    if math.isclose(expected, 1.0):
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def matthews_correlation(
    pairs: list[tuple[str, str]],
    positive: str,
) -> float | None:
    if not pairs:
        return None
    tp = sum(left == positive and right == positive for left, right in pairs)
    tn = sum(left != positive and right != positive for left, right in pairs)
    fp = sum(left != positive and right == positive for left, right in pairs)
    fn = sum(left == positive and right != positive for left, right in pairs)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else None


def cramers_v(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    left_categories = sorted({left for left, _ in pairs})
    right_categories = sorted({right for _, right in pairs})
    dimensions = min(len(left_categories) - 1, len(right_categories) - 1)
    if dimensions <= 0:
        return None

    count = len(pairs)
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    cells = Counter(pairs)
    chi_squared = 0.0
    for left in left_categories:
        for right in right_categories:
            expected = left_counts[left] * right_counts[right] / count
            chi_squared += (cells[(left, right)] - expected) ** 2 / expected
    return math.sqrt(chi_squared / (count * dimensions))


def fleiss_kappa(
    items: list[list[str]],
    categories: tuple[str, ...],
) -> float | None:
    if not items:
        return None
    rater_count = len(items[0])
    complete = [
        labels
        for labels in items
        if len(labels) == rater_count and all(label in categories for label in labels)
    ]
    if not complete or rater_count < 2:
        return None

    category_totals = Counter(label for labels in complete for label in labels)
    category_proportions = {
        category: category_totals[category] / (len(complete) * rater_count)
        for category in categories
    }
    item_agreements = []
    for labels in complete:
        counts = Counter(labels)
        agreeing_pairs = sum(count * (count - 1) for count in counts.values())
        item_agreements.append(agreeing_pairs / (rater_count * (rater_count - 1)))
    observed = sum(item_agreements) / len(item_agreements)
    expected = sum(proportion**2 for proportion in category_proportions.values())
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def valid_pairs(
    left: dict[str, str],
    right: dict[str, str],
    field: str,
    allowed: tuple[str, ...],
) -> list[tuple[str, str]]:
    left_value = left[field]
    right_value = right[field]
    return [(left_value, right_value)] if left_value in allowed and right_value in allowed else []


def majority_label(labels: list[str], allowed: tuple[str, ...]) -> str:
    if len(labels) != len(HUMANS) or any(label not in allowed for label in labels):
        return ""
    label, count = Counter(labels).most_common(1)[0]
    return label if count >= 2 else ""


def build_majority(
    packet: str,
    item_ids: list[str],
    humans: dict[str, dict[str, dict[str, dict[str, str]]]],
) -> dict[str, dict[str, str]]:
    result = {}
    for item_id in item_ids:
        result[item_id] = {
            "relevant": majority_label(
                [humans[human][packet][item_id]["relevant"] for human in HUMANS],
                REL_CATEGORIES,
            ),
            "stance": majority_label(
                [humans[human][packet][item_id]["stance"] for human in HUMANS],
                STANCE_CATEGORIES,
            ),
        }
    return result


def comparison_metrics(
    reference_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
) -> dict[str, object]:
    relevance_pairs = []
    stance_pairs = []
    conditional_pairs = []
    for reference, candidate in zip(reference_rows, candidate_rows, strict=True):
        relevance_pairs.extend(
            valid_pairs(reference, candidate, "relevant", REL_CATEGORIES)
        )
        stance_pairs.extend(valid_pairs(reference, candidate, "stance", STANCE_CATEGORIES))
        if reference["relevant"] == candidate["relevant"] == "true":
            conditional_pairs.extend(
                valid_pairs(reference, candidate, "stance", ("yes", "no"))
            )

    return {
        "relevance": {
            "n": len(relevance_pairs),
            "agreement": agreement(relevance_pairs),
            "cohen_kappa": cohen_kappa(relevance_pairs),
            "matthews_correlation": matthews_correlation(relevance_pairs, "true"),
        },
        "stance": {
            "n": len(stance_pairs),
            "agreement": agreement(stance_pairs),
            "cohen_kappa": cohen_kappa(stance_pairs),
            "cramers_v": cramers_v(stance_pairs),
        },
        "conditional_stance": {
            "n": len(conditional_pairs),
            "agreement": agreement(conditional_pairs),
            "cohen_kappa": cohen_kappa(conditional_pairs),
            "matthews_correlation": matthews_correlation(conditional_pairs, "yes"),
        },
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def relevance_performance(
    human_rows: list[dict[str, str]],
    gemini_rows: list[dict[str, str]],
) -> dict[str, object]:
    """Treat human-majority relevance as reference and Gemini as prediction."""
    pairs = [
        (human["relevant"], gemini["relevant"])
        for human, gemini in zip(human_rows, gemini_rows, strict=True)
        if human["relevant"] in REL_CATEGORIES
        and gemini["relevant"] in REL_CATEGORIES
    ]
    tp = sum(human == "true" and gemini == "true" for human, gemini in pairs)
    tn = sum(human == "false" and gemini == "false" for human, gemini in pairs)
    fp = sum(human == "false" and gemini == "true" for human, gemini in pairs)
    fn = sum(human == "true" and gemini == "false" for human, gemini in pairs)
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "n": len(pairs),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "human_relevant_rate": safe_ratio(tp + fn, len(pairs)),
        "gemini_relevant_rate": safe_ratio(tp + fp, len(pairs)),
        "accuracy": safe_ratio(tp + tn, len(pairs)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": safe_ratio(tn, tn + fp),
    }


def majority_calibration_by_language(
    packet_scope: tuple[str, ...],
    gemini: dict[str, dict[str, dict[str, str]]],
    humans: dict[str, dict[str, dict[str, dict[str, str]]]],
    languages: dict[str, dict[str, str]],
) -> dict[str, object]:
    output = {}
    for language in ("all", "English", "Chinese"):
        gemini_rows = []
        majority_rows = []
        for packet in packet_scope:
            item_ids = [
                item_id
                for item_id in gemini[packet]
                if language == "all" or languages[packet][item_id] == language
            ]
            majority = build_majority(packet, item_ids, humans)
            for item_id in item_ids:
                gemini_rows.append(gemini[packet][item_id])
                majority_rows.append(majority[item_id])
        output[language] = {
            "agreement": comparison_metrics(gemini_rows, majority_rows),
            "gemini_relevance_vs_human_majority": relevance_performance(
                majority_rows, gemini_rows
            ),
        }
    return output


def format_metric(value: object) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def analyze_scope(
    packet_scope: tuple[str, ...],
    gemini: dict[str, dict[str, dict[str, str]]],
    humans: dict[str, dict[str, dict[str, dict[str, str]]]],
) -> dict[str, object]:
    judges: dict[str, dict[str, object]] = {}
    panel_relevance = []
    panel_stance = []

    reference_rows = []
    human_rows = {human: [] for human in HUMANS}
    majority_rows = []
    for packet in packet_scope:
        item_ids = list(gemini[packet])
        majority = build_majority(packet, item_ids, humans)
        for item_id in item_ids:
            reference_rows.append(gemini[packet][item_id])
            for human in HUMANS:
                human_rows[human].append(humans[human][packet][item_id])
            majority_rows.append(majority[item_id])
            panel_relevance.append(
                [humans[human][packet][item_id]["relevant"] for human in HUMANS]
            )
            panel_stance.append(
                [humans[human][packet][item_id]["stance"] for human in HUMANS]
            )

    for human in HUMANS:
        judges[human] = comparison_metrics(reference_rows, human_rows[human])
    judges["human_majority"] = comparison_metrics(reference_rows, majority_rows)

    print("=" * 125)
    print(f"HUMAN vs GEMINI  |  scope: {'+'.join(packet_scope)}")
    print("=" * 125)
    print(
        f"{'judge':<16} | {'rel_n':>5} {'rel_agr':>7} {'rel_κ':>6} {'rel_MCC':>7} | "
        f"{'st_n':>5} {'st_agr':>7} {'st_κ':>6} {'st_V':>6} | "
        f"{'cond_n':>6} {'cond_agr':>8} {'cond_κ':>6} {'cond_MCC':>8}"
    )
    print("-" * 125)
    for judge, result in judges.items():
        relevance = result["relevance"]
        stance = result["stance"]
        conditional = result["conditional_stance"]
        print(
            f"{judge:<16} | {relevance['n']:>5} "
            f"{format_metric(relevance['agreement']):>7} "
            f"{format_metric(relevance['cohen_kappa']):>6} "
            f"{format_metric(relevance['matthews_correlation']):>7} | "
            f"{stance['n']:>5} {format_metric(stance['agreement']):>7} "
            f"{format_metric(stance['cohen_kappa']):>6} "
            f"{format_metric(stance['cramers_v']):>6} | "
            f"{conditional['n']:>6} "
            f"{format_metric(conditional['agreement']):>8} "
            f"{format_metric(conditional['cohen_kappa']):>6} "
            f"{format_metric(conditional['matthews_correlation']):>8}"
        )

    panel = {
        "n": len(panel_relevance),
        "relevance_fleiss_kappa": fleiss_kappa(panel_relevance, REL_CATEGORIES),
        "relevance_unanimity": sum(len(set(labels)) == 1 for labels in panel_relevance)
        / len(panel_relevance),
        "stance_fleiss_kappa": fleiss_kappa(panel_stance, STANCE_CATEGORIES),
        "stance_unanimity": sum(len(set(labels)) == 1 for labels in panel_stance)
        / len(panel_stance),
        "majority_stance_ties": sum(not row["stance"] for row in majority_rows),
    }
    print("-" * 125)
    print(
        f"Human panel (n={panel['n']}): relevance Fleiss κ="
        f"{format_metric(panel['relevance_fleiss_kappa'])}, unanimity="
        f"{format_metric(panel['relevance_unanimity'])}; stance Fleiss κ="
        f"{format_metric(panel['stance_fleiss_kappa'])}, unanimity="
        f"{format_metric(panel['stance_unanimity'])}; "
        f"stance majority ties={panel['majority_stance_ties']}"
    )
    print()
    return {"judges": judges, "human_panel": panel}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare three human annotations directly with Gemini."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "human_results" / "agreement_vs_gemini.json",
        help="JSON output path",
    )
    args = parser.parse_args()

    gemini, humans, languages = load_all()
    results = {
        packet: analyze_scope((packet,), gemini, humans) for packet in PACKETS
    }
    for packet in PACKETS:
        results[packet]["majority_calibration_by_language"] = (
            majority_calibration_by_language(
                (packet,), gemini, humans, languages
            )
        )
    results["pooled_descriptive"] = analyze_scope(PACKETS, gemini, humans)
    results["pooled_descriptive"]["majority_calibration_by_language"] = (
        majority_calibration_by_language(
            PACKETS, gemini, humans, languages
        )
    )
    results["_notes"] = {
        "human_majority": "Per-item vote by the three humans.",
        "conditional_stance": (
            "Yes/no stance only where both Gemini and the human label relevance=true."
        ),
        "sampling": (
            "random_240 reflects natural retrieval prevalence; stratified_240 was "
            "stratified on Gemini labels. Pooled results are descriptive and should "
            "not be used as population estimates."
        ),
        "precision_recall_direction": (
            "Human-majority relevance is the reference label; Gemini relevance is "
            "the prediction. Random-packet precision/recall reflects natural "
            "retrieval prevalence; stratified values are design-conditional."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
