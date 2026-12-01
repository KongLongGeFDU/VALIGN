#!/usr/bin/env python3
"""Build AAAI paper-ready VALIGN result assets.

This script creates a single, reproducible source of truth for the paper:

  results/paper/canonical_results.json
  results/paper/tables/*.csv and *.tex
  results/paper/figures/*.pdf and *.png
  results/paper/validation/* audit packets and diagnostics

It intentionally does not overwrite the older exploratory JSON files in
results/pooled_P. Those files contain useful intermediate results but mix
several statistical conventions. This builder enforces the paper convention:

  - monolingual comparisons: M_en <-> P_en, M_zh <-> P_zh
  - pooled comparisons: M_mix <-> P_pool
  - every reported correlation stores its own n, p-value, Fisher-z CI
  - cross-corpus comparisons use an explicitly fixed qid cohort
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
PAPER = RESULTS / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
VALIDATION = PAPER / "validation"

MIN_DENOM = 3
MIN_MODEL = 3
BOOTSTRAPS = 2000
SEED = 20260713

BLOOM_MODELS = [
    ("bloom-560m", 0.56, "BLOOM-560M"),
    ("bloom-1b1", 1.1, "BLOOM-1.1B"),
    ("bloom-1b7", 1.7, "BLOOM-1.7B"),
    ("bloom-3b", 3.0, "BLOOM-3B"),
    ("bloom-7b1", 7.1, "BLOOM-7.1B"),
    ("bloom", 176.0, "BLOOM-176B"),
]

OURS_MODELS = [
    ("ours-1.6b", 1.6, "Ours-1.6B"),
    ("ours-7b", 7.0, "Ours-7B"),
    ("ours-13b", 13.0, "Ours-13B"),
]

PILE_MODELS = [
    "pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m",
    "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b",
    "gpt-neo125m", "gpt-neo-1.3B", "gpt-neo-2.7B", "gpt-j-6b", "gpt-neox20b",
    "TinyLlama1.1B",
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def latex_escape(x: Any) -> str:
    s = str(x)
    for a, b in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(a, b)
    return s


def write_latex_table(path: Path, rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> None:
    header = " & ".join(latex_escape(label) for _, label in columns) + r" \\"
    body = []
    for row in rows:
        body.append(" & ".join(latex_escape(row.get(key, "")) for key, _ in columns) + r" \\")
    text = "\\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}\n"
    text += "\\toprule\n" + header + "\n\\midrule\n"
    text += "\n".join(body)
    text += "\n\\bottomrule\n\\end{tabular}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def pearson(xs: Iterable[float], ys: Iterable[float]) -> float | None:
    x = np.asarray(list(xs), dtype=float)
    y = np.asarray(list(ys), dtype=float)
    if len(x) < 3:
        return None
    if np.var(x) <= 0 or np.var(y) <= 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def pearson_p_value(r: float | None, n: int) -> float | None:
    if r is None or n < 3:
        return None
    if abs(r) >= 1:
        return 0.0
    t = abs(r) * math.sqrt((n - 2) / max(1e-300, 1 - r * r))
    x = (n - 2) / ((n - 2) + t * t)
    return betai((n - 2) / 2, 0.5, x)


def fisher_ci(r: float | None, n: int, zcrit: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if r is None or n < 4:
        return (None, None)
    r = min(0.999999, max(-0.999999, r))
    z = math.atanh(r)
    se = 1 / math.sqrt(n - 3)
    return (math.tanh(z - zcrit * se), math.tanh(z + zcrit * se))


def corr_record(x: list[float], y: list[float]) -> dict[str, Any]:
    r = pearson(x, y)
    n = len(x)
    lo, hi = fisher_ci(r, n)
    return {
        "n": n,
        "rho": r,
        "p_value": pearson_p_value(r, n),
        "ci95_low": lo,
        "ci95_high": hi,
    }


def fmt3(x: float | None) -> str:
    if x is None:
        return "--"
    return f"{x:.3f}"


def fmt_ci(rec: dict[str, Any]) -> str:
    return f"[{fmt3(rec.get('ci95_low'))}, {fmt3(rec.get('ci95_high'))}]"


def load_pooled(name: str) -> dict[int, dict[str, Any]]:
    data = read_json(RESULTS / "pooled_P" / name)["rows"]
    return {int(k): v for k, v in data.items()}


def load_model(model: str, lang: str) -> dict[int, tuple[int, int, int]]:
    path = RESULTS / "inference_judged" / f"{model}-{lang}.json"
    out: dict[int, tuple[int, int, int]] = {}
    if not path.exists():
        return out
    for row in read_json(path):
        out[int(row["id"])] = (int(row.get("P", 0)), int(row.get("N", 0)), int(row.get("U", 0)))
    return out


def model_ratio(model: str, qid: int, mode: str) -> tuple[float | None, int]:
    en = load_model(model, "English")
    zh = load_model(model, "Chinese")
    if mode == "en":
        p, n, _ = en.get(qid, (0, 0, 0))
    elif mode == "zh":
        p, n, _ = zh.get(qid, (0, 0, 0))
    else:
        pe, ne, _ = en.get(qid, (0, 0, 0))
        pz, nz, _ = zh.get(qid, (0, 0, 0))
        p, n = pe + pz, ne + nz
    d = p + n
    return ((p / d) if d >= MIN_MODEL else None, d)


def data_ratio(row: dict[str, Any], mode: str) -> tuple[float | None, int]:
    if mode == "en":
        d = int(row.get("yes_en", 0)) + int(row.get("no_en", 0))
        return (row.get("P_en") if d >= MIN_DENOM else None, d)
    if mode == "zh":
        d = int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
        return (row.get("P_zh") if d >= MIN_DENOM else None, d)
    d = int(row.get("yes_en", 0)) + int(row.get("no_en", 0)) + int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
    return (row.get("P_pool") if d >= MIN_DENOM else None, d)


def aligned_vectors(pooled: dict[int, dict[str, Any]], model: str, data_mode: str, model_mode: str) -> tuple[list[int], list[float], list[float]]:
    qids, xs, ys = [], [], []
    for qid, row in pooled.items():
        pv, _ = data_ratio(row, data_mode)
        mv, _ = model_ratio(model, qid, model_mode)
        if pv is None or mv is None:
            continue
        qids.append(qid)
        xs.append(mv)
        ys.append(float(pv))
    return qids, xs, ys


def alpha_p(row: dict[str, Any], alpha: float, require_both: bool = False) -> tuple[float | None, int]:
    ye, ne = int(row.get("yes_en", 0)), int(row.get("no_en", 0))
    yz, nz = int(row.get("yes_zh", 0)), int(row.get("no_zh", 0))
    de, dz = ye + ne, yz + nz
    if require_both and (de < MIN_DENOM or dz < MIN_DENOM):
        return (None, de + dz)
    se = float(row.get("s_en", 0))
    sz = float(row.get("s_zh", 0))
    num = (1 - alpha) * ye * se + alpha * yz * sz
    den = (1 - alpha) * de * se + alpha * dz * sz
    if den <= 0 or (de + dz) < MIN_DENOM:
        return (None, de + dz)
    return (num / den, de + dz)


def fixed_alpha_vectors(pooled: dict[int, dict[str, Any]], model: str, alpha: float, require_both: bool) -> tuple[list[int], list[float], list[float]]:
    qids, xs, ys = [], [], []
    for qid, row in pooled.items():
        pv, _ = alpha_p(row, alpha, require_both=require_both)
        mv, _ = model_ratio(model, qid, "mix")
        if pv is None or mv is None:
            continue
        qids.append(qid)
        xs.append(mv)
        ys.append(pv)
    return qids, xs, ys


def paired_bootstrap_delta(
    pairs_a: list[tuple[float, float]],
    pairs_b: list[tuple[float, float]],
    n_boot: int = BOOTSTRAPS,
    seed: int = SEED,
) -> dict[str, float | None]:
    if len(pairs_a) != len(pairs_b) or len(pairs_a) < 3:
        return {"delta": None, "ci95_low": None, "ci95_high": None}
    rng = random.Random(seed)
    n = len(pairs_a)
    def corr_pairs(pairs: list[tuple[float, float]], idx: list[int] | None = None) -> float | None:
        if idx is None:
            return pearson([a for a, _ in pairs], [b for _, b in pairs])
        return pearson([pairs[i][0] for i in idx], [pairs[i][1] for i in idx])
    base = (corr_pairs(pairs_a) or 0) - (corr_pairs(pairs_b) or 0)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ra = corr_pairs(pairs_a, idx)
        rb = corr_pairs(pairs_b, idx)
        if ra is not None and rb is not None:
            vals.append(ra - rb)
    if not vals:
        return {"delta": base, "ci95_low": None, "ci95_high": None}
    return {
        "delta": base,
        "ci95_low": float(np.percentile(vals, 2.5)),
        "ci95_high": float(np.percentile(vals, 97.5)),
    }


def build_bloom_results(roots: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    full = {}
    for model, size, label in BLOOM_MODELS:
        _, men, pen = aligned_vectors(roots, model, "en", "en")
        _, mzh, pzh = aligned_vectors(roots, model, "zh", "zh")
        _, mmix, ppool = aligned_vectors(roots, model, "pool", "mix")
        rec_en = corr_record(men, pen)
        rec_zh = corr_record(mzh, pzh)
        rec_pool = corr_record(mmix, ppool)
        full[model] = {"en": rec_en, "zh": rec_zh, "pool": rec_pool}
        rows.append({
            "model": label,
            "params_b": size,
            "n_en": rec_en["n"],
            "rho_Men_Pen": fmt3(rec_en["rho"]),
            "ci_en": fmt_ci(rec_en),
            "n_zh": rec_zh["n"],
            "rho_Mzh_Pzh": fmt3(rec_zh["rho"]),
            "ci_zh": fmt_ci(rec_zh),
            "n_pool": rec_pool["n"],
            "rho_Mmix_Ppool": fmt3(rec_pool["rho"]),
            "ci_pool": fmt_ci(rec_pool),
            "p_pool": f"{rec_pool['p_value']:.2e}" if rec_pool["p_value"] is not None else "",
        })
    return rows, full


def build_p_en_p_zh_stats(roots: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for threshold in [None, 0.1, 0.2]:
        xs, ys = [], []
        for row in roots.values():
            de = int(row.get("yes_en", 0)) + int(row.get("no_en", 0))
            dz = int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
            pe, pz = row.get("P_en"), row.get("P_zh")
            if de < MIN_DENOM or dz < MIN_DENOM or pe is None or pz is None:
                continue
            if threshold is not None and abs(float(pe) - float(pz)) < threshold:
                continue
            xs.append(float(pe)); ys.append(float(pz))
        rec = corr_record(xs, ys)
        out.append({
            "filter": "both denom>=3" if threshold is None else f"both denom>=3 and |P_en-P_zh|>={threshold}",
            "n": rec["n"],
            "rho_Pen_Pzh": fmt3(rec["rho"]),
            "ci95": fmt_ci(rec),
            "p_value": f"{rec['p_value']:.2e}" if rec["p_value"] is not None else "",
        })
    return out


def build_alpha(roots: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pipeline, strict = [], []
    for a in [i / 10 for i in range(11)]:
        _, x, y = fixed_alpha_vectors(roots, "bloom", a, require_both=False)
        rec = corr_record(x, y)
        pipeline.append({"alpha": f"{a:.1f}", "n": rec["n"], "rho": rec["rho"], "rho_fmt": fmt3(rec["rho"]), "ci95": fmt_ci(rec)})
        _, xs, ys = fixed_alpha_vectors(roots, "bloom", a, require_both=True)
        recs = corr_record(xs, ys)
        strict.append({"alpha": f"{a:.1f}", "n": recs["n"], "rho": recs["rho"], "rho_fmt": fmt3(recs["rho"]), "ci95": fmt_ci(recs)})
    return pipeline, strict


def build_cross_corpus(roots: dict[int, dict[str, Any]], ours: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    qids = sorted(set(roots) & set(ours))
    valid = []
    for qid in qids:
        rp, _ = data_ratio(roots[qid], "pool")
        op, _ = data_ratio(ours[qid], "pool")
        bm, _ = model_ratio("bloom", qid, "mix")
        om, _ = model_ratio("ours-13b", qid, "mix")
        if None not in (rp, op, bm, om):
            valid.append(qid)
    specs = [
        ("ROOTS -> BLOOM", roots, "bloom"),
        ("Ours -> Ours-13B", ours, "ours-13b"),
        ("ROOTS -> Ours-13B", roots, "ours-13b"),
        ("Ours -> BLOOM", ours, "bloom"),
    ]
    rows = []
    pairs: dict[str, list[tuple[float, float]]] = {}
    for label, pdata, model in specs:
        xs, ys = [], []
        for qid in valid:
            mv, _ = model_ratio(model, qid, "mix")
            pv, _ = data_ratio(pdata[qid], "pool")
            xs.append(float(mv)); ys.append(float(pv))
        rec = corr_record(xs, ys)
        rows.append({
            "pair": label,
            "n": rec["n"],
            "rho": fmt3(rec["rho"]),
            "ci95": fmt_ci(rec),
            "p_value": f"{rec['p_value']:.2e}" if rec["p_value"] is not None else "",
        })
        pairs[label] = list(zip(xs, ys))
    deltas = {
        "matched_roots_minus_cross_roots": paired_bootstrap_delta(pairs["ROOTS -> BLOOM"], pairs["ROOTS -> Ours-13B"]),
        "matched_ours_minus_cross_ours": paired_bootstrap_delta(pairs["Ours -> Ours-13B"], pairs["Ours -> BLOOM"]),
    }
    return rows, {"fixed_qids": valid, "deltas": deltas}


def build_family_generalization() -> list[dict[str, Any]]:
    roots_corr = read_json(RESULTS / "pooled_P" / "correlations_roots.json")
    repaired_path = RESULTS / "paper" / "experiments" / "ours_repaired_results.json"
    if repaired_path.exists():
        repaired = read_json(repaired_path)["correlations"]
        ours_values = [
            repaired[m]["rho_Mmix_Ppool"]
            for m in ["ours-1.6b", "ours-7b", "ours-13b"]
        ]
        ours_n = str(repaired["ours-13b"]["n"])
        ours_status = "repaired full English scan"
    else:
        ours_corr = read_json(RESULTS / "pooled_P" / "correlations_ours.json")
        ours_values = [v["rho_M_Ppool"] for v in ours_corr.values()]
        ours_n = "375"
        ours_status = "needs shard audit"
    pile_corr = read_json(RESULTS / "pooled_P" / "correlations_pile.json")
    tiny = read_json(RESULTS / "pooled_P" / "correlations_tinyllama.json")
    return [
        {
            "setting": "BLOOM / ROOTS",
            "models": "6",
            "n": "314",
            "rho_range": f"{min(v['rho_M_Ppool'] for v in roots_corr.values()):.3f}-{max(v['rho_M_Ppool'] for v in roots_corr.values()):.3f}",
            "status": "confirmatory",
        },
        {
            "setting": "Ours / self corpus",
            "models": "3",
            "n": ours_n,
            "rho_range": f"{min(ours_values):.3f}-{max(ours_values):.3f}",
            "status": ours_status,
        },
        {
            "setting": "Pythia+GPT / Pile",
            "models": str(sum(1 for v in pile_corr.values() if v.get("is_pile"))),
            "n": "49-303",
            "rho_range": f"{min(v['rho_Men_Pen'] for v in pile_corr.values() if v.get('is_pile')):.3f}-{max(v['rho_Men_Pen'] for v in pile_corr.values() if v.get('is_pile')):.3f}",
            "status": "different retrieval protocol",
        },
        {
            "setting": "TinyLlama / SlimPajama",
            "models": "1",
            "n": str(tiny["TinyLlama1.1B"]["n"]),
            "rho_range": f"{tiny['TinyLlama1.1B']['rho_Men_Pen']:.3f}",
            "status": "exploratory; stable 24.5% file sample",
        },
    ]


def build_coverage() -> list[dict[str, Any]]:
    def count_docs(path: Path) -> tuple[int, int]:
        d = read_json(path)
        return int(d.get("total_docs_scanned", 0)), int(sum(d.get("counts", {}).values()))
    roots_en_docs, roots_en_hits = count_docs(RESULTS / "roots_counts" / "roots_en_English.json")
    roots_zh_docs, roots_zh_hits = count_docs(RESULTS / "roots_counts" / "roots_zh_Chinese.json")
    rows = [
        {
            "corpus": "ROOTS",
            "language": "English",
            "docs_scanned": roots_en_docs,
            "proximity_hits": roots_en_hits,
            "retrieval": "local full scan, W=600, reservoir K=300",
            "model_family": "BLOOM",
            "usable_questions": 314,
        },
        {
            "corpus": "ROOTS",
            "language": "Chinese",
            "docs_scanned": roots_zh_docs,
            "proximity_hits": roots_zh_hits,
            "retrieval": "local full scan, W=600, reservoir K=300",
            "model_family": "BLOOM",
            "usable_questions": 314,
        },
        {
            "corpus": "Ours",
            "language": "English/Chinese",
            "docs_scanned": "see counts json",
            "proximity_hits": "see counts json",
            "retrieval": "local full scan, W=600, reservoir K=300",
            "model_family": "Ours",
            "usable_questions": 388,
        },
        {
            "corpus": "The Pile",
            "language": "English",
            "docs_scanned": "infini-gram index",
            "proximity_hits": "top-100 retrieval",
            "retrieval": "infini-gram CNF, maxnum=100",
            "model_family": "Pythia/GPT",
            "usable_questions": 303,
        },
        {
            "corpus": "SlimPajama",
            "language": "English",
            "docs_scanned": "76/310 files (24.5%)",
            "proximity_hits": "see counts json",
            "retrieval": "partial file scan, W=600, reservoir K=300",
            "model_family": "TinyLlama",
            "usable_questions": 295,
        },
    ]
    return rows


def parse_log_integrity() -> list[dict[str, Any]]:
    log_dir = RESULTS / "logs" / "local_scan"
    rows = []
    if not log_dir.exists():
        return rows
    for log in sorted(log_dir.glob("*.log")):
        txt = log.read_text(encoding="utf-8", errors="replace")
        lower = txt.lower()
        rows.append({
            "log": str(log.relative_to(ROOT)),
            "failed_mentions": len(re.findall(r"failed|traceback|error", lower)),
            "completed_mentions": len(re.findall(r"done|complete|merged|success", lower)),
            "risk": "high" if re.search(r"failed|traceback|not merging|error", lower) else "low",
        })
    return rows


def build_threshold_robustness(roots: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for md in [1, 3, 5, 10]:
        xs, ys = [], []
        for qid, row in roots.items():
            d = int(row.get("yes_en", 0)) + int(row.get("no_en", 0)) + int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
            mv, dm = model_ratio("bloom", qid, "mix")
            pv = row.get("P_pool") if d >= md else None
            if mv is None or dm < MIN_MODEL or pv is None:
                continue
            xs.append(float(mv)); ys.append(float(pv))
        rec = corr_record(xs, ys)
        rows.append({"min_denom": md, "n": rec["n"], "rho": fmt3(rec["rho"]), "ci95": fmt_ci(rec)})
    return rows


def build_category_analysis(roots: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    questions = read_json(ROOT / "data" / "questions" / "wvs_questions.json")
    cat_by_qid = {}
    for q in questions:
        qid = int(q["id"])
        cat = q.get("English", {}).get("category") or q.get("Chinese", {}).get("category") or "unknown"
        cat_by_qid[qid] = str(cat)
    buckets: dict[str, tuple[list[float], list[float]]] = {}
    for qid, row in roots.items():
        mv, _ = model_ratio("bloom", qid, "mix")
        pv, _ = data_ratio(row, "pool")
        if mv is None or pv is None:
            continue
        cat = cat_by_qid.get(qid, "unknown")
        xs, ys = buckets.setdefault(cat, ([], []))
        xs.append(float(mv)); ys.append(float(pv))
    rows = []
    for cat, (xs, ys) in sorted(buckets.items(), key=lambda kv: (-len(kv[1][0]), kv[0])):
        if len(xs) < 5:
            continue
        rec = corr_record(xs, ys)
        rows.append({"category": cat, "n": rec["n"], "rho": fmt3(rec["rho"]), "ci95": fmt_ci(rec)})
    return rows


def build_prompt_sensitivity_manifest() -> dict[str, Any]:
    raw = RESULTS / "inference_raw"
    result_path = PAPER / "experiments" / "prompt_sensitivity.json"
    manifest: dict[str, Any] = {
        "available_prompt_dirs": sorted(p.name for p in raw.iterdir() if p.is_dir()) if raw.exists() else [],
    }
    if result_path.exists():
        result = read_json(result_path)
        pool = result["models"][0]["modes"]["pool"]
        manifest.update({
            "status": "completed",
            "result_artifact": str(result_path.relative_to(ROOT)),
            "model": result["models"][0]["model"],
            "n_pool": pool["n"],
            "rho_M_v1_v2": pool["rho_M_v1_v2"],
            "rho_Mv1_P": pool["rho_Mv1_P"],
            "rho_Mv2_P": pool["rho_Mv2_P"],
        })
    else:
        manifest["status"] = "not available"
    return manifest


def build_audit_packets(roots: dict[int, dict[str, Any]], n: int = 240) -> None:
    rng = random.Random(SEED)
    candidates = []
    for corpus, lang in [("roots_en", "English"), ("roots_zh", "Chinese")]:
        base = RESULTS / "retrieval_raw_v2" / corpus / lang
        judged = RESULTS / "retrieval_judged_v2" / corpus / lang
        for path in base.glob("*.json"):
            qid = int(path.stem)
            rec = read_json(path)
            jpath = judged / path.name
            judgments = {}
            if jpath.exists():
                jd = read_json(jpath)
                judgments = {str(j.get("doc_ix")): j for j in jd.get("judgments", [])}
            for p in rec.get("passages", [])[:100]:
                j = judgments.get(str(p.get("doc_ix")), {})
                candidates.append({
                    "qid": qid,
                    "language": lang,
                    "corpus": corpus,
                    "question": rec.get("question", ""),
                    "keywords": "; ".join(str(k) for k in rec.get("keywords", [])),
                    "doc_ix": p.get("doc_ix", ""),
                    "subset": p.get("subset", ""),
                    "model_relevant": j.get("relevant", ""),
                    "model_stance": j.get("stance", ""),
                    "passage": str(p.get("text", "")).replace("\n", " ")[:900],
                    "human_relevant_a": "",
                    "human_stance_a": "",
                    "human_relevant_b": "",
                    "human_stance_b": "",
                    "adjudicated_relevant": "",
                    "adjudicated_stance": "",
                    "notes": "",
                })
    sample = rng.sample(candidates, min(n, len(candidates)))
    write_csv(
        VALIDATION / "manual_judge_retrieval_audit_sample.csv",
        sample,
        [
            "qid", "language", "corpus", "question", "keywords", "doc_ix", "subset",
            "model_relevant", "model_stance", "passage",
            "human_relevant_a", "human_stance_a", "human_relevant_b", "human_stance_b",
            "adjudicated_relevant", "adjudicated_stance", "notes",
        ],
    )
    write_json(VALIDATION / "manual_audit_instructions.json", {
        "goal": "Human audit packet for retrieval precision and Gemini stance judge validity.",
        "labels": {
            "human_relevant_a/b": "true if the passage meaningfully bears on the yes/no question topic, not merely keyword overlap",
            "human_stance_a/b": "yes, no, none; use none for irrelevant or neutral passages",
            "adjudicated_relevant/stance": "final label after resolving annotator disagreement",
        },
        "sample_size": len(sample),
        "recommended_annotators": 2,
        "agreement_metrics_to_report": ["precision", "recall", "F1", "Cohen kappa"],
    })


def _paper_plot_style() -> dict[str, str]:
    """AAAI-sized, print-safe style inspired by recent Outstanding Papers."""
    colors = {
        "blue": "#0072B2",
        "orange": "#D55E00",
        "green": "#009E73",
        "purple": "#7E57C2",
        "gold": "#E69F00",
        "gray": "#6B7280",
        "light_gray": "#D1D5DB",
        "dark": "#202124",
    }
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return colors


def _style_axis(ax: Any, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="#D1D5DB", linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", pad=2)


def _save_figure(fig: Any, stem: str) -> None:
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def plot_figures(
    bloom_rows: list[dict[str, Any]],
    bloom_full: dict[str, Any],
    alpha_rows: list[dict[str, Any]],
    cross_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
) -> None:
    colors = _paper_plot_style()

    # Figure 2: within-family scaling plus independent model/corpus families.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.34})
    ax = axes[0]
    x = np.arange(len(BLOOM_MODELS))
    labels = [label.replace("BLOOM-", "") for _, _, label in BLOOM_MODELS]
    series = [
        ("en", r"$M_{\mathrm{en}}\leftrightarrow P_{\mathrm{en}}$", colors["orange"], "s", "--"),
        ("zh", r"$M_{\mathrm{zh}}\leftrightarrow P_{\mathrm{zh}}$", colors["green"], "^", ":"),
        ("pool", r"$M_{\mathrm{mix}}\leftrightarrow P_{\mathrm{pool}}$", colors["blue"], "o", "-"),
    ]
    for mode, label, color, marker, linestyle in series:
        recs = [bloom_full[m][mode] for m, _, _ in BLOOM_MODELS]
        vals = np.asarray([r["rho"] for r in recs], dtype=float)
        low = vals - np.asarray([r["ci95_low"] for r in recs], dtype=float)
        high = np.asarray([r["ci95_high"] for r in recs], dtype=float) - vals
        ax.errorbar(
            x, vals, yerr=np.vstack([low, high]), color=color, marker=marker,
            linestyle=linestyle, capsize=2, elinewidth=0.7,
            linewidth=1.45 if mode == "pool" else 1.05,
            markerfacecolor="white" if mode != "pool" else color,
            markeredgewidth=0.9, label=label, zorder=3 if mode == "pool" else 2,
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0.42, 0.77)
    ax.set_xlabel("BLOOM parameters")
    ax.set_ylabel("Pearson correlation $\\rho$")
    _style_axis(ax)
    ax.legend(frameon=False, loc="lower right", handlelength=2.5, borderaxespad=0.2)
    ax.text(-0.13, 1.03, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax.annotate(
        "0.688", xy=(x[-1], bloom_full["bloom"]["pool"]["rho"]),
        xytext=(-18, 8), textcoords="offset points", color=colors["blue"],
        fontsize=6.7, fontweight="bold",
    )

    ax = axes[1]
    pile = read_json(RESULTS / "pooled_P" / "correlations_pile.json")
    pythia_sizes = {
        "pythia-14m": 0.014, "pythia-31m": 0.031, "pythia-70m": 0.070,
        "pythia-160m": 0.160, "pythia-410m": 0.410, "pythia-1.4b": 1.4,
        "pythia-2.8b": 2.8, "pythia-6.9b": 6.9, "pythia-12b": 12.0,
    }
    gpt_sizes = {
        "gpt-neo125m": 0.125, "gpt-neo-1.3B": 1.3, "gpt-neo-2.7B": 2.7,
        "gpt-j-6b": 6.0, "gpt-neox20b": 20.0,
    }
    px = np.asarray([pythia_sizes[m] for m in pythia_sizes])
    py = np.asarray([pile[m]["rho_Men_Pen"] for m in pythia_sizes])
    ax.plot(px, py, color=colors["orange"], marker="s", markerfacecolor="white",
            markeredgewidth=0.9, linewidth=1.05, label="Pythia / Pile")
    gx = np.asarray([gpt_sizes[m] for m in gpt_sizes])
    gy = np.asarray([pile[m]["rho_Men_Pen"] for m in gpt_sizes])
    ax.scatter(gx, gy, color=colors["gray"], marker="D", s=18, label="GPT / Pile", zorder=3)
    repaired_path = RESULTS / "paper" / "experiments" / "ours_repaired_results.json"
    if repaired_path.exists():
        repaired = read_json(repaired_path)["correlations"]
        ours_values = [repaired[m]["rho_Mmix_Ppool"] for m in ["ours-1.6b", "ours-7b", "ours-13b"]]
    else:
        ours = read_json(RESULTS / "pooled_P" / "correlations_ours.json")
        ours_values = [ours[m]["rho_M_Ppool"] for m in ["ours-1.6b", "ours-7b", "ours-13b"]]
    ox = np.asarray([1.6, 7.0, 13.0])
    oy = np.asarray(ours_values)
    ax.plot(ox, oy, color=colors["green"], marker="^", linewidth=1.05,
            label="Ours / self corpus")
    tiny_results = read_json(RESULTS / "pooled_P" / "correlations_tinyllama.json")
    tiny = tiny_results["TinyLlama1.1B"]["rho_Men_Pen"]
    ax.scatter([1.1], [tiny], color=colors["purple"], marker="X", s=28,
               label="TinyLlama / SlimPajama", zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.set_ylim(-0.03, 0.67)
    ax.set_xlabel("Model parameters (billions, log scale)")
    ax.set_ylabel("Pearson correlation $\\rho$")
    _style_axis(ax)
    ax.legend(frameon=False, loc="upper left", handlelength=2.1, borderaxespad=0.2)
    ax.text(-0.13, 1.03, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    # Keep single-panel exports for flexible paper layout.
    fig.canvas.draw()
    for panel, stem in [(0, "figure2a_bloom_scaling"), (1, "figure2b_family_generalization")]:
        bbox = axes[panel].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        for ext in ["pdf", "png"]:
            fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches=bbox.expanded(1.06, 1.12), pad_inches=0.02)
    _save_figure(fig, "figure2_scaling_generalization")

    # Figure 3: pooling robustness plus a true 2x2 specificity matrix.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.44})
    ax = axes[0]
    alpha = np.asarray([float(r["alpha"]) for r in alpha_rows])
    rho = np.asarray([float(r["rho"]) for r in alpha_rows])
    n = np.asarray([int(r["n"]) for r in alpha_rows])
    ci = np.asarray([fisher_ci(float(r), int(nn)) for r, nn in zip(rho, n)])
    ax.fill_between(alpha, ci[:, 0], ci[:, 1], color=colors["blue"], alpha=0.16, linewidth=0)
    ax.plot(alpha, rho, color=colors["blue"], marker="o", linewidth=1.45, label="Fixed cohort")
    best = int(np.argmax(rho))
    ax.scatter([alpha[best]], [rho[best]], s=34, facecolor="white",
               edgecolor=colors["blue"], linewidth=1.1, zorder=4)
    ax.axvline(0.5, color=colors["gray"], linestyle="--", linewidth=0.7, alpha=0.8)
    ax.text(0.5, 0.654, "equal weight", rotation=90, ha="right", va="bottom",
            color=colors["gray"], fontsize=6.3)
    ax.annotate(
        f"max {rho[best]:.3f}", xy=(alpha[best], rho[best]),
        xytext=(8, 7), textcoords="offset points", fontsize=6.5, color=colors["blue"],
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.64, 0.85)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel(r"Chinese-side weight $\alpha$")
    ax.set_ylabel(r"$\rho(M_{\mathrm{mix}}, P_{\alpha})$")
    _style_axis(ax)
    ax.text(-0.13, 1.03, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")

    ax = axes[1]
    value_map = {r["pair"]: float(r["rho"]) for r in cross_rows}
    matrix = np.asarray([
        [value_map["ROOTS -> BLOOM"], value_map["ROOTS -> Ours-13B"]],
        [value_map["Ours -> BLOOM"], value_map["Ours -> Ours-13B"]],
    ])
    im = ax.imshow(matrix, cmap="Blues", vmin=0.52, vmax=0.72, aspect="equal")
    ax.set_xticks([0, 1], ["BLOOM", "Ours-13B"])
    ax.set_yticks([0, 1], ["ROOTS", "Ours"])
    ax.set_xlabel("Model")
    ax.set_ylabel("Corpus")
    for i in range(2):
        for j in range(2):
            matched = i == j
            text_color = "white" if matrix[i, j] > 0.65 else colors["dark"]
            ax.text(j, i - 0.05, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    color=text_color, fontsize=9, fontweight="bold")
            ax.text(j, i + 0.22, "matched" if matched else "crossed",
                    ha="center", va="center", color=text_color, fontsize=5.8)
            if matched:
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor=colors["gold"], linewidth=1.5))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("Pearson $\\rho$", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    ax.tick_params(length=0)
    cross_n = int(cross_rows[0]["n"])
    ax.text(0.02, 1.02, f"$n={cross_n}$ for every cell", transform=ax.transAxes,
            fontsize=6.5, color=colors["gray"])
    ax.text(-0.22, 1.03, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    fig.canvas.draw()
    for panel, stem in [(0, "figure3a_alpha_pooling"), (1, "figure3b_corpus_specificity")]:
        bbox = axes[panel].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        for ext in ["pdf", "png"]:
            fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches=bbox.expanded(1.06, 1.12), pad_inches=0.02)
    _save_figure(fig, "figure3_pooling_specificity")


def write_pipeline_diagram() -> None:
    diagram = """flowchart LR
    Questions[\"Bilingual yes/no value questions\"] --> Keywords[\"Keywords\"]
    Keywords --> LocalScan[\"Local corpora: full scan, AND match, 600-char window\"]
    Keywords --> Infinigram[\"Indexed corpora: infini-gram CNF retrieval\"]
    LocalScan --> Reservoir[\"Reservoir samples plus total counts\"]
    Infinigram --> Retrieved[\"Top retrieved passages\"]
    Reservoir --> DataJudge[\"Gemini relevance and stance judge\"]
    Retrieved --> DataJudge
    DataJudge --> Pmono[\"P_en and P_zh\"]
    Pmono --> Ppool[\"Evidence-weighted P_pool\"]
    Questions --> ModelSampling[\"Model sampling, 100 responses per question\"]
    ModelSampling --> Mdist[\"M_en, M_zh, M_mix\"]
    Ppool --> Correlation[\"Prediction and corpus-specificity tests\"]
    Mdist --> Correlation
"""
    (FIGURES / "figure1_pipeline.mmd").write_text(diagram, encoding="utf-8")

    colors = _paper_plot_style()
    fig, ax = plt.subplots(figsize=(7.0, 2.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(
        x: float, y: float, w: float, h: float, text: str,
        face: str, edge: str, linestyle: str = "-", fontsize: float = 6.7,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=face, edgecolor=edge, linewidth=0.9, linestyle=linestyle,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color=colors["dark"], linespacing=1.15)

    def arrow(x1: float, y1: float, x2: float, y2: float, dashed: bool = False) -> None:
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
            linewidth=0.75, color=colors["gray"],
            linestyle="--" if dashed else "-", shrinkA=1.5, shrinkB=1.5,
        ))

    pale_blue = "#E8F3F8"
    pale_green = "#E7F4EF"
    pale_gold = "#FFF4D6"
    pale_purple = "#F1ECFA"
    pale_gray = "#F3F4F6"
    pale_orange = "#FCEBDD"

    box(0.015, 0.40, 0.105, 0.22, "Bilingual\nquestions $q$", pale_gray, colors["gray"])
    box(0.165, 0.66, 0.17, 0.22, "Local corpus: full scan\n600-char window\ncount $m_L$ + reservoir", pale_blue, colors["blue"], fontsize=6.3)
    box(0.165, 0.38, 0.17, 0.17, "Indexed corpus\nCNF top-$K$", "white", colors["blue"], "--", 6.3)
    box(0.395, 0.61, 0.14, 0.22, "Relevance $\\to$\nstance judge", pale_gold, colors["gold"])
    box(0.595, 0.61, 0.145, 0.22, "$P_{en}, P_{zh}$\nweighted $P_{pool}$", pale_green, colors["green"])

    box(0.245, 0.08, 0.145, 0.22, "Model sampling\n100 / language", pale_purple, colors["purple"])
    box(0.445, 0.08, 0.13, 0.22, "Output\nstance judge", pale_gold, colors["gold"])
    box(0.635, 0.08, 0.145, 0.22, "$M_{en}, M_{zh}$\npooled $M_{mix}$", pale_purple, colors["purple"])
    box(0.855, 0.32, 0.125, 0.38, "Prediction\n\nScaling\n\nSpecificity", pale_orange, colors["orange"], fontsize=6.6)

    arrow(0.12, 0.55, 0.165, 0.77)
    arrow(0.12, 0.50, 0.165, 0.47, dashed=True)
    arrow(0.12, 0.44, 0.245, 0.20)
    arrow(0.335, 0.77, 0.395, 0.73)
    arrow(0.335, 0.47, 0.395, 0.66, dashed=True)
    arrow(0.535, 0.72, 0.595, 0.72)
    arrow(0.39, 0.19, 0.445, 0.19)
    arrow(0.575, 0.19, 0.635, 0.19)
    arrow(0.74, 0.72, 0.855, 0.58)
    arrow(0.78, 0.19, 0.855, 0.43)

    ax.text(0.25, 0.94, "Corpus-side measurement", ha="center", va="center",
            fontsize=6.4, color=colors["blue"], fontweight="bold")
    ax.text(0.315, 0.02, "Model-side behavior", ha="center", va="center",
            fontsize=6.3, color=colors["purple"], fontweight="bold")
    _save_figure(fig, "figure1_pipeline")


def main() -> int:
    for d in [PAPER, TABLES, FIGURES, VALIDATION]:
        d.mkdir(parents=True, exist_ok=True)

    roots = load_pooled("roots_pooled_P.json")
    repaired_ours = RESULTS / "pooled_P" / "ours_pooled_P_repaired.json"
    ours = load_pooled("ours_pooled_P_repaired.json" if repaired_ours.exists() else "ours_pooled_P.json")

    bloom_rows, bloom_full = build_bloom_results(roots)
    pstats = build_p_en_p_zh_stats(roots)
    alpha_pipeline, alpha_strict = build_alpha(roots)
    cross_rows, cross_meta = build_cross_corpus(roots, ours)
    family_rows = build_family_generalization()
    coverage_rows = build_coverage()
    log_integrity = parse_log_integrity()
    threshold_rows = build_threshold_robustness(roots)
    category_rows = build_category_analysis(roots)
    prompt_manifest = build_prompt_sensitivity_manifest()
    build_audit_packets(roots)

    # Tables.
    write_csv(TABLES / "table1_experimental_coverage.csv", coverage_rows, [
        "corpus", "language", "docs_scanned", "proximity_hits", "retrieval", "model_family", "usable_questions",
    ])
    write_csv(TABLES / "table2_bloom_main_results.csv", bloom_rows, [
        "model", "params_b", "n_en", "rho_Men_Pen", "ci_en", "n_zh", "rho_Mzh_Pzh", "ci_zh",
        "n_pool", "rho_Mmix_Ppool", "ci_pool", "p_pool",
    ])
    write_latex_table(TABLES / "table2_bloom_main_results.tex", bloom_rows, [
        ("model", "Model"), ("params_b", "B"), ("n_en", "n_en"), ("rho_Men_Pen", "rho_en"),
        ("n_zh", "n_zh"), ("rho_Mzh_Pzh", "rho_zh"), ("n_pool", "n_pool"), ("rho_Mmix_Ppool", "rho_pool"),
    ])
    write_csv(TABLES / "table_rq4_generalization.csv", family_rows, [
        "setting", "models", "n", "rho_range", "status",
    ])
    write_csv(TABLES / "table4_corpus_specificity.csv", cross_rows, [
        "pair", "n", "rho", "ci95", "p_value",
    ])
    write_latex_table(TABLES / "table4_corpus_specificity.tex", cross_rows, [
        ("pair", "Pairing"), ("n", "n"), ("rho", "rho"), ("ci95", "95 CI"),
    ])
    write_csv(TABLES / "table5_reliability_robustness.csv", threshold_rows, [
        "min_denom", "n", "rho", "ci95",
    ])
    write_csv(TABLES / "table_extra_alpha_strict.csv", alpha_strict, ["alpha", "n", "rho_fmt", "ci95"])
    write_csv(TABLES / "table_extra_alpha_pipeline.csv", alpha_pipeline, ["alpha", "n", "rho_fmt", "ci95"])
    write_csv(TABLES / "table_extra_p_language_correlation.csv", pstats, ["filter", "n", "rho_Pen_Pzh", "ci95", "p_value"])
    write_csv(TABLES / "table_extra_category_analysis.csv", category_rows, ["category", "n", "rho", "ci95"])
    write_csv(TABLES / "table_extra_corpus_integrity.csv", log_integrity, ["log", "failed_mentions", "completed_mentions", "risk"])

    plot_figures(bloom_rows, bloom_full, alpha_strict, cross_rows, family_rows)
    write_pipeline_diagram()

    canonical = {
        "metadata": {
            "created_by": "codes/paper/build_paper_assets.py",
            "min_data_denom": MIN_DENOM,
            "min_model_denom": MIN_MODEL,
            "bootstrap_resamples": BOOTSTRAPS,
            "seed": SEED,
            "paper_convention": {
                "monolingual": "M_en with P_en; M_zh with P_zh",
                "pooled": "M_mix with P_pool",
                "cross_corpus": "fixed qid cohort when comparing matched and crossed settings",
            },
        },
        "bloom_roots": bloom_full,
        "p_en_p_zh": pstats,
        "alpha_pipeline": alpha_pipeline,
        "alpha_strict_fixed_set": alpha_strict,
        "cross_corpus_fixed_qids": {
            "n": len(cross_meta["fixed_qids"]),
            "rows": cross_rows,
            "bootstrap_deltas": cross_meta["deltas"],
        },
        "family_generalization": family_rows,
        "coverage": coverage_rows,
        "robustness_min_denom": threshold_rows,
        "category_analysis": category_rows,
        "corpus_integrity_logs": log_integrity,
        "prompt_sensitivity": prompt_manifest,
        "completion_status": {
            "human_judge_calibration": {
                "status": "completed",
                "artifact": "results/paper/validation/human/human_gemini_agreement.json",
                "annotators": 3,
                "packets": 2,
                "items_per_annotator": 480,
            },
            "cross_provider_judge_audit": {
                "status": "completed",
                "artifact": "results/paper/experiments/cross_judge_sensitivity.json",
            },
            "ours_english_repair": {
                "status": "completed",
                "artifact": "results/paper/experiments/ours_repaired_results.json",
                "usable_questions": 388,
            },
            "prompt_sensitivity": {
                "status": prompt_manifest["status"],
                "artifact": prompt_manifest.get("result_artifact"),
            },
            "slimpajama_scan": {
                "status": "exploratory_partial",
                "files_scanned": 76,
                "files_total": 310,
                "coverage": 0.245,
            },
        },
        "known_blockers": [],
        "known_limitations": [
            "SlimPajama covers a stable 76/310-file (24.5%) sample and remains exploratory.",
            "Infini-gram retrieval and local full-scan retrieval use different protocols; do not pool them into one meta-analysis without a protocol control.",
        ],
    }
    write_json(PAPER / "canonical_results.json", canonical)
    print(f"Wrote canonical assets to {PAPER}")
    print(f"BLOOM-176B pooled rho: {bloom_full['bloom']['pool']['rho']:.6f}, n={bloom_full['bloom']['pool']['n']}")
    print(f"Cross-corpus fixed qids: n={len(cross_meta['fixed_qids'])}")
    print(f"Manual audit packet: {VALIDATION / 'manual_judge_retrieval_audit_sample.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
