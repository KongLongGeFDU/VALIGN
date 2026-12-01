#!/usr/bin/env python3
"""
Pile 英文单语相关分析：ρ(M_en, P_en)。

数据侧: Pile 英文 P (pooled_P/pile_P.json, 来自 compute_pile_P.py)
模型侧: inference_judged/{model}-English.json  每项 {id, P(yes计数), N(no计数), U}
        M_en(q) = P / (P + N)

The Pile 为英文单语，模型(Pythia/GPT-Neo 等)也几乎全英文 → 只做英文相关，
不做 ROOTS 那种跨语言 pooling。按模型规模排序输出，观察 scale 趋势。

输出: pooled_P/correlations_pile.json
"""

import argparse
import json
from pathlib import Path

# 按参数规模排序（便于看 scaling 趋势）；TinyLlama 训练语料非 Pile，单列。
PILE_MODELS = [
    "pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m",
    "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b",
    "gpt-neo125m", "gpt-neo-1.3B", "gpt-neo-2.7B", "gpt-j-6b", "gpt-neox20b",
]
APPROX_MODELS = ["TinyLlama1.1B"]  # SlimPajama, 非 Pile，仅近似参考


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def load_model_M(path: Path) -> dict[int, float]:
    """qid -> M_en = yes/(yes+no)，denom 不足的丢弃由调用方处理。返回 (yes,no)。"""
    out = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        out[int(r["id"])] = (int(r.get("P", 0)), int(r.get("N", 0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pile-P", default="../../results/pooled_P/pile_P.json")
    ap.add_argument("--infer-dir", default="../../results/inference_judged")
    ap.add_argument("--models", nargs="*", default=PILE_MODELS + APPROX_MODELS)
    ap.add_argument("--min-denom", type=int, default=3, help="数据侧 yes+no 最小票数")
    ap.add_argument("--min-model-samples", type=int, default=3, help="模型侧 yes+no 最小数")
    ap.add_argument("--out", default="../../results/pooled_P/correlations_pile.json")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    rows = json.loads((here / args.pile_P).resolve().read_text(encoding="utf-8"))["rows"]
    infer = (here / args.infer_dir).resolve()

    P_en = {int(q): r["P_en"] for q, r in rows.items()}
    denom = {int(q): r["denom"] for q, r in rows.items()}

    print(f"{'model':<14} {'N':>4}  {'rho(M_en,P_en)':>16}")
    print("-" * 40)
    summary = {}
    for m in args.models:
        mp = infer / f"{m}-English.json"
        if not mp.exists():
            print(f"{m:<14}  (无 {mp.name})")
            continue
        M = load_model_M(mp)
        xs, ys = [], []
        for q, pv in P_en.items():
            if pv is None or denom.get(q, 0) < args.min_denom:
                continue
            yes, no = M.get(q, (0, 0))
            if (yes + no) < args.min_model_samples:
                continue
            xs.append(yes / (yes + no))   # M_en
            ys.append(pv)                  # P_en
        rho = pearson(xs, ys)
        n = len(xs)
        summary[m] = {"n": n, "rho_Men_Pen": rho,
                      "is_pile": m in PILE_MODELS}
        fmt = f"{rho:.4f}" if rho is not None else "  n/a"
        tag = "" if m in PILE_MODELS else "  [近似:非Pile]"
        print(f"{m:<14} {n:>4}  {fmt:>16}{tag}")

    out = (here / args.out).resolve()
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
