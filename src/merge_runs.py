"""把同一批样本、不同对照条件的几次打分结果合成一个 scores.jsonl（按样本 id 对齐）。

原图条件（real）和熵取第一个（基准）目录的；其余目录只取指定的对照条件。合并前逐条核对文字和 token 切分一致，
并报告各目录 real 对数概率与基准的最大绝对差（同一环境下应为 0），差值超过 --tol 就报错退出。

用法：
    python src/merge_runs.py --out results/<新目录> --base results/<目录A> \
        --take results/<目录B>:blank,noimg --take results/<目录C>:vcd
"""

import argparse
import json
from pathlib import Path


def load(run):
    return {r["id"]: r for r in map(json.loads, open(Path(run) / "scores.jsonl", encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--take", action="append", default=[], help="目录:条件1,条件2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    base = load(args.base)
    report = {"base": args.base, "take": [], "n": len(base)}
    for spec in args.take:
        run, conds = spec.rsplit(":", 1)
        conds = conds.split(",")
        other = load(run)
        missing = set(base) - set(other)
        if missing:
            raise SystemExit(f"{run} 缺 {len(missing)} 条样本")
        diff = 0.0
        for i, r in base.items():
            o = other[i]
            if o["text"] != r["text"] or o["offsets"] != r["offsets"]:
                raise SystemExit(f"{i}：文字或切分不一致")
            diff = max(diff, max(abs(a - b) for a, b in zip(o["logp"]["real"], r["logp"]["real"])))
            for c in conds:
                r["logp"][c] = o["logp"][c]
        print(f"{run}：取 {conds}，real 最大绝对差 {diff:.6f}")
        if diff > args.tol:
            raise SystemExit("real 对数概率差异过大，不能合并")
        report["take"].append({"run": run, "conds": conds, "max_abs_diff_real": diff})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        for r in base.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "merge.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
