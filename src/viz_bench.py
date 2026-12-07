"""三组 Benchmark × 7 种方法的 test 结果：汇总表（Markdown）+ 横向对比图（矢量 PDF + SVG）。20261207 加。

读 results/final/bench_test/test_<benchmark>_<method>.json（final_eval.py apply 的输出）。
    图 A  SOTA对比_test：每组 Benchmark 一栏，各方法的实词 PR-AUC（核心词口径）及 95% 区间，虚线为随机水平
    图 B  SOTA对比_分类型：各方法在每组 Benchmark、每类幻觉上的 ROC-AUC 热图
    表    results/final/bench_test/汇总.md（两种口径的全部指标，写报告时照抄）

用法（作业目录下）：
    uv run python src/viz_bench.py --dir results/final/bench_test --outdir report/图
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colorbar
import numpy as np

# 热图、色条保持纯矢量（见知识卡「matplotlib论文图保持纯矢量」）
matplotlib.colorbar.Colorbar.n_rasterize = 10**9
_orig_add_solids = matplotlib.colorbar.Colorbar._add_solids


def _vec_solids(self, *a, **k):
    _orig_add_solids(self, *a, **k)
    if getattr(self, "solids", None) is not None:
        self.solids.set_edgecolor("face")
        self.solids.set_linewidth(0.3)


matplotlib.colorbar.Colorbar._add_solids = _vec_solids

plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": ["Arial Unicode MS", "PingFang SC", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
BENCH = [("caption", "HalLoc-Caption"), ("instruct", "HalLoc-Instruct"), ("vqa", "HalLoc-VQA")]
METHODS = [("nll", "LogProb（nll）", "#ced4da"), ("entropy", "熵", "#dee2e6"),
           ("gray", "灰图对照", "#adb5bd"), ("noimg", "去图对照\n（M3ID 式）", "#868e96"),
           ("vcd", "加噪原图对照\n（VCD 式）", "#495057"), ("combo", "nll + VIG×4", "#91a7ff"),
           ("vig4", "本方法\nVIG 无关图×4", "#3b5bdb")]
TYPES = [("object", "物体"), ("attribute", "属性"), ("relationship", "关系"), ("scene", "场景")]


def load(d):
    res = {}
    for b, _ in BENCH:
        for m, *_ in METHODS:
            f = Path(d) / f"test_{b}_{m}.json"
            if f.exists():
                res[(b, m)] = json.load(open(f))["labels"]
    return res


def table(res, out):
    lines = []
    for L, zh in [("core", "核心词口径"), ("official", "官方口径")]:
        lines += [f"## {zh}", "", "| Benchmark | 方法 | PR-AUC [95%] | ROC-AUC [95%] | P / R / F1（val 阈值） | 样本级 ROC | 物体 / 属性 / 关系 / 场景 ROC | 实词数 | 正例率 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for b, bz in BENCH:
            for m, mz, _ in METHODS:
                if (b, m) not in res:
                    continue
                r = res[(b, m)][L]
                a = r["at_threshold"]
                ty = " / ".join(f"{r['by_type_roc'][t]['roc_auc']:.3f}" if t in r["by_type_roc"] else "—" for t, _ in TYPES)
                lines.append(f"| {bz} | {mz.replace(chr(10), '')} | {r['pr_auc']:.3f} [{r['pr_auc_ci'][0]:.3f}, {r['pr_auc_ci'][1]:.3f}] | "
                             f"{r['roc_auc']:.3f} [{r['roc_auc_ci'][0]:.3f}, {r['roc_auc_ci'][1]:.3f}] | "
                             f"{a['precision']:.3f} / {a['recall']:.3f} / {a['f1']:.3f} | {r['sample_roc_auc']:.3f} | {ty} | "
                             f"{r['n_words']:,} | {r['pos_rate']:.3f} |")
        lines.append("")
    Path(out).write_text("\n".join(lines))


def fig_bars(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=False)
    for ax, (b, bz) in zip(axes, BENCH):
        ms = [m for m in METHODS if (b, m[0]) in res]
        v = [res[(b, m)]["core"]["pr_auc"] for m, *_ in ms]
        lo = [res[(b, m)]["core"]["pr_auc_ci"][0] for m, *_ in ms]
        hi = [res[(b, m)]["core"]["pr_auc_ci"][1] for m, *_ in ms]
        x = np.arange(len(ms))
        ax.bar(x, v, color=[c for *_, c in ms], width=0.72)
        ax.errorbar(x, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        for xi, vi, h in zip(x, v, hi):
            ax.text(xi, h + 0.004, f"{vi:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
        pos = res[(b, ms[0][0])]["core"]["pos_rate"]
        ax.axhline(pos, color="black", lw=0.7, ls=":")
        ax.text(-0.45, pos, f"随机 {pos:.3f}", ha="left", va="bottom", fontsize=6.3,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=5)
        ax.set_xticks(x, [mz for _, mz, _ in ms], rotation=90, fontsize=6.3)
        ax.set_title(bz, fontsize=8.5)
        top = max(hi)
        ax.set_ylim(0, top * 1.22)
    axes[0].set_ylabel("test 实词 PR-AUC（核心词口径）")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)


def fig_types(res, out):
    ms = METHODS
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.8))
    for k, (ax, (b, bz)) in enumerate(zip(axes, BENCH)):
        M = np.full((len(ms), len(TYPES)), np.nan)
        for i, (m, *_) in enumerate(ms):
            if (b, m) in res:
                bt = res[(b, m)]["core"]["by_type_roc"]
                for j, (t, _) in enumerate(TYPES):
                    if t in bt:
                        M[i, j] = bt[t]["roc_auc"]
        im = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, np.ma.masked_invalid(M),
                           shading="flat", edgecolors="face", linewidth=0.2, cmap="RdBu_r", vmin=0.3, vmax=0.9)
        ax.set_xlim(-0.5, M.shape[1] - 0.5)
        ax.set_ylim(M.shape[0] - 0.5, -0.5)
        for i in range(len(ms)):
            best = np.nanargmax(M[:, :], axis=0)
            for j in range(len(TYPES)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.2,
                            color="white" if abs(M[i, j] - 0.6) > 0.2 else "black")
                    if best[j] == i:  # 每列最高值加黑框（中文字体没有粗体）
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec="black", lw=1.1))
        ax.set_xticks(range(len(TYPES)), [z for _, z in TYPES], fontsize=7)
        ax.set_yticks(range(len(ms)), [mz.replace("\n", " ") for _, mz, _ in ms] if k == 0 else [], fontsize=6.5)
        ax.set_title(bz, fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("ROC-AUC（0.5 = 随机）", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/final/bench_test")
    ap.add_argument("--outdir", default="report/图")
    args = ap.parse_args()
    res = load(args.dir)
    print(f"读到 {len(res)} 个结果")
    table(res, Path(args.dir) / "汇总.md")
    fig_bars(res, Path(args.outdir) / "SOTA对比_test")
    fig_types(res, Path(args.outdir) / "SOTA对比_分类型")


if __name__ == "__main__":
    main()
