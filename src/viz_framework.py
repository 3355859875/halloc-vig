"""主辅框架图（矢量 PDF + SVG），20261207 加，回应老师“补主辅框架图、写清关键机制”。

    主框架图  框架_主.pdf：输入 → M2 对照构造 → 共享冻结 VLM 前向 → M1/M3 视觉信息增益 → M4 对齐与聚合
              → M5 融合 → M6 冻结判定 → 输出与应用；底部是离线评测协议。
    辅图 1    框架_对照构造.pdf：同一条 val 样本在 6 种图像条件下的输入，以及 4 个词在每种对照下的 VIG。
    辅图 2    框架_词级对齐.pdf：同一条样本的一句话，token → 字符区间 → 词，@max 聚合、停用词过滤、阈值判定。

辅图的数字全部从结果文件读（不手填）。例子沿用图 1（方法示意图）按规则挑出的 caption_10532。

用法（作业目录下）：
    uv run python src/viz_framework.py --outdir report/图
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_words import STOP, WORD_RE  # noqa: E402
from vig_score import vcd_noise  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": ["Arial Unicode MS", "PingFang SC", "sans-serif"], "font.size": 8})
DARK, BLUE, ORANGE, GRAY, LIGHT, RED, GREEN = "#343a40", "#3b5bdb", "#e8590c", "#495057", "#f1f3f5", "#c92a2a", "#2b8a3e"
PALE_BLUE = "#edf2ff"
EX_ID = "caption_10532"
THRESH = 1.5518  # 主方法核心词口径阈值（val 冻结，protocol_20261118.json）
RUNS = {"multi": "results/20261117_dev_multi_qwen25vl3b_val500", "single": "results/20261117_dev_qwen25vl3b_val500",
        "vcd": "results/20261207_dev_vcd_qwen25vl3b_caption_val500"}


def save(fig, out):
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=GRAY, fs=7.4, bold=False, color="black", lw=0.9, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.8
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=GRAY, ls="-", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def tag(ax, x, y, t, color=BLUE):
    ax.text(x, y, t, ha="center", va="center", fontsize=6.8, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


# ---------------------------------------------------------------- 主框架图
def fig_main(out):
    fig = plt.figure(figsize=(7.6, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    # 分区标题
    for x, w, t in [(0.5, 17, "输入（多模态样本）"), (19.5, 19, "对照构造"), (40.5, 17.5, "打分（只前向）"),
                    (60, 19, "视觉信息增益"), (81, 18.5, "词级定位")]:
        ax.text(x + w / 2, 57.6, t, ha="center", fontsize=8, color=GRAY, fontweight="bold")
        ax.plot([x, x + w], [56.5, 56.5], color="#ced4da", lw=1.2)

    # 输入
    box(ax, 0.8, 46, 16.4, 8, "图片 I\nVisual Genome 原图", fc="#e9ecef", ec=DARK, color=DARK)
    box(ax, 0.8, 35, 16.4, 8, "提示 q + 待检文本 S\n描述 / 指令回答 / 问答", fc="#e9ecef", ec=DARK, color=DARK)
    box(ax, 0.8, 25, 16.4, 8, "无关图片池 P\n同一切分的全部图片\n（排除原图）", fc=PALE_BLUE, ec=BLUE, color=BLUE)

    # 对照构造（M2）
    box(ax, 20, 46, 18, 8, "条件 0：原图 I", fc="#e9ecef", ec=DARK, color=DARK, bold=True)
    box(ax, 20, 30.5, 18, 11.5, "条件 1…K：随机抽 K 张\n真实无关图 I′₁…I′ₖ\n（K = 4，文字保持不变）",
        fc=PALE_BLUE, ec=BLUE, color=BLUE, bold=True)
    box(ax, 20, 21.5, 18, 7.2, "对比基线的对照（同一框架）：\n灰图 · 去图 · 加噪原图 · 近邻图", fc="white", ec="#adb5bd",
        color=GRAY, fs=6.6, lw=0.7)
    tag(ax, 36.6, 42.0, "M2")
    arrow(ax, 17.2, 50, 20, 50, DARK)
    arrow(ax, 17.2, 29, 20, 35, BLUE)

    # VLM
    box(ax, 41, 26, 16.5, 28, "", fc="white", ec=DARK, lw=1.2)
    ax.text(49.25, 50.5, "同一个冻结的 VLM", ha="center", fontsize=7.8, fontweight="bold")
    ax.text(49.25, 47.6, "Qwen2.5-VL-3B / 7B", ha="center", fontsize=7.2, color=GRAY)
    ax.text(49.25, 40.5, "teacher forcing：\n把 S 接在提示后\n读一遍，不生成", ha="center", va="center", fontsize=7, linespacing=1.4)
    ax.text(49.25, 31.0, "K + 1 = 5 次前向\n不训练、不反传\n不调外部工具", ha="center", va="center", fontsize=6.8,
            color=GRAY, linespacing=1.4)
    arrow(ax, 38, 50, 41, 50, DARK)
    arrow(ax, 38, 36.25, 41, 36.25, BLUE)
    arrow(ax, 17.2, 43.4, 41, 44.6, DARK)

    # VIG（M1 + M3）
    box(ax, 60.5, 46, 18, 8, "ℓ(w_t | I)\n原图下逐 token 对数概率", fc="#e9ecef", ec=DARK, color=DARK, fs=7)
    box(ax, 60.5, 35.5, 18, 8, "(1/K)Σₖ ℓ(w_t | I′ₖ)\nK 张无关图的平均", fc=PALE_BLUE, ec=BLUE, color=BLUE, fs=7)
    box(ax, 60.5, 23.5, 18, 9.5, "VIG(w_t) = 平均 − 原图\n≈ −PMI(w_t ; I | 前文)\n越高 → 原图越“反对”它", fc="#fff4e6",
        ec=ORANGE, color="black", fs=7, bold=False)
    tag(ax, 77.2, 33.0, "M1")
    tag(ax, 77.2, 43.5, "M3")
    arrow(ax, 57.5, 50, 60.5, 50, DARK)
    arrow(ax, 57.5, 39.5, 60.5, 39.5, BLUE)
    arrow(ax, 69.5, 46, 69.5, 43.5, GRAY)
    arrow(ax, 69.5, 35.5, 69.5, 33, GRAY)

    # 词级（M4）
    box(ax, 81.5, 40, 18, 14, "字符区间对齐\ntoken → 词（正则切词）\n词分数 = 词内最大 VIG\n（@max）\n去掉 90 个停用词",
        fc="white", ec=DARK, fs=7)
    tag(ax, 98.2, 53.3, "M4")
    arrow(ax, 78.5, 28, 85, 40, ORANGE, rad=0.25)

    # 第二行：M5 → M6 → 输出 → 应用（从右往左）
    box(ax, 81.5, 22, 18, 13, "可选：与语言先验融合\nz(nll) + z(VIG)\n标准化常数只从 val 算\n（物体类互补）", fc="white",
        ec="#adb5bd", fs=6.8, color=GRAY)
    tag(ax, 98.2, 34.3, "M5", color="#868e96")
    arrow(ax, 90.5, 40, 90.5, 35, GRAY)
    box(ax, 60.5, 8.5, 18, 10.5, "冻结阈值 τ 判定\nτ 取 val 上 F1 最高点\n跑 test 之前固定", fc="white", ec=DARK, fs=7)
    tag(ax, 77.2, 18.3, "M6")
    arrow(ax, 90.5, 22, 79, 15, GRAY, rad=-0.2)
    box(ax, 41, 8.5, 16.5, 10.5, "输出\n每个词的可疑度、可疑标记\n+ 解释：原图 vs 无关图\n的 log p 对比", fc="#fff5f5", ec=RED,
        color="black", fs=6.9)
    arrow(ax, 60.5, 13.75, 57.5, 13.75, DARK)
    box(ax, 20, 8.5, 18, 10.5, "应用\n演示网页（逐词标红）\n合成图文数据质检\n人工复核排序", fc="white", ec="#adb5bd", fs=6.9,
        color=GRAY)
    arrow(ax, 41, 13.75, 38, 13.75, GRAY)
    box(ax, 0.8, 8.5, 16.4, 10.5, "离线评测\n输出与 HalLoc 字符区间\n标注对齐，按词算\nPR-AUC / ROC / F1", fc="white", ec="#adb5bd",
        fs=6.9, color=GRAY)

    # 底部：离线协议
    ax.add_patch(FancyBboxPatch((0.8, 0.8), 98.4, 5.2, boxstyle="round,pad=0.2,rounding_size=0.8", fc="#f8f9fa",
                                ec="#ced4da", lw=0.8))
    ax.text(2, 3.4, "离线协议（每个 Benchmark 各做一遍）：val 抽 500 条 → 选对照方式、K、聚合方式、"
            "阈值与标准化常数 → 写入协议文件并冻结 → test 全量只跑一次、原样报告",
            fontsize=6.9, va="center", color=GRAY)
    save(fig, out)


# ---------------------------------------------------------------- 辅图共用：读例子
def load_example():
    recs = {}
    for k, run in RUNS.items():
        for line in open(ROOT / run / "scores.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["id"] == EX_ID:
                recs[k] = r
    base = recs["multi"]
    for k in ["single", "vcd"]:  # 核对原图条件逐值一致，才能合在一起比
        d = max(abs(a - b) for a, b in zip(recs[k]["logp"]["real"], base["logp"]["real"]))
        assert d < 1e-3, (k, d)
    lp = dict(base["logp"])
    lp["blank"], lp["noimg"] = recs["single"]["logp"]["blank"], recs["single"]["logp"]["noimg"]
    lp["vcd"] = recs["vcd"]["logp"]["vcd"]
    return base, {k: np.array(v) for k, v in lp.items()}


def word_tokens(rec, word):
    for m in WORD_RE.finditer(rec["text"]):
        if m.group() == word:
            ws, we = m.span()
            return [i for i, (s, e) in enumerate(rec["offsets"]) if s < we and e > ws]
    raise KeyError(word)


def thumb(iid, size=260):
    im = Image.open(ROOT / "data" / "vg_images" / f"{iid}.jpg").convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))


# ---------------------------------------------------------------- 辅图 1：对照构造
def fig_contrast(out):
    rec, lp = load_example()
    real = lp["real"]
    iid = rec["image_id"]
    orig = Image.open(ROOT / "data" / "vg_images" / f"{iid}.jpg").convert("RGB")
    conds = [
        ("原图", "条件 0", lambda: thumb(iid), DARK),
        ("灰图", "去内容、留 token 位置", lambda: Image.new("RGB", (260, 260), (128, 128, 128)), "#868e96"),
        ("不给图", "纯文本语言先验\n（M3ID 式）", None, "#868e96"),
        ("加噪原图", "VCD 式\n扩散噪声第 500 步", lambda: vcd_noise(orig, 512 * 28 * 28, 500, 0).resize((260, 260)), "#868e96"),
        ("CLIP 近邻图", "长得像的另一张", lambda: thumb(rec["near_image_ids"][0]), ORANGE),
        ("随机无关图 ×4", "本方法（M2）", lambda: thumb(rec["other_image_ids"][0]), BLUE),
    ]
    fig = plt.figure(figsize=(7.6, 4.3))
    n = len(conds)
    for j, (name, note, fn, col) in enumerate(conds):
        a = fig.add_axes([0.02 + j * 0.163, 0.62, 0.14, 0.29])
        if fn is None:
            a.set_facecolor("white")
            a.text(0.5, 0.5, "（无图像输入）", ha="center", va="center", fontsize=7.5, color=GRAY)
            a.set_xticks([]), a.set_yticks([])
        elif name.startswith("随机"):
            a.set_axis_off()
            for q, oid in enumerate(rec["other_image_ids"][:4]):
                sub = a.inset_axes([(q % 2) * 0.51, (1 - q // 2) * 0.51, 0.49, 0.49])
                sub.imshow(thumb(oid, 130))
                sub.set_xticks([]), sub.set_yticks([])
                for sp in sub.spines.values():
                    sp.set_edgecolor(col)
        else:
            a.imshow(fn())
            a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.6)
        a.set_title(name, fontsize=8, color=col, fontweight="bold", pad=3)
        fig.text(0.02 + j * 0.163 + 0.07, 0.585, note, ha="center", va="top", fontsize=6.5, color=GRAY, linespacing=1.3)

    # 下半：4 个词在每种对照下的 VIG（词内最大 token）
    words = [("jacket", "幻觉（注入）", RED), ("sash", "幻觉（注入）", RED),
             ("saint", "真实（罕见）", GREEN), ("pillar", "真实", GREEN)]
    keys = [("vig_blank", "灰图", lambda: lp["blank"]), ("vig_noimg", "不给图", lambda: lp["noimg"]),
            ("vig_vcd", "加噪原图", lambda: lp["vcd"]), ("vig_near1", "近邻图×1", lambda: lp["near_0"]),
            ("vig_other4", "随机无关图×4", lambda: np.mean([lp[f"other_{k}"] for k in range(4)], 0))]
    colors = ["#ced4da", "#adb5bd", "#868e96", ORANGE, BLUE]
    ax = fig.add_axes([0.07, 0.08, 0.9, 0.36])
    x = np.arange(len(words))
    wdt = 0.16
    vals_all = {}
    for i, ((k, zh, f), c) in enumerate(zip(keys, colors)):
        ctrl = f()
        vals = [float(max(ctrl[t] - real[t] for t in word_tokens(rec, w))) for w, *_ in words]
        vals_all[k] = vals
        ax.bar(x + (i - 2) * wdt, vals, wdt * 0.92, color=c, label=zh)
        for xi, v in zip(x + (i - 2) * wdt, vals):
            ax.text(xi, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=5.8, color=GRAY)
    ax.axhline(0, color="black", lw=0.6)
    ax.axhline(THRESH, color=RED, lw=0.7, ls=":")
    ax.text(len(words) - 0.5, THRESH + 0.1, f"主方法阈值 {THRESH:.2f}", ha="right", va="bottom", fontsize=6.5, color=RED)
    ax.set_xticks(x, [f"{w}\n{lab}" for w, lab, _ in words], fontsize=7.4)
    for t, (_, _, c) in zip(ax.get_xticklabels(), words):
        t.set_color(c)
    ax.set_ylabel("该对照下的 VIG（词内最大）", fontsize=7.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=5, fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    save(fig, out)
    return vals_all


# ---------------------------------------------------------------- 辅图 2：词级对齐与聚合
def fig_align(out):
    rec, lp = load_example()
    real = lp["real"]
    other = np.mean([lp[f"other_{k}"] for k in range(4)], 0)
    vig = other - real
    text = rec["text"]
    s0 = text.index("The saint is wearing")
    s1 = text.index("woolen material") + len("woolen material")
    toks = [(i, s, e) for i, (s, e) in enumerate(rec["offsets"]) if e > s0 and s < s1 and e > s]
    words = [m for m in WORD_RE.finditer(text) if m.start() >= s0 and m.end() <= s1]
    spans = [(int(p["char_index"].split(":")[0]), int(p["char_index"].split(":")[1]))
             for t in rec["annotations"].values() for ann in t for p in ann.values()
             if isinstance(p, dict) and "char_index" in p]

    fig = plt.figure(figsize=(7.6, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")
    scale = 86 / (s1 - s0)
    X = lambda c: 12 + (c - s0) * scale  # noqa: E731
    rows = {"tok": 27, "vig": 21, "word": 13, "agg": 7.5, "flag": 2.5}
    for name, y in [("① token\n（模型分词）", rows["tok"]), ("② 逐 token VIG", rows["vig"]), ("③ 正则切词\n（字符区间）", rows["word"]),
                    ("④ 词分数 @max", rows["agg"]), ("⑤ 判定 / 标注", rows["flag"])]:
        ax.text(0.5, y + 1.6, name, fontsize=6.6, color=GRAY, va="center", linespacing=1.2)
    cmap = plt.get_cmap("RdBu_r")
    norm = plt.Normalize(-4, 4)
    for i, s, e in toks:
        s = max(s, s0)
        ax.add_patch(FancyBboxPatch((X(s) + 0.15, rows["tok"]), (e - s) * scale - 0.3, 3.4,
                                    boxstyle="round,pad=0.05,rounding_size=0.4", fc=LIGHT, ec="#adb5bd", lw=0.5))
        ax.text(X(s) + (e - s) * scale / 2, rows["tok"] + 1.7, text[s:e].replace(" ", "␣"), ha="center", va="center",
                fontsize=5.6, fontfamily="Arial Unicode MS")
        ax.add_patch(FancyBboxPatch((X(s) + 0.15, rows["vig"]), (e - s) * scale - 0.3, 3.4,
                                    boxstyle="round,pad=0.05,rounding_size=0.4", fc=cmap(norm(vig[i])), ec="none"))
        ax.text(X(s) + (e - s) * scale / 2, rows["vig"] + 1.7, f"{vig[i]:+.1f}", ha="center", va="center", fontsize=5.4,
                color="white" if abs(vig[i]) > 2.5 else "black")
    for m in words:
        ws, we = m.span()
        tix = [i for i, (s, e) in enumerate(rec["offsets"]) if s < we and e > ws]
        v = float(max(vig[t] for t in tix))
        stop = m.group().lower() in STOP
        lab = any(s < we and e > ws for s, e in spans)
        xc = X(ws) + (we - ws) * scale / 2
        ax.add_patch(FancyBboxPatch((X(ws) + 0.2, rows["word"]), (we - ws) * scale - 0.4, 3.4,
                                    boxstyle="round,pad=0.05,rounding_size=0.4", fc="white",
                                    ec=("#ced4da" if stop else DARK), lw=0.7))
        ax.text(xc, rows["word"] + 1.7, m.group(), ha="center", va="center", fontsize=6.2,
                color=("#adb5bd" if stop else "black"), fontweight="bold" if lab else "normal")
        if stop:
            ax.text(xc, rows["agg"] + 1.7, "停用", ha="center", va="center", fontsize=5.4, color="#adb5bd")
            continue
        flag = v >= THRESH
        ax.text(xc, rows["agg"] + 1.7, f"{v:+.1f}", ha="center", va="center", fontsize=6.2,
                color=RED if flag else "black", fontweight="bold" if flag else "normal")
        mark = ("可疑" if flag else "") + ("·标注幻觉" if lab else "")
        if mark:
            ax.text(xc, rows["flag"] + 1.7, mark.strip("·"), ha="center", va="center", fontsize=6, color=RED)
        for t in tix:  # token → 词 的连线
            s, e = rec["offsets"][t]
            ax.plot([X(max(s, s0)) + (e - max(s, s0)) * scale / 2, xc], [rows["vig"], rows["word"] + 3.4],
                    color="#ced4da", lw=0.5, zorder=0)
    ax.text(12, 34.5, f"例句取自 {EX_ID}（与图 1 同一条）。阈值 τ = {THRESH:.2f}（val 冻结）。"
            "红 = VIG 为正（原图反对），蓝 = 为负（原图支持）；加粗词为 HalLoc 标注的幻觉。",
            fontsize=6.6, color=GRAY)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "report" / "图"))
    args = ap.parse_args()
    out = Path(args.outdir)
    fig_main(out / "框架_主")
    vals = fig_contrast(out / "框架_对照构造")
    print(json.dumps(vals, ensure_ascii=False))
    fig_align(out / "框架_词级对齐")


if __name__ == "__main__":
    main()
