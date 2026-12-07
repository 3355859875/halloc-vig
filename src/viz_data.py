"""数据概览图（矢量 PDF + SVG）与数据统计表（JSON），20261207 加，回应“数据集介绍与预处理、多模态属性”。

图 A 数据概览（2×2）：
    (a) 三个子集的文本长度分布（词数，对数横轴）
    (b) 三个子集 test 中各类幻觉的占比
    (c) 本项目用到的 4,323 张 Visual Genome 图片的原始尺寸
    (d) 预处理后每张图的视觉 token 数（Qwen2.5-VL，max_pixels = 512×28×28）
图 B 同一张图上的三种任务样例（图像 + 描述 / 指令回答 / 问答，标出注入的幻觉片段）

用法（作业目录下）：
    uv run python src/viz_data.py --outdir report/图 --stats results/final/数据统计.json
"""

import argparse
import json
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": ["Arial Unicode MS", "PingFang SC", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.5})
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SUBSETS = [("vqa", "问答 VQA"), ("instruct", "指令跟随 Instruct"), ("caption", "图像描述 Caption")]
SUB_COLOR = {"vqa": "#91a7ff", "instruct": "#4c6ef5", "caption": "#364fc7"}
TYPES = ["object", "attribute", "relationship", "scene"]
TYPE_ZH = {"object": "物体", "attribute": "属性", "relationship": "关系", "scene": "场景"}
TYPE_COLOR = {"object": "#e8590c", "attribute": "#f59f00", "relationship": "#c92a2a", "scene": "#868e96"}
MAX_PIXELS = 512 * 28 * 28


def load(sub):
    return json.load(open(DATA / f"halloc_{sub}.json", encoding="utf-8"))


def is_hal(x):
    return any(x["annotations"][k] for k in x["annotations"])


def save(fig, out):
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "report" / "图"))
    ap.add_argument("--stats", default=str(ROOT / "results" / "final" / "数据统计.json"))
    args = ap.parse_args()
    outdir = Path(args.outdir)

    data = {s: load(s) for s, _ in SUBSETS}
    stats = {"subsets": {}}
    for s, _ in SUBSETS:
        st = {}
        for sp in ["train", "val", "test"]:
            xs = [x for x in data[s] if x["split"] == sp]
            L = np.array([len(x["hallucinated_text"].split()) for x in xs])
            src = Counter((x["source_metadata"] if isinstance(x["source_metadata"], dict)
                           else eval(x["source_metadata"]))["source"] for x in xs)
            types = Counter(k for x in xs for k in TYPES if x["annotations"].get(k))
            st[sp] = {"n": len(xs), "n_hal": sum(map(is_hal, xs)), "n_images": len({x["image_id"] for x in xs}),
                      "n_prompts": len({x["prompt"] for x in xs}), "len_mean": round(float(L.mean()), 1),
                      "len_median": float(np.median(L)), "len_p95": float(np.percentile(L, 95)),
                      "sources": dict(src), "hal_samples_by_type": {t: types[t] for t in TYPES}}
        stats["subsets"][s] = st

    # 图片：本项目用到的 val + test 图片（三个子集合起来）
    ids = sorted({x["image_id"] for s, _ in SUBSETS for x in data[s] if x["split"] in ("val", "test")})
    sizes, toks = [], []
    for i in ids:
        with Image.open(DATA / "vg_images" / f"{i}.jpg") as im:
            w, h = im.size
        sizes.append((w, h))
        rh, rw = smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=MAX_PIXELS)
        toks.append(rh * rw // (28 * 28))
    sizes, toks = np.array(sizes), np.array(toks)
    stats["images"] = {"n": len(ids), "width_median": float(np.median(sizes[:, 0])), "height_median": float(np.median(sizes[:, 1])),
                       "width_range": [int(sizes[:, 0].min()), int(sizes[:, 0].max())],
                       "height_range": [int(sizes[:, 1].min()), int(sizes[:, 1].max())],
                       "visual_tokens_median": float(np.median(toks)), "visual_tokens_range": [int(toks.min()), int(toks.max())]}
    Path(args.stats).write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats["images"], ensure_ascii=False))

    # ---------- 图 A ----------
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    ax = axes[0, 0]
    bins = np.logspace(0, np.log10(400), 40)
    for s, zh in SUBSETS:
        L = [len(x["hallucinated_text"].split()) for x in data[s] if x["split"] == "test"]
        ax.hist(L, bins=bins, color=SUB_COLOR[s], alpha=0.8, label=f"{zh}（中位 {np.median(L):.0f} 词）")
    ax.set_xscale("log")
    ax.set_xlabel("文本长度（词，对数轴）")
    ax.set_ylabel("test 样本数")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("(a) 文本模态：三种任务的回答长度", fontsize=9, loc="left")

    ax = axes[0, 1]
    y = np.arange(len(SUBSETS))
    left = np.zeros(len(SUBSETS))
    for t in TYPES:
        v = np.array([stats["subsets"][s]["test"]["hal_samples_by_type"][t] for s, _ in SUBSETS], float)
        tot = np.array([sum(stats["subsets"][s]["test"]["hal_samples_by_type"].values()) for s, _ in SUBSETS], float)
        frac = v / tot
        ax.barh(y, frac, left=left, color=TYPE_COLOR[t], label=TYPE_ZH[t], height=0.6)
        for yi, l, f in zip(y, left, frac):
            if f > 0.06:
                ax.text(l + f / 2, yi, f"{f:.0%}", ha="center", va="center", fontsize=7, color="white")
        left += frac
    ax.set_yticks(y, [zh for _, zh in SUBSETS])
    ax.set_xlim(0, 1)
    ax.set_xlabel("各类幻觉的构成（按含该类幻觉的样本数，test）")
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("(b) 标注：四类幻觉的构成", fontsize=9, loc="left", pad=16)

    ax = axes[1, 0]
    ax.scatter(sizes[:, 0], sizes[:, 1], s=3, color="#343a40", alpha=0.25, lw=0)
    ax.set_xlabel("原始宽度（像素）")
    ax.set_ylabel("原始高度（像素）")
    ax.set_title(f"(c) 视觉模态：{len(ids):,} 张 VG 图片的尺寸", fontsize=9, loc="left")

    ax = axes[1, 1]
    ax.hist(toks, bins=np.arange(0, 528, 16), color="#3b5bdb", alpha=0.85)
    ax.axvline(512, color="#c92a2a", ls="--", lw=0.8)
    ax.text(505, ax.get_ylim()[1] * 0.92, "上限 512", ha="right", fontsize=7, color="#c92a2a")
    ax.set_xlabel("预处理后的视觉 token 数（每 28×28 像素 1 个）")
    ax.set_ylabel("图片数")
    ax.set_title("(d) 预处理后每张图的视觉 token 数", fontsize=9, loc="left")
    fig.tight_layout()
    save(fig, outdir / "数据概览")

    # ---------- 图 B：同一张图上的三种任务 ----------
    test = {s: [x for x in data[s] if x["split"] == "test" and is_hal(x)] for s, _ in SUBSETS}
    common = sorted(set.intersection(*[{x["image_id"] for x in test[s]} for s, _ in SUBSETS]))
    # 规则：按 image_id 排序，取第一张三个子集都有含幻觉样本、且描述不超过 60 词的图
    pick = None
    for i in common:
        caps = [x for x in test["caption"] if x["image_id"] == i and len(x["hallucinated_text"].split()) <= 60]
        if caps:
            pick = (i, caps[0], next(x for x in test["instruct"] if x["image_id"] == i),
                    next(x for x in test["vqa"] if x["image_id"] == i))
            break
    iid, cap, ins, vqa = pick
    fig = plt.figure(figsize=(7.4, 3.3))
    axi = fig.add_axes([0.0, 0.05, 0.36, 0.9])
    axi.imshow(Image.open(DATA / "vg_images" / f"{iid}.jpg"))
    axi.set_axis_off()
    axi.set_title(f"Visual Genome 图片 {iid}", fontsize=8)
    axt = fig.add_axes([0.38, 0.0, 0.62, 1.0])
    axt.set_axis_off()

    def spans(x):
        res = []
        for t in TYPES:
            for ann in x["annotations"].get(t, []):
                for part in ann.values():
                    if isinstance(part, dict) and "char_index" in part:
                        a = list(map(int, str(part["char_index"]).split(":")))
                        res.append((a[0], a[-1] if len(a) > 1 else a[0] + 1, t))
        return res

    def mark(x, width):
        """把幻觉片段用【】标出，并列出类型。"""
        t = x["hallucinated_text"]
        sp = sorted(spans(x), reverse=True)
        for s, e, _ in sp:
            t = t[:s] + "【" + t[s:e] + "】" + t[e:]
        kinds = "、".join(sorted({TYPE_ZH[k] for *_, k in sp}))
        return textwrap.fill(t, width), kinds

    y = 0.97
    for (key, zh), x in zip([("vqa", "问答"), ("instruct", "指令跟随"), ("caption", "图像描述")], [vqa, ins, cap]):
        txt, kinds = mark(x, 74)
        q = textwrap.fill("提示：" + x["prompt"].replace("<image>", "").strip(), 86)
        axt.text(0.0, y, f"{zh}（{kinds}幻觉）", fontsize=8.2, fontweight="bold", color=SUB_COLOR[key], va="top")
        y -= 0.065
        axt.text(0.0, y, q, fontsize=6.6, color="#495057", va="top", fontfamily="Arial Unicode MS", linespacing=1.25)
        y -= 0.041 * (q.count("\n") + 1) + 0.01
        axt.text(0.0, y, "注入后：" + txt, fontsize=6.9, va="top", fontfamily="Arial Unicode MS", linespacing=1.25)
        y -= 0.041 * (txt.count("\n") + 1) + 0.012
        src = textwrap.fill("原文：" + x["source_text"].strip(), 86)
        axt.text(0.0, y, src, fontsize=6.6, color="#2b8a3e", va="top", fontfamily="Arial Unicode MS", linespacing=1.25)
        y -= 0.041 * (src.count("\n") + 1) + 0.04
    save(fig, outdir / "三种任务样例")
    print("样例图片", iid, cap["id"], ins["id"], vqa["id"])


if __name__ == "__main__":
    main()
