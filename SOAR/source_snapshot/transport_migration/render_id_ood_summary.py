#!/usr/bin/env python3
"""Render a static comparison figure and Markdown report for strict ID/OOD."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def pct(x):
    return f"{x * 100:.2f}%"


def pp(x):
    return f"{x * 100:+.2f} pp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.result_dir
    baseline = json.loads((root / "baseline_metrics_id_ood.json").read_text())
    intraorth = json.loads((root / "intraorth_metrics_id_ood.json").read_text())
    compare = json.loads((root / "comparison_id_ood.json").read_text())
    audit = json.loads((root / "dataset_audit.json").read_text())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    colors = {"Baseline": "#4778a8", "IntraOrth": "#e07a45"}
    classes = ["vehicle", "ship", "plane"]
    x = np.arange(len(classes))
    width = .34
    for ax, split in zip(axes[0], ("ID", "OOD")):
        for offset, model, color in ((-width / 2, "baseline", colors["Baseline"]), (width / 2, "intraorth", colors["IntraOrth"])):
            values = [model_data["groups"][split][name]["AP"] for model_data in (baseline if model == "baseline" else intraorth,) for name in classes]
            bars = ax.bar(x + offset, values, width, color=color, label=model.upper() if model == "intraorth" else "Baseline")
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=8)
        ax.set_title(f"{split} · class AP (IoU 0.50:0.95)", loc="left", fontweight="medium")
        ax.set_xticks(x, classes)
        ax.set_ylim(0, 1.10)
        ax.set_ylabel("AP")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncols=2, loc="upper left")
        macro_b = baseline["groups"][split]["macro"]["AP"]
        macro_o = intraorth["groups"][split]["macro"]["AP"]
        ax.text(.98, .96, f"macro {pct(macro_b)} → {pct(macro_o)} ({pp(macro_o-macro_b)})",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})

    ax = axes[1, 0]
    labels = ["ID vehicle", "ID ship", "ID plane", "ID macro", "OOD vehicle", "OOD ship", "OOD plane", "OOD macro"]
    deltas = [compare["groups"][split][name]["delta_percentage_points"]
              for split in ("ID", "OOD") for name in (*classes, "macro")]
    y = np.arange(len(labels))
    ax.barh(y, deltas, color=["#e07a45" if "OOD" in label else "#4778a8" for label in labels])
    ax.axvline(0, color="#555555", linewidth=.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("IntraOrth − Baseline AP (percentage points)")
    ax.set_title("IntraOrth gain by dataset and category", loc="left", fontweight="medium")
    ax.grid(axis="x", alpha=.25)
    ax.set_axisbelow(True)
    for yi, value in enumerate(deltas):
        ax.text(value + .05, yi, f"{value:+.2f}", va="center", fontsize=8)

    ax = axes[1, 1]
    ax.axis("off")
    table_rows = []
    for split in ("ID", "OOD"):
        for name in ("macro", *classes):
            b = baseline["groups"][split][name]
            o = intraorth["groups"][split][name]
            gt = f"{b['gt']:,}" if 'gt' in b else 'equal weight'
            table_rows.append([split, name, gt, pct(b["AP"]), pct(o["AP"]), pp(o["AP"] - b["AP"])])
    table = ax.table(cellText=table_rows, colLabels=["Set", "Class", "GT", "Base AP", "IntraOrth AP", "Delta"],
                     loc="center", cellLoc="right", colLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.05, 1.45)
    ax.set_title("AP by disjoint image subset", loc="left", fontweight="medium", pad=10)

    fig.suptitle("Transport open-set evaluation · strict ID / OOD subsets", fontsize=15, fontweight="medium")
    fig.savefig(root / "id-ood-summary.png", dpi=180, bbox_inches="tight")
    fig.savefig(root / "id-ood-summary.pdf", bbox_inches="tight")
    plt.close(fig)

    for split in ('ID', 'OOD'):
        fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
        for ci, cls in enumerate(classes):
            for model, report in [('Baseline', baseline), ('IntraOrth', intraorth)]:
                row = report['groups'][split][cls]
                for ri, key in enumerate(('precision50', 'precision75', 'AP_by_IoU')):
                    ax = axes[ri, ci]
                    values = np.array(row[key])
                    xx = np.linspace(.5, .95, 10) if ri == 2 else np.linspace(0, 1, 101)
                    ax.plot(xx, values, label=model, color=colors[model],
                            linestyle='--' if model == 'Baseline' else '-', linewidth=1.6)
                    ax.set_ylim(0, 1.03)
                    ax.grid(alpha=.2)
                    ax.set_xlabel('IoU threshold' if ri == 2 else 'Recall')
                    ax.set_ylabel('AP' if ri == 2 else 'Precision')
                    ax.set_title(f"{cls} | " + ('AP by IoU' if ri == 2 else f'PR @ IoU {(.5, .75)[ri]:.2f}'))
                    ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f'{split} | PR curves and IoU sensitivity', fontsize=15)
        fig.savefig(root / f'{split.lower()}-curves.png', dpi=180)
        fig.savefig(root / f'{split.lower()}-curves.pdf')
        plt.close(fig)

    lines = [
        "# ID / OOD 独立测试结果",
        "",
        "## 数据集拆分",
        "",
        f"| 子集 | 图片数 | 目标框总数 | 参与评估的目标框 | 忽略目标框 |",
        f"|---|---:|---:|---:|---:|",
    ]
    for split in ("ID", "OOD"):
        row = audit[split]
        lines.append(f"| {split} | {row['images']:,} | {row['annotations']:,} | {row['targets']:,} | {row['ignored']:,} |")
    lines += [
        "",
        "ID 定义为含已见细类且不含未见细类的图片，OOD 定义为至少含一个未见细类的图片，两者各 3,032 张且互不重叠。ID 也可能包含缺失细类或中间层标签。OOD 中 2,679 张含 seen 与 unseen 混合目标；图像仍归 OOD，seen 及其他非目标标注在该 OOD 评估中忽略。所有预测保留，不按真值类别筛选预测。",
        "",
        "## ID：已见类别图片集，只计 seen 目标",
        "",
        "| 类别 | GT | Baseline AP | IntraOrth AP | Δ AP | Δ AP50 / AP75 / AR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, heading in (("ID", "ID"), ("OOD", "OOD")):
        if split == "OOD":
            lines += ["", "## OOD：未见类别图片集，只计 unseen 目标", "",
                      "| 类别 | GT | Baseline AP | IntraOrth AP | Δ AP | Δ AP50 / AP75 / AR |",
                      "|---|---:|---:|---:|---:|---:|"]
        for name in ("macro", *classes):
            b, o = baseline["groups"][split][name], intraorth["groups"][split][name]
            count = "等权" if name == "macro" else f"{b['gt']:,}"
            cls = name if name != "macro" else "macro"
            deltas = " / ".join(pp(o[k] - b[k]) for k in ("AP50", "AP75", "AR"))
            lines.append(f"| {cls} | {count} | {pct(b['AP'])} | {pct(o['AP'])} | {pp(o['AP']-b['AP'])} | {deltas} |")
    lines += [
        "",
        "## 结果解读",
        "",
        f"- ID 三类宏平均 AP：{pct(baseline['groups']['ID']['macro']['AP'])} → {pct(intraorth['groups']['ID']['macro']['AP'])}，提升 {pp(intraorth['groups']['ID']['macro']['AP'] - baseline['groups']['ID']['macro']['AP'])}。三个大类均有小幅提升；vehicle 提升约 0.74 pp。",
        f"- OOD 三类宏平均 AP：{pct(baseline['groups']['OOD']['macro']['AP'])} → {pct(intraorth['groups']['OOD']['macro']['AP'])}，提升 {pp(intraorth['groups']['OOD']['macro']['AP'] - baseline['groups']['OOD']['macro']['AP'])}。主要由 OOD vehicle 的 {pp(compare['groups']['OOD']['vehicle']['delta_AP'])} 驱动；ship 提升 {pp(compare['groups']['OOD']['ship']['delta_AP'])}，plane 基本持平（{pp(compare['groups']['OOD']['plane']['delta_AP'])}）。",
        "- OOD vehicle 的 AP75 提升 6.33 pp，AP50 提升 2.74 pp，AR 提升 0.82 pp。严格 IoU 下的检测表现改善更明显，符合定位质量或置信度排序改善的可能；仅凭 AP 无法将两者分离。OOD plane 的 AP50、AP75、AR 均略降，因此提升并非所有类一致。",
        "- OOD 子集包含 6,196 个 unseen 目标，明显少于 ID 子集的 24,646 个 seen 目标；两组宏平均是 vehicle、ship、plane 的等权平均，不按目标框数量加权。",
        "",
        "## 评估协议与边界",
        "",
        "使用现有 checkpoint：baseline 和 IntraOrth 都在 iter 25,545 选定，selection 来自先前 1,070 张测试子集。此次不重训、不重选 checkpoint，只在新的 6,064 张平衡测试图片的缓存预测上重算。AP 是 IoU 0.50:0.95 平均；AP50 / AP75 使用指定阈值；AR 使用 maxDets=1500。",
        "",
        "该结果回答的是 50/50 图片层抽样子集上的 seen-only/OOD-containing 表现。OOD 图像中 seen 目标被忽略；这与对所有 OOD 图像里的全部粗类目标统一评分不同。各子集来自同一原始 test split，图片互不重叠，并非两个来源域不同的数据集。",
        "",
        "旧 metrics_core.json 的 seen/unseen 在全部 6,064 张图上评估，包含不同的有效目标和负样本集合；本次严格独立子集指标不能与旧值混用。原始 21,396 张测试图片并未全部纳入本轮：本轮沿用已选定的 6,064 张图片，不再合并计分。",
        "",
        "这是单次训练结果，没有多随机种子或置信区间，不能据此宣称统计显著。已有 checkpoint 在旧测试子集上选优，新子集未排除与旧选优集重叠，因此应视为当前模型诊断结果，不是完全未接触的最终盲测。两者图像内容与类别构成不同，OOD AP 接近或高于 ID 不代表未见类别任务更容易。",
        "",
        "## 全部指标明细",
        "",
        "| 数据集 | 类别 | 指标 | Baseline (%) | IntraOrth (%) | Δ (pp) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for split in ('ID', 'OOD'):
        for cls in ('macro', *classes):
            for metric in ('AP', 'AP50', 'AP75', 'AR'):
                b, o = [report['groups'][split][cls][metric] for report in (baseline, intraorth)]
                lines.append(f'| {split} | {cls} | {metric} | {b*100:.2f} | {o*100:.2f} | {(o-b)*100:+.2f} |')
    lines += [
        "",
        "![ID 与 OOD 分开比较](id-ood-summary.png)",
        "",
        "![ID PR 与 IoU 曲线](id-curves.png)",
        "",
        "![OOD PR 与 IoU 曲线](ood-curves.png)",
    ]
    (root / "id-ood-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
