# 7615 张测试集评测方法

本文记录 SLIP-RS 的固定 matched 测试协议及运行方法。所有命令均在 `/storage/disk1/ywj/SLIP-RS/SLIP-RS-baseline` 中执行。评测入口为 `eval_7615.sh`，实际执行 `transport_migration/evaluate_matched.py`，评分由 `transport_migration/score_matched.py` 和 `transport_migration/evaluate.py` 完成。

## 1. 固定数据与评分协议

对固定的 7615 张图片统一推理一次，再按原始 image ID 拆分为 Seen 和 Unseen，分别评分；两者图片互不重叠。

| 子集 | 图片数 | vehicle 目标 GT | ship 目标 GT | plane 目标 GT |
|---|---:|---:|---:|---:|
| Seen | 4583 | 1926 | 594 | 3676 |
| Unseen | 3032 | 1926 | 594 | 3676 |

表中 GT 是各子集所属细类的非 crowd 目标数，不是标注文件中的全部框数。Matched 指两侧各大类的目标 GT 数量匹配，并不表示三个大类之间数量相等。

固定资产位于 `evaluation_7615/assets/`：

- `seen_unseen_matched_union.json`：统一推理的图片和标注顺序。
- `seen.json`、`unseen.json`：两个评分子集。
- `evaluation_groups.json`：Seen/Unseen 细类分组。

默认图片目录：`/storage/disk1/ywj/data/transport_open_set/transport_open_set/test/images`。图片未复制到本副本。该协议与训练期间使用的 `test5_seed3407.json` 验证集不同，不能用 test5 的结果替代。

评分规则：

- 输出三个粗类，顺序固定为 `vehicle, ship, plane`，类别 ID 为 `1, 2, 3`。
- Seen 评分只将 Seen 细类 GT 计为目标；Unseen 同理。非目标细类 GT 标记为 ignore，按普通 IoU 匹配，不将其改为 crowd IoA。
- 评分入口保留模型返回的全部预测，不根据图片 GT 类别额外过滤预测。模型自身的 score threshold、NMS、`max_per_img` 仍然生效，评分器另有 `maxDets=1500` 限制。
- AP：IoU 0.50 到 0.95，步长 0.05；AP50/AP75：分别固定 IoU 0.50/0.75；AR：`maxDets=1500`。
- macro 是 vehicle、ship、plane 三类指标的算术平均，不按图片或 GT 数量加权。
- `RESULTS.md` 使用百分数；`metrics_seen.json`、`metrics_unseen.json` 中 AP/AR 使用 0–1 数值。

## 2. 环境与数据检查

```bash
cd /storage/disk1/ywj/SLIP-RS/SLIP-RS-baseline
bash eval_7615.sh --check-only
```

检查成功应输出：

```text
MATCHED_7615_CHECK_OK seen=4583 unseen=3032; all images available
```

此检查不加载模型、不占用 GPU，核验 union 图片数量和 ID 唯一性、类别顺序、子集数量及目标 GT 数、子集互斥与并集关系，以及全部图片路径。2026-11-08 已在当前机器运行通过。

脚本默认使用 `/home/ywj/miniconda3/envs/src/bin/python`，并设置本副本的 `PYTHONPATH`。需要切换 Python 时使用 `PYTHON=/path/to/python bash eval_7615.sh ...`；环境必须具备匹配的 PyTorch、MMCV 编译扩展和项目依赖。设备通过 `GPU=6` 指定；脚本会据此设置 `CUDA_VISIBLE_DEVICES`，默认 GPU 0。

迁移图片目录时传入 `--images-root /new/path/test/images`，或者设置 `TRANSPORT_DATA_ROOT=/new/path/transport_open_set`。固定标注目录可通过 `--assets-dir` 指定。

## 3. 前台测试

测试副本自带的 baseline best：

```bash
GPU=6 bash eval_7615.sh \
  --checkpoint reference/best.pth \
  --config configs/config_baseline_polyak_eval1000_ddp_gpu12_20261027.py \
  --model-name 'baseline best' \
  --output-dir work_dirs/baseline_best_7615
```

测试其他实验时，将以下两个占位路径替换为实际文件，并为每次评测使用独立输出目录：

```bash
GPU=6 bash eval_7615.sh \
  --checkpoint /absolute/path/to/experiment/best.pth \
  --config /absolute/path/to/experiment/config.py \
  --model-name 'experiment best' \
  --output-dir /absolute/path/to/experiment/evaluation_7615
```

必须使用与权重匹配的模型配置。默认配置属于 baseline，不能因指定了其他 `best.pth` 就认为模型结构会自动切换。配置中的自定义模型需要通过 `custom_imports` 等方式注册，相关实现及依赖必须可导入；当前副本含有 `single_head.py`、`single_head_balanced_contrastive.py`、`single_head_contrastive.py` 和 `roi_contrastive.py` 兼容模块。遇到缺失参数或形状不匹配时，应先核对配置与代码，不能直接把结果作为有效比较。

脚本会将 `data.test` 的标注和图片路径替换为固定测试集，保留该配置的测试预处理、分数阈值、NMS 和每图最大预测数。默认 baseline 配置的 RCNN 设置为 `score_thr=0.05`、NMS IoU `0.5`、`max_per_img=3000`。公平对比时需核对不同配置的这些设置。

单卡推理固定 `samples_per_gpu=1`、`workers_per_gpu=2`、`shuffle=False`，随机种子为 3407；GPU 推理使用 FP16。`--device cpu` 使用 FP32。可添加 `--smoke` 仅检查第一张图推理，该模式不生成完整预测及评分。

## 4. 后台测试与进度查看

以下示例在 GPU 6 后台测试副本自带的 baseline。测试其他模型时替换 checkpoint、config 和 model-name：

```bash
cd /storage/disk1/ywj/SLIP-RS/SLIP-RS-baseline
EVAL_OUT="$PWD/work_dirs/baseline_best_7615_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EVAL_OUT"
GPU=6 PYTHONUNBUFFERED=1 nohup bash eval_7615.sh \
  --checkpoint "$PWD/reference/best.pth" \
  --config "$PWD/configs/config_baseline_polyak_eval1000_ddp_gpu12_20261027.py" \
  --model-name 'baseline best' \
  --output-dir "$EVAL_OUT" \
  > "$EVAL_OUT/evaluate.log" 2>&1 < /dev/null &
EVAL_PID=$!
echo "$EVAL_PID" > "$EVAL_OUT/evaluate.pid"
echo "PID=$EVAL_PID OUTPUT=$EVAL_OUT"
```

在同一终端查看进度和结果；新终端先将 `EVAL_OUT` 设置为上面打印的目录：

```bash
tail -n 40 "$EVAL_OUT/evaluate.log"
cat "$EVAL_OUT/progress.json"
cat "$EVAL_OUT/RESULTS.md"
```

GPU 推理每 100 张更新一次进度，末尾也会更新。`processed=7615` 只表示推理完成，之后仍需计算两侧指标；应等到日志打印完整结果表、生成 `RESULTS.md` 且进程正常结束。多模型共用一张 GPU 时建议串行运行；使用多张 GPU 并行时，各模型分别指定 `GPU` 和独立输出目录。

## 5. 输出文件与汇总

| 文件 | 内容 |
|---|---|
| `inference_config.py` | 替换测试集路径后的实际推理配置 |
| `progress.json` | 已推理图片数、总数、耗时与速度 |
| `predictions_union.pkl` | 按 union 图片顺序保存的 7615 张预测 |
| `predictions_seen.pkl` / `predictions_unseen.pkl` | 按对应子集图片顺序拆分的预测 |
| `metrics_seen.json` / `metrics_unseen.json` | 每个大类和 macro 的 AP、AP50、AP75、AR，以及目标 GT 数 |
| `metadata.json` | 权重/标注/预测校验和、图片 ID 顺序、配置路径、设备、精度与推理阈值等 |
| `RESULTS.md` | 可直接阅读的 Seen/Unseen 分类别及 macro 结果表 |
| `evaluate.log` / `evaluate.pid` | 使用上述后台命令时保存的日志与进程号 |

对比模型时建议至少列出 `Seen macro AP`、`Unseen macro AP`、`Seen macro AP50`、`Unseen macro AP50`，保留各大类结果以分析是否只改善了某一大类。区分训练验证集上选出的 best 与此次固定测试集上的指标。

## 6. 用已有预测重新评分

无需重新推理，也无需 GPU：

```bash
bash eval_7615.sh \
  --predictions /absolute/path/to/evaluation_7615/predictions_union.pkl \
  --metadata /absolute/path/to/evaluation_7615/metadata.json \
  --output-dir work_dirs/evaluation_7615_rescore
```

省略 `--metadata` 时读取预测文件旁的 `metadata.json`。脚本校验 `image_ids` 顺序、union 标注 SHA256、预测数量、三类输出结构及数值合法性。不能将普通 test5 的预测直接用于此入口，也不能仅按文件名排序后猜测对应关系。

固定资产来源和历史校验记录见 [evaluation_7615/PROVENANCE.json](evaluation_7615/PROVENANCE.json) 与 [environment/evaluation_7615_verification.json](environment/evaluation_7615_verification.json)。
