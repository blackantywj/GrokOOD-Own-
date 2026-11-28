"""Report the fixed three-run comparison; never label partial metrics final."""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work_dirs'
OUT = WORK / 'axis_balance_comparison_gpu123_20261024'
RUNS = [
    ('原始 IntraOrth full-train', WORK / 'transport_baseline_intraorth_fulltrain_axes_test5_20261019/train'),
    ('GPU 1：全量轴 + 原始 IntraOrth + 语义过滤', WORK / 'axisfix_filtered_originalintraorth_gpu1_20261024'),
    ('GPU 2：全量轴 + 现有 queue + 语义过滤', WORK / 'axisfix_filtered_existingqueue_gpu2_20261024'),
    ('GPU 3：全量轴 + 等配额 queue + 语义过滤', WORK / 'axisfix_filtered_equalquota_gpu3_20261024'),
]


def history(path):
    p = path / 'evaluation_history.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def latest_train(path):
    rows = []
    for log in sorted(path.glob('*.log.json')):
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('mode') == 'train':
                rows.append(row)
    return max(rows, key=lambda row: row.get('iter', -1)) if rows else None


def fmt(x):
    return '—' if x is None else f'{100*x:.2f}'


def main():
    lines = [
        '# 视觉轴修正与细类配额平衡：GPU 1 / 2 / 3', '',
        f'更新时间：{datetime.now().astimezone().isoformat(timespec="seconds")}', '',
        '目标为超过原始 IntraOrth；没有预先保证提升。三个新实验均使用语义过滤 domain ID，'
        '检测框不变，视觉轴直接复用全量粗类正样本的缓存，iteration 500 '
        'paired refresh 也使用全量粗类正样本。', '',
        '统一条件：SLIP_RS_L.pth 初始化；seed 3407；batch 4；AdamW lr 1e-5；'
        '1 epoch / 25545 iterations；Polyak 从 500 开始；同一 1070 张 test5。'
        'AP 是 IoU .50:.95，以下以百分数表示。', '',
        '## 实验目的与局限', '',
        '- GPU 1：恢复全量视觉轴并使用原始 IntraOrth；对历史 full-train baseline '
        '主要检验细域语义过滤的影响。',
        '- GPU 2：只把当前 C 的离线视觉轴与 paired refresh 正样本口径恢复为全量。'
        '与 C 同迭代对比用于检验轴统计覆盖范围。',
        '- GPU 3：在 GPU 2 基础上，全局每 batch 最多两个不同支持细域，每域最多四个'
        '历史对象，当前细域也最多四个；避免同一支持域重复拼接及大历史候选池。'
        '这是配额平衡，不是数据集采样频率或每类梯度完全均衡。',
        '- 三组保留各模式原有的首次有效 batch margin scale 标定，因此实际尺度可能不同；'
        '不能把差异仅归因于平衡。稀有细域的陈旧队列特征也仍是待检验因素。',
        '- 三组为单 seed 探索结果。当前 test5 同时用于周期评估与最佳权重选择，'
        '不能替代独立留出集的最终泛化结论，也不应按该测试集反复调参。', '',
        '## 当前状态与最新同口径指标', '',
        '| 实验 | 状态 | 当前训练 iteration | 最新评估 iteration | vehicle AP | ship AP | plane AP | macro AP |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    hist = {}
    diagnostics = {}
    for label, path in RUNS:
        hist[label] = history(path)
        h = hist[label][-1] if hist[label] else None
        train = latest_train(path)
        diagnostics[label] = train
        complete = (path / 'completed.json').exists()
        status = 'completed' if complete else ((path / 'status.txt').read_text().strip()
                  if (path / 'status.txt').exists() else 'unknown')
        values = h['metrics'] if h else {}
        lines.append('| ' + ' | '.join([label, status,
                     str(train.get('iter')) if train else '—',
                     str(h['iter']) if h else '—'] +
                     [fmt(values.get(c, {}).get('AP')) for c in ['vehicle', 'ship', 'plane', 'macro']]) + ' |')
    lines += ['', '未完成的行是中期结果，不能直接与 baseline 最终结果作训练预算相等的比较。', '',
              '## 最新训练诊断', '',
              '| 实验 | total loss | vehicle IntraOrth raw / 支持对象 | ship IntraOrth raw / 支持对象 | plane IntraOrth raw / 支持对象 |',
              '|---|---:|---:|---:|---:|']
    for label, _ in RUNS:
        row = diagnostics[label] or {}
        cells = [label, f"{row.get('loss'):.4f}" if row.get('loss') is not None else '—']
        for domain in ('vehicle', 'ship', 'plane'):
            raw = row.get(f'{domain}_dosl_intraorth_raw')
            support = row.get(f'{domain}_intraorth_queue_support_objects')
            raw_text = f'{raw:.4f}' if isinstance(raw, (int, float)) else '—'
            support_text = f'{support:.1f}' if isinstance(support, (int, float)) else '—'
            cells.append(f'{raw_text} / {support_text}')
        lines.append('| ' + ' | '.join(cells) + ' |')
    audit = json.loads((OUT / 'coarse_annotation_audit.json').read_text())
    filtered = next(item for item in audit['inputs']
                    if item['path'].endswith('intraorth_semantic_filtered_20261022/train.json'))
    counts = filtered['coarse_counts']
    fine = filtered['fine_labeled_counts']
    coverage = {name: 100 * fine[str(index)] / counts[str(index)]
                for index, name in enumerate(('vehicle', 'ship', 'plane'), 1)}
    lines += ['', '语义过滤训练标注中，仍保留全部粗类框，但可用于细类 IntraOrth 的框占比为：' +
              '；'.join(f'{name} {value:.2f}%' for name, value in coverage.items()) +
              '。标签覆盖率差异是域平衡的动机；它本身不能证明均衡队列会提升检测 AP。', '',
              '## 相同 iteration 的 macro AP', '',
              '| iteration | baseline | GPU 1 | GPU 2 | GPU 3 |', '|---:|---:|---:|---:|---:|']
    maps = [{h['iter']: h['all_AP'] for h in hist[label]} for label, _ in RUNS]
    steps = sorted(set().union(*(set(m) for m in maps[1:])))
    for step in steps:
        lines.append('| ' + ' | '.join([str(step)] + [fmt(m.get(step)) for m in maps]) + ' |')
    lines += ['', '## 完成后的大类分组 AP', '',
              '| 实验 | 分组 | vehicle AP | ship AP | plane AP | macro AP | macro Δ vs baseline（百分点） |',
              '|---|---|---:|---:|---:|---:|---:|']
    base = json.loads((RUNS[0][1] / 'metrics.json').read_text())['groups']
    for label, path in RUNS:
        p = path / 'metrics.json'
        if not p.exists() or (path != RUNS[0][1] and not (path / 'completed.json').exists()):
            continue
        groups = json.loads(p.read_text())['groups']
        for group in ['all', 'seen', 'unseen', 'coarse_only', 'intermediate']:
            g = groups[group]
            delta = 100 * (g['macro']['AP'] - base[group]['macro']['AP'])
            lines.append('| ' + ' | '.join([label, group] + [fmt(g[c]['AP']) for c in
                          ['vehicle', 'ship', 'plane', 'macro']] + [f'{delta:+.2f}']) + ' |')
    lines += ['', '## 原因假设与修正记录', '',
              '旧 C 同时改变了细域集合、离线视觉轴正样本和 paired refresh 对象。'
              '过滤轴排除了缺少可靠细域标签但有有效粗类框的正样本，形成分布偏差；'
              '这是可验证的机制假设，不能仅凭轴夹角证明造成 AP 下降。', '',
              '三个新实验直接复用 baseline 的 all_train_axes；没有覆盖旧 C 的轴文件。'
              'full_train_axes.py 的在线刷新已去掉 domain>=0 正样本筛选，并保留原全量 '
              'positive_images 归一化分母。coarse_annotation_audit.json 检验图像和检测标注相同。', '',
              'GPU 4 的 C 进程在修改前已加载代码并完成刷新，继续运行原实验；旧配置若重新'
              '启动会读取修改后的代码，复现时必须使用对应源码快照。', '',
              '配置、experiment.json、源码快照和 train.log 均位于各实验目录。'
              '三组完成后启动器自动更新本报告；运行中可执行 '
              '`python transport_migration/report_axis_balance_20261024.py` 更新。', '']
    OUT.mkdir(exist_ok=True)
    target = OUT / 'comparison.md'
    tmp = target.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(target)
    print(target)


if __name__ == '__main__':
    main()
