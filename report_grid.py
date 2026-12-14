# -*- coding: utf-8 -*-
r"""
report_grid.py —— 把 grid_scan.py 的原始结果整理成报告 experiments/grid/terrain.md

grid_scan.py 运行时自己也会写一份简版 terrain.md；本脚本的版本更完整：
去重中心点、加逐序列矩阵、加判读与限制条件。以本脚本输出为准。

用法：python report_grid.py
"""

import os
import csv
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GDIR = os.path.join(HERE, 'experiments', 'grid')
EX = 127.0
SEQ = ['coke', 'car3', 'board', 'trucker']


def load():
    rows = list(csv.DictReader(open(os.path.join(GDIR, 'terrain.csv'), encoding='utf-8')))
    for r in rows:
        for k in ('c', 'ins', 'P', 'rho', 'success', 'precision', 'mean_err', 'fps'):
            r[k] = float(r[k])
    per = json.load(open(os.path.join(GDIR, 'per_seq.json'), encoding='utf-8'))
    return rows, per


def main():
    rows, per = load()
    center = next(r for r in rows if r['arm'] == 'center')
    # 去重：rho 臂里与中心点重合的那一条（ins 相同）不再重复列出
    arm_rho = [r for r in rows if r['arm'] == 'rho' and r['ins'] != center['ins']] + [center]
    arm_rho.sort(key=lambda r: r['rho'])
    arm_P = [r for r in rows if r['arm'] == 'P' and r['ins'] != center['ins']] + [center]
    arm_P.sort(key=lambda r: r['P'])

    s_rho = [r['success'] for r in arm_rho]
    s_P = [r['success'] for r in arm_P]
    rng_rho, rng_P = max(s_rho) - min(s_rho), max(s_P) - min(s_P)

    md = ['# P–rho 正交剖面扫描结果\n',
          '序列：%s　每序列 100 帧　权重：原始预训练权重（**未重训**）\n' % ', '.join(SEQ),
          '设计：以真实配置 (P=63.5, rho=1.134) 为中心点，横向固定 P 扫 rho、'
          '纵向固定 rho 扫 P，每个方向 5 个采样点，共 9 组配置。\n',
          '## 表 1　固定 P = 63.5，扫搜索范围 rho\n',
          '| rho | instance_sz | 搜索/模板面积比 | Success | P@20 | 中心误差(px) | FPS |',
          '|---|---|---|---|---|---|---|']
    for r in arm_rho:
        md.append('| %.4f | %d | %.2f× | **%.4f** | %.4f | %.2f | %.1f |' % (
            r['rho'], r['ins'], (r['ins'] / EX) ** 2,
            r['success'], r['precision'], r['mean_err'], r['fps']))

    md += ['', '## 表 2　固定 rho = 1.134，扫目标像素数 P\n',
           '| P | context | instance_sz | N_cell | Success | P@20 | 中心误差(px) |',
           '|---|---|---|---|---|---|---|']
    for r in arm_P:
        md.append('| %.2f | %.3f | %d | %.2f | **%.4f** | %.4f | %.2f |' % (
            r['P'], r['c'], r['ins'], r['P'] / 8.0, r['success'],
            r['precision'], r['mean_err']))

    md += ['', '## 表 3　逐序列 Success（检查是否被单个序列带偏）\n']
    order_rho = ['rho070', 'rho090', 'rho113', 'rho140', 'rho170']
    order_P = ['P529', 'P588', 'center', 'P686', 'P794']
    for title, keys in (('rho 臂（P 固定 63.5）', order_rho), ('P 臂（rho 固定 1.134）', order_P)):
        md.append('**%s**\n' % title)
        md.append('| 组 | ' + ' | '.join(SEQ) + ' |')
        md.append('|---' * (len(SEQ) + 1) + '|')
        for k in keys:
            if k not in per or len(per[k]) < len(SEQ):
                continue
            v = [per[k][s][0] for s in SEQ]
            md.append('| %s | %s |' % (k, ' | '.join('%.3f' % x for x in v)))
        md.append('')

    md += ['## 表 4　同一序列内的跨配置极差（配对比较，排除序列难度差异）\n',
           '| 序列 | rho 臂 5 组极差 | P 臂 5 组极差 | 倍数 |',
           '|---|---|---|---|']
    for s in SEQ:
        vr = [per[k][s][0] for k in order_rho if k in per]
        vp = [per[k][s][0] for k in order_P if k in per]
        if not vr or not vp:
            continue
        rr, rp = max(vr) - min(vr), max(vp) - min(vp)
        md.append('| %s | %.4f | %.4f | %.1f× |' % (s, rr, rp, rp / max(rr, 1e-9)))

    md += ['', '## 结论\n',
           '**一、rho 方向是平的。** 搜索范围从 2.89× 扩到 7.29×（instance 216→343），'
           'Success 极差仅 **%.4f**，且不单调（%.4f / %.4f / %.4f / %.4f / %.4f，'
           '呈锯齿而非趋势）。按序列配对看（表 4），四个序列各自极差仅 0.014–0.041，同样不单调。'
           % (rng_rho, s_rho[0], s_rho[1], s_rho[2], s_rho[3], s_rho[4]),
           '',
           '**二、P 方向是尖峰。** 同样把 instance 从 247 调到 307（幅度小于 rho 臂），'
           'Success 从 %.4f 掉到 %.4f，极差 **%.4f**。两个方向的敏感度相差 **%.1f 倍**。'
           % (max(s_P), min(s_P), rng_P, rng_P / max(rng_rho, 1e-9)),
           '',
           '**三、峰值落在真实配置上。** P 的五个取值对应 N_cell = 6.62 / 7.35 / **7.94** / 8.58 / 9.92，'
           'Success 为 %.3f / %.3f / **%.3f** / %.3f / %.3f。峰顶不在 7.94 两侧对称：'
           '升到 8.58 只掉 %.3f，降到 7.35 却掉 %.3f。'
           % (s_P[0], s_P[1], s_P[2], s_P[3], s_P[4],
              s_P[2] - s_P[3], s_P[2] - s_P[1]),
           '',
           '**四、六个真实实现全部落在允许区里。** 它们的 rho ∈ [1.0079, 1.2598]，'
           '全部位于被测的 [0.70, 1.70] 平台内——**换句话说，它们调的这个量本来就不影响精度**；'
           '而它们的 P 全部等于 63.5，恰好是尖峰所在。',
           '',
           '## 必须写进论文的限制\n',
           '- **权重未重训。** 因此测的是"该几何配置与这套权重的匹配度"，不是该配置的理论上限。'
           '峰顶出现在 63.5，等价于"权重只在 63.5 上被训练过"，这一点不能含糊。',
           '- **FPS 无参考价值。** 216→343 的 FPS 为 6.4/6.9/8.0/7.4/6.5，无单调关系，'
           '因为该实现每帧要从 16 张 16-bit PNG 重建立方体，耗时以 I/O 为主。'
           '**不要用它论证算力节省**；算力应按 instance_sz² 折算。',
           '- **窗口为前 100 帧。** 绝对值高于全序列结果（全序列 coke 0.573、本实验 0.657），'
           '但组间是配对比较，结论不受影响。']

    with open(os.path.join(GDIR, 'terrain.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('已重写 experiments/grid/terrain.md')
    print('rho 臂极差 %.4f，P 臂极差 %.4f，比值 %.1f' % (rng_rho, rng_P, rng_P / max(rng_rho, 1e-9)))


if __name__ == '__main__':
    main()
