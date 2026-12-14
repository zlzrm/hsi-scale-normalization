# -*- coding: utf-8 -*-
r"""
grid_scan.py —— P–rho 正交剖面扫描（精度地形图的十字剖面）

设计
----
目标：判定 SiamBAG 的精度在 (P, rho) 平面上的形状。
- 横向臂：固定 P = 63.5，扫 rho（0.70 / 0.90 / 1.134 / 1.40 / 1.70）
- 纵向臂：固定 rho = 1.134，扫 P（52.92 / 58.80 / 63.50 / 68.65 / 79.38）
两条臂共用中心点 (63.5, 1.134)，故共 9 组配置。每个方向 5 个采样点。

为什么不用 3x3 全网格：采样点只有 3 个，看不出"陡"还是"平"的差别；
十字剖面在同一成本下把每个方向的采样密度提高到 5 点，且两条剖面可以直接
画成"精度 vs P"和"精度 vs rho"两张一维曲线，比热力图更容易读。

注意
----
- 全部使用未重训的原始权重，只改 (context, instance_sz)，因此测的是
  "几何配置与权重的匹配程度"，不是"该配置的理论上限"。
- 未重训是刻意的：本研究的问题就是"能不能不动权重就改善"。
- 结果落盘 experiments/grid/，不覆盖既有实验。

用法
----
    python grid_scan.py                 # 默认 3 序列 x 100 帧
    python grid_scan.py --frames 60     # 更快
"""

import os
import sys
import csv
import json
import argparse
import numpy as np

import run_v1 as rv

OUT_DIR = os.path.join(rv.EXP_ROOT, 'grid')
DEFAULT_SEQS = ['coke', 'car3', 'board']   # baseline P@20 = 0.90 / 0.91 / 0.88，未饱和
DEFAULT_FRAMES = 100

# ---------------------------------------------------------------- 配置生成
EX, C0, RHO0 = 127.0, 0.5, (271 - 127) / 127.0    # 基线：P=63.5, rho=1.1339


def P_of(c):
    return EX / (1.0 + 2.0 * c)


def c_of(P):
    return (EX / P - 1.0) / 2.0


def ins_of(P, rho):
    """由 (P, rho) 反解 instance_sz：ins = EX + 2*rho*P"""
    return int(round(EX + 2.0 * rho * P))


def build_configs():
    cfgs = []
    # ---- 横向臂：P 固定，扫 rho ----
    for rho in [0.70, 0.90, RHO0, 1.40, 1.70]:
        ins = ins_of(63.5, rho)
        cfgs.append(dict(arm='rho', c=C0, ins=ins, tag='rho%03d' % round(rho * 100)))
    # ---- 纵向臂：rho 固定，扫 P（去掉与横向臂重合的中心点）----
    for P in [52.92, 58.80, 68.65, 79.38]:
        c = c_of(P)
        ins = ins_of(P, RHO0)
        cfgs.append(dict(arm='P', c=round(c, 4), ins=ins, tag='P%03d' % round(P * 10)))
    # ---- 中心点 ----
    cfgs.append(dict(arm='center', c=C0, ins=ins_of(63.5, RHO0), tag='center'))
    for cfg in cfgs:
        cfg['P'] = P_of(cfg['c'])
        cfg['rho'] = (cfg['ins'] - EX) / (2.0 * cfg['P'])
    return cfgs


def mk_args(frames, subset='test'):
    """复用 run_v1 的默认值，避免两处默认值不一致。"""
    old = sys.argv
    sys.argv = ['grid_scan', '--variant', 'baseline',
                '--max_frames', str(frames), '--subset', subset,
                '--overwrite']
    try:
        args = rv.parse_args()
    finally:
        sys.argv = old
    args.small_hack = False        # 必须关：否则小目标序列会被改成 287，污染变量
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=DEFAULT_FRAMES)
    ap.add_argument('--seqs', default=','.join(DEFAULT_SEQS))
    args_cmd = ap.parse_args()

    seqs = [s.strip() for s in args_cmd.seqs.split(',') if s.strip()]
    cfgs = build_configs()
    base = mk_args(args_cmd.frames)

    print('=' * 92)
    print('P–rho 正交剖面扫描 | 序列=%s | 每序列 %d 帧 | 配置数=%d'
          % (','.join(seqs), args_cmd.frames, len(cfgs)))
    print('%-8s %5s %5s %7s %7s' % ('arm', 'c', 'ins', 'P', 'rho'))
    for cfg in cfgs:
        print('%-8s %5.3f %5d %7.2f %7.4f' % (cfg['arm'], cfg['c'], cfg['ins'], cfg['P'], cfg['rho']))
    print('=' * 92)

    rows = []
    for cfg in cfgs:
        args = mk_args(args_cmd.frames)
        args.context = cfg['c']
        args.instance_sz = cfg['ins']
        args.tag = 'grid_' + cfg['tag']
        tag_dir = args.variant + '_' + args.tag
        succs, precs, errs, fpss = [], [], [], []
        for s in seqs:
            r = rv.run_one(args, s, tag_dir)
            if r is None:
                print('  [跳过]', s, cfg['tag'])
                continue
            succs.append(r['success'])
            precs.append(r['precision'])
            errs.append(r['mean_err'])
            fpss.append(r['fps'])
        if not succs:
            continue
        row = dict(arm=cfg['arm'], tag=cfg['tag'], c=cfg['c'], ins=cfg['ins'],
                   P=cfg['P'], rho=cfg['rho'],
                   success=float(np.mean(succs)), precision=float(np.mean(precs)),
                   mean_err=float(np.mean(errs)), fps=float(np.mean(fpss)),
                   n_seq=len(succs))
        rows.append(row)
        print('>> %-6s ins=%3d  P=%5.2f rho=%.4f | Succ=%.4f P@20=%.4f err=%.2f fps=%.1f'
              % (cfg['tag'], cfg['ins'], cfg['P'], cfg['rho'],
                 row['success'], row['precision'], row['mean_err'], row['fps']))

    if not rows:
        print('无结果。')
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'terrain.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(OUT_DIR, 'terrain.json'), 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)

    # ---------------- 两条剖面（按 ins 去重，中心点会被两条臂同时纳入） ----------------
    center = next((r for r in rows if r['arm'] == 'center'), None)

    def dedupe(pool, key):
        out, seen = [], set()
        for r in sorted(pool, key=key):
            if r['ins'] in seen:
                continue
            seen.add(r['ins'])
            out.append(r)
        return out

    arm_rho = dedupe([r for r in rows if r['arm'] == 'rho'] + ([center] if center else []),
                     key=lambda r: r['rho'])
    arm_P = dedupe([r for r in rows if r['arm'] == 'P'] + ([center] if center else []),
                   key=lambda r: r['P'])

    md = ['# P–rho 正交剖面扫描\n',
          '序列：%s　每序列 %d 帧　权重：原始预训练（未重训）\n' % (
              ', '.join(seqs), args_cmd.frames),
          '## 剖面一　固定 P = 63.5，扫 rho（搜索范围）\n',
          '| rho | instance_sz | 搜索/模板面积比 | Success | P@20 | 中心误差 | FPS |',
          '|---|---|---|---|---|---|---|']
    for r in arm_rho:
        md.append('| %.4f | %d | %.2f× | **%.4f** | %.4f | %.2f | %.1f |' % (
            r['rho'], r['ins'], (r['ins'] / EX) ** 2, r['success'],
            r['precision'], r['mean_err'], r['fps']))

    md += ['', '## 剖面二　固定 rho = 1.134，扫 P（目标像素数）\n',
           '| P | context | instance_sz | N_cell | Success | P@20 | 中心误差 | FPS |',
           '|---|---|---|---|---|---|---|---|']
    for r in arm_P:
        md.append('| %.2f | %.3f | %d | %.2f | **%.4f** | %.4f | %.2f | %.1f |' % (
            r['P'], r['c'], r['ins'], r['P'] / 8.0, r['success'],
            r['precision'], r['mean_err'], r['fps']))

    s_rho = [r['success'] for r in arm_rho]
    s_P = [r['success'] for r in arm_P]
    md += ['', '## 判读\n',
           '- rho 方向 Success 极差：**%.4f**（%.4f → %.4f）' % (max(s_rho) - min(s_rho), min(s_rho), max(s_rho)),
           '- P 方向 Success 极差：**%.4f**（%.4f → %.4f）' % (max(s_P) - min(s_P), min(s_P), max(s_P)),
           '- 比值：P 方向的敏感度是 rho 方向的 **%.1f 倍**' % (
               (max(s_P) - min(s_P)) / max(max(s_rho) - min(s_rho), 1e-9))]
    with open(os.path.join(OUT_DIR, 'terrain.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    print('\n' + '\n'.join(md[-5:]))
    print('\n已写出: experiments/grid/terrain.md / .csv / .json')


if __name__ == '__main__':
    main()
