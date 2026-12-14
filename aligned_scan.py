# -*- coding: utf-8 -*-
r"""
aligned_scan.py —— 全对齐档位的正交重扫（修正响应图未对齐的混淆）

为什么要重扫
------------
grid_scan.py 里的 instance_sz 由 ins = round(127 + 2*rho*P) 反解得到，
多数取值使 (ins-127) 不能被 8 整除，例如 283 → 156/8=19.5。
此时 `response_sz = (ins-127)//8+1` 会把最后半格丢掉，锚框网格相对图像中心
偏移半格。实测这一偏移本身就能造成约 5 个点的差异（ins=279 得 0.7727，
ins=283 得 0.7233，几何几乎相同）。

因此本脚本只使用满足 (ins-127)%8==0 的档位，把"响应图对齐"这个变量固定住。

两条臂
------
P 臂：rho 固定 ≈1.134，只让 P 变 → 用于定位"平台边界"和"悬崖位置"
    ins   231   271   279   287   295   303   343
    P     45.9  63.5  67.0  70.5  74.1  77.6  95.2

rho 臂：c 固定 0.5（P 恒为 63.5），只让 ins 变 → 用于确认搜索范围无影响
    ins   215   239   271   303   343
    rho   0.693 0.882 1.134 1.386 1.701

用法：python aligned_scan.py
"""

import os
import sys
import csv
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, 'experiments')
GDIR = os.path.join(EXP, 'grid')
SEQ = 'coke,car3,board,trucker'
FRAMES = 100

# (name, context, instance_sz)  —— context 由 rho=1.134 反解，保证只变 P
P_ARM = [
    ('p46', 0.8848, 231),
    ('p63', 0.5001, 271),
    ('p67', 0.4480, 279),
    ('p70', 0.4007, 287),
    ('p74', 0.3570, 295),
    ('p78', 0.3183, 303),
    ('p95', 0.1668, 343),
]

# (name, instance_sz) —— c 固定 0.5，P 恒 63.5
RHO_ARM = [('rho069', 215), ('rho088', 239), ('rho113', 271),
           ('rho139', 303), ('rho170', 343)]


def run(ins, ctx, tag):
    js = os.path.join(EXP, 'summary_baseline_%s.json' % tag)
    if os.path.exists(js):
        try:
            d = json.load(open(js, encoding='utf-8'))
            if len(d) >= 4:
                print('[跳过] %s' % tag, flush=True)
                return d
        except Exception:
            pass
    cmd = [sys.executable, 'run_v1.py', '--variant', 'baseline',
           '--seq', SEQ, '--max_frames', str(FRAMES),
           '--context', str(ctx), '--instance_sz', str(ins),
           '--tag', tag, '--overwrite']
    print('$ %s' % ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    if p.returncode != 0:
        print('!! 失败\n' + p.stdout[-2000:] + p.stderr[-2000:], flush=True)
        return None
    return json.load(open(js, encoding='utf-8'))


def summarize(d):
    return (sum(r['success'] for r in d) / len(d),
            sum(r['mean_err'] for r in d) / len(d))


def main():
    rows = []
    for name, ctx, ins in P_ARM:
        tag = 'al_%s' % name
        d = run(ins, ctx, tag)
        if not d:
            continue
        s, e = summarize(d)
        P = 127.0 / (1 + 2 * ctx)
        rho = (1 + 2 * ctx) * (ins - 127) / 254.0
        rows.append(dict(arm='P', name=name, ins=ins, ctx=ctx, P=P, rho=rho,
                         resp=(ins - 127) // 8 + 1, N_cell=P / 8.0,
                         success=s, mean_err=e,
                         per_seq={r['seq']: r['success'] for r in d}))
        print('    %s ins=%d P=%.2f N_cell=%.2f Succ=%.4f err=%.2f' % (
            name, ins, P, P / 8, s, e), flush=True)

    for name, ins in RHO_ARM:
        tag = 'al_%s' % name
        d = run(ins, 0.5, tag)
        if not d:
            continue
        s, e = summarize(d)
        rows.append(dict(arm='rho', name=name, ins=ins, ctx=0.5, P=63.5,
                         rho=(ins - 127) / 127.0, resp=(ins - 127) // 8 + 1,
                         N_cell=63.5 / 8.0, success=s, mean_err=e,
                         per_seq={r['seq']: r['success'] for r in d}))
        print('    %s ins=%d rho=%.3f Succ=%.4f err=%.2f' % (
            name, ins, (ins - 127) / 127.0, s, e), flush=True)

    os.makedirs(GDIR, exist_ok=True)
    with open(os.path.join(GDIR, 'aligned.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'name', 'ins', 'ctx', 'P', 'rho',
                                          'resp', 'N_cell', 'success', 'mean_err'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    json.dump(rows, open(os.path.join(GDIR, 'aligned.json'), 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)

    pa = [r for r in rows if r['arm'] == 'P']
    ra = [r for r in rows if r['arm'] == 'rho']
    md = ['# 全对齐档位正交重扫（W0 原始权重，4 序列 × 100 帧）\n',
          '所有档位满足 (instance_sz − 127) % 8 == 0，响应图与输入严格对齐。\n',
          '## P 臂：rho ≈ 1.134 固定，只改目标像素数\n',
          '| P | N_cell | context | instance | 响应图 | Success | 中心误差 |',
          '|---|---|---|---|---|---|---|']
    for r in pa:
        md.append('| %.2f | %.2f | %.4f | %d | %d×%d | **%.4f** | %.2f |' % (
            r['P'], r['N_cell'], r['ctx'], r['ins'], r['resp'], r['resp'],
            r['success'], r['mean_err']))
    md += ['', '## rho 臂：P = 63.5 固定，只改搜索范围\n',
           '| rho | instance | 搜索/模板面积比 | 响应图 | Success | 中心误差 |',
           '|---|---|---|---|---|---|']
    for r in ra:
        md.append('| %.3f | %d | %.2f× | %d×%d | **%.4f** | %.2f |' % (
            r['rho'], r['ins'], (r['ins'] / 127.0) ** 2, r['resp'], r['resp'],
            r['success'], r['mean_err']))
    if pa:
        sP = [r['success'] for r in pa]
        best = max(pa, key=lambda r: r['success'])
        md += ['', '## 判读\n',
               '- P 臂极差 **%.4f**，峰值在 P=%.2f（N_cell=%.2f）' % (
                   max(sP) - min(sP), best['P'], best['N_cell'])]
    if ra:
        sr = [r['success'] for r in ra]
        md.append('- rho 臂极差 **%.4f**（搜索面积 %.2f× → %.2f×）' % (
            max(sr) - min(sr), (ra[0]['ins'] / 127.0) ** 2, (ra[-1]['ins'] / 127.0) ** 2))
    with open(os.path.join(GDIR, 'aligned.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('\n' + '\n'.join(md))
    print('\n已写出 experiments/grid/aligned.md / .csv / .json')


if __name__ == '__main__':
    main()
