# -*- coding: utf-8 -*-
"""
结果汇总与对比
==============

读取 `experiments/results/<tag>/<seq>.txt`，输出：
1. 每个 tag 的全量指标（序列级平均 AUC / P@20 / meanErr）
2. 多 tag 的逐序列对比表
3. 按目标尺度分组的对比（小目标是否真的受益，这是 SCRA 的核心证据）

用法
----
    python eval_report.py ft_base hi96 --ref baseline
    python eval_report.py ft_base hi96 --ref baseline --csv out.csv
"""

import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image

import _bootstrap      # noqa: E402,F401  (must precede siambag / HyperTools / got10k)

from got10k.datasets import HOT2022
from got10k.utils.metrics import center_error, rect_iou
from HyperTools import X2Cube

DATA_ROOT = _bootstrap.data_root()
EXP_ROOT = './experiments'
_CACHE = {}


def _seq_meta():
    """缓存每个测试序列的 (W, H, anno, 首帧目标面积)。"""
    if _CACHE:
        return _CACHE
    ds = HOT2022(DATA_ROOT, subset='test', sub_dir='HSI', check_integrity=False)
    for s in ds.seq_names:
        imgs, anno = ds[ds.seq_names.index(s)]
        cube = X2Cube(np.array(Image.open(imgs[0])))
        H, W = cube.shape[0], cube.shape[1]
        _CACHE[s] = dict(W=W, H=H, anno=anno.astype(np.float64),
                         area0=float(anno[0, 2] * anno[0, 3]))
    return _CACHE


def eval_tag(tag):
    meta = _seq_meta()
    rows = {}
    for s, m in meta.items():
        p = os.path.join(EXP_ROOT, 'results', tag, '%s.txt' % s)
        if not os.path.exists(p):
            continue
        b = np.loadtxt(p, delimiter=',')
        if b.ndim == 1:
            b = b[None, :]
        n = min(len(b), len(m['anno']))
        if n < 2:
            continue
        bb = b[1:n].copy()
        gg = m['anno'][1:n].copy()
        iou = rect_iou(bb, gg, bound=(m['W'], m['H']))
        err = center_error(bb, gg)
        rows[s] = dict(auc=float(np.mean([(iou >= t).mean()
                                          for t in np.arange(0, 1.01, 0.05)])),
                       p20=float(np.mean(err <= 20)),
                       err=float(err.mean()),
                       n=int(n), area=m['area0'])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--ref', default='baseline')
    ap.add_argument('--csv', default='')
    args = ap.parse_args()

    data = {t: eval_tag(t) for t in args.tags}
    if args.ref and args.ref not in data:
        data[args.ref] = eval_tag(args.ref)

    # ---------- 1. 汇总 ----------
    print('=' * 84)
    print('%-22s %6s %9s %9s %9s %9s' % ('tag', 'seqs', 'AUC', 'P@20', 'meanErr', 'dAUC'))
    print('-' * 84)
    ref_rows = data.get(args.ref, {})
    for t in args.tags:
        r = data[t]
        if not r:
            print('%-22s  (无结果)' % t)
            continue
        common = [s for s in r if s in ref_rows] if ref_rows else list(r)
        auc = np.mean([r[s]['auc'] for s in r])
        p20 = np.mean([r[s]['p20'] for s in r])
        err = np.mean([r[s]['err'] for s in r])
        d = (np.mean([r[s]['auc'] for s in common]) -
             np.mean([ref_rows[s]['auc'] for s in common])) if ref_rows and common else float('nan')
        print('%-22s %6d %9.4f %9.4f %9.3f %+9.4f' % (t, len(r), auc, p20, err, d))

    # ---------- 2. 按目标尺度分组 ----------
    print()
    print('按首帧目标面积分组（SCRA 的核心证据：小目标是否受益）')
    print('-' * 84)
    groups = [(0, 1024, '小 <1024px'), (1024, 4096, '中 1024-4096'),
              (4096, 10 ** 9, '大 >4096px')]
    hdr = '%-16s' % '组'
    for t in args.tags:
        hdr += ' %10s' % t[:10]
    if args.ref and args.ref not in args.tags:
        hdr += ' %10s' % ('ref:' + args.ref[:7])
    print(hdr)
    for lo, hi, name in groups:
        line = '%-16s' % name
        for t in args.tags:
            r = data[t]
            v = [r[s]['auc'] for s in r if lo <= r[s]['area'] < hi]
            line += ' %10.4f' % (np.mean(v) if v else float('nan'))
        if args.ref and args.ref not in args.tags:
            rr = data[args.ref]
            v = [rr[s]['auc'] for s in rr if lo <= rr[s]['area'] < hi]
            line += ' %10.4f' % (np.mean(v) if v else float('nan'))
        print(line)

    # ---------- 3. 逐序列对比 ----------
    base = args.tags[0]
    others = args.tags[1:]
    if others:
        print()
        print('逐序列 AUC（对照 %s）' % base)
        print('-' * 84)
        print('%-14s %8s %8s' % ('seq', base[:8], ''), end='')
        for t in others:
            print(' %10s' % t[:10], end='')
        print()
        deltas = {t: [] for t in others}
        for s in sorted(data[base], key=lambda x: data[base][x]['auc']):
            if data[base][s]['area'] < 1024:
                mark = '*'
            else:
                mark = ' '
            print('%-14s %8.4f%s' % (s, data[base][s]['auc'], mark), end='')
            for t in others:
                if s in data[t]:
                    print(' %10.4f' % data[t][s]['auc'], end='')
                    deltas[t].append(data[t][s]['auc'] - data[base][s]['auc'])
                else:
                    print(' %10s' % '-', end='')
            print()
        print('-' * 84)
        print('%-14s %8s ' % ('平均增幅', ''), end='')
        for t in others:
            print(' %+10.4f' % (np.mean(deltas[t]) if deltas[t] else float('nan')), end='')
        print()
        for t in others:
            d = np.array(deltas[t])
            if len(d):
                print('  %-14s 涨 %2d / 跌 %2d / 平 %2d' %
                      (t, (d > 0.002).sum(), (d < -0.002).sum(),
                       ((d >= -0.002) & (d <= 0.002)).sum()))
        print('  注：序列名后带 * 表示首帧目标面积 <1024px（小目标）')

    # ---------- CSV ----------
    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['seq', 'area0'] + ['%s_auc' % t for t in args.tags])
            for s in sorted(_CACHE):
                row = [s, '%.0f' % _CACHE[s]['area0']]
                for t in args.tags:
                    row.append('%.4f' % data[t][s]['auc'] if s in data[t] else '')
                w.writerow(row)
        print('\n已写 %s' % args.csv)


if __name__ == '__main__':
    main()
