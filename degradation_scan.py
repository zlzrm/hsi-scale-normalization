# -*- coding: utf-8 -*-
r"""
degradation_scan.py —— 合成分辨率退化实验（Synthetic Resolution Degradation）

目的
----
前面的剖面实验只改了"归一化尺寸"（P、instance_sz），但**没有改变目标携带的真实信息量**：
无论 P 是多少，网络总是把裁剪块缩放到 127×127 再送进骨干。因此剖面实验回答的是
"归一化格子数变了对不对"，回答不了"真实像素数变了对不对"。

本实验把这两个量彻底分开：

    把高光谱立方体在空间上按 s 倍重采样，GT 框同步乘 s，
    于是 P = 63.5、N_cell = 7.94、instance_sz = 271 全部保持不变，
    唯一变化的是**目标在原始数据里占多少真实像素**。

于是得到 Success 对 P_real 的曲线：
    - 若 s < 1 掉点、s > 1 不动  → 网络丢弃了 63.5 像素以上的信息（信息饱和）
    - 若整条曲线都平            → 真实分辨率在这个区间内不是约束
    - 若 s > 1 也涨             → 归一化环节确实丢了信息，提高输入分辨率有收益

s = 1.0 是与 aligned_scan 的 p63 完全相同的路径，用来做逐位一致性校验
（必须复现 0.7506 的均值；对不上说明重采样管线引入了额外变量）。

实现要点
--------
1. 立方体重采样在 `X2Cube` 之后做（mosaic 是 4×4 交错采样，直接缩放会破坏结构）。
2. s = 1.0 严格跳过 resize，保证与既有结果逐位一致。
3. 帧构造复刻 `HyperTools.getHsiFrameEx`（含 uint8 量化 + PIL RGB 转换），
   否则 s = 1.0 也会有细微差异。
4. 评测时 bound 与框、GT 一起缩，Success(IoU) 与归一化中心误差都是尺度不变的。

用法
----
    python degradation_scan.py                       # 8 档 × 4 序列 × 100 帧
    python degradation_scan.py --scales 0.5,1.0,2.0  # 只跑三档
    python degradation_scan.py --frames 60 --seqs coke
"""

from __future__ import absolute_import, print_function

import os
import sys
import json
import time
import argparse

import numpy as np
import cv2
from PIL import Image
import torch
from torch.autograd import Variable

import _bootstrap      # noqa: E402,F401  (must precede siambag / HyperTools / got10k)

from HyperTools import X2Cube, x_transforms, _split_Channel, _get_channel_model
from got10k.datasets import HOT2022
from got10k.utils.metrics import rect_iou, center_error
from siambag import TrackerSiamBAG

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = _bootstrap.data_root()
NET_PATH = './pretrained/siamrpn/model.pth'
CHANNEL_MODEL = './pretrained/final_whisper_35_videos_channel.pth'
OUT_DIR = os.path.join(HERE, 'experiments', 'grid')

DEFAULT_SCALES = [0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.60, 2.00]
DEFAULT_SEQS = ['coke', 'car3', 'board', 'trucker']


# --------------------------------------------------------------------------
# 帧构造：从立方体直接得到 6 张伪彩图（复刻 getHsiFrameEx 的后半段）
# --------------------------------------------------------------------------
def frames_from_cube(cube):
    """cube: (H, W, B) float32 -> (list of (H,W,3) uint8 RGB, order_weight, order)"""
    exemplar_img = x_transforms(cube)[None, :, :, :]
    var = Variable(exemplar_img)
    model = _get_channel_model(CHANNEL_MODEL)
    with torch.no_grad():
        _, orderY = model(var)                       # (1,B), (1,B)
    order = orderY[1]
    order_weight = orderY[0]

    groups = _split_Channel(var, order)              # 6 个 (1,3,H,W)
    imgs = []
    for g in groups:
        arr = g[0].detach().numpy().transpose(1, 2, 0)   # (H,W,3) float32
        # 复刻 Tracker.track 的量化与 PIL 往返，保证与既有实验同一条路径
        imgs.append(np.asarray(Image.fromarray(arr.astype('uint8')).convert('RGB')))
    return imgs, order_weight, order


def resize_cube(cube, s):
    """空间重采样；s == 1 时严格透传（保证与 aligned_scan 逐位一致）"""
    if abs(s - 1.0) < 1e-9:
        return cube
    H, W = cube.shape[:2]
    nH, nW = max(8, int(round(H * s))), max(8, int(round(W * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    # cv2.resize 只支持 <=4 通道，逐波段处理
    out = np.empty((nH, nW, cube.shape[2]), dtype=cube.dtype)
    for b in range(cube.shape[2]):
        out[:, :, b] = cv2.resize(cube[:, :, b], (nW, nH), interpolation=interp)
    return out


# --------------------------------------------------------------------------
# 评测（与 run_v1.eval_sequence 完全一致）
# --------------------------------------------------------------------------
def eval_sequence(boxes, anno, bound):
    b, g = boxes[1:], anno[1:]
    n = min(len(b), len(g))
    b, g = b[:n], g[:n]
    ious = rect_iou(b, g, bound=bound)
    errs = center_error(b, g)
    success = float(np.mean([(ious >= t).mean() for t in np.arange(0, 1.01, 0.05)]))
    precision = float(np.mean(errs <= 20))
    return precision, success, float(np.mean(errs))


# --------------------------------------------------------------------------
# 单 (序列, 尺度) 跟踪
# --------------------------------------------------------------------------
def track_one(cubes, cubes_meta, anno, s, context, instance_sz, min_target_sz=10):
    """cubes: 已按 s 重采样好的立方体列表；返回跟踪框"""
    n = len(cubes)
    boxes = np.zeros((n, 4))
    boxes[0] = anno[0] * s

    tracker = TrackerSiamBAG(
        net_path=NET_PATH,
        variant='baseline',
        seq_name='degrade',
        gjr_log=None,
        instance_sz=instance_sz,
        context=context,
        small_hack=False,
        scale_factors='',
        rebuild_enable=True,
        min_target_sz=min_target_sz,
    )

    for f in range(n):
        imgs, order_weight, order = frames_from_cube(cubes[f])
        if f == 0:
            tracker.init(imgs, anno[0] * s, hsi_cube=cubes[f],
                         order_weight=order_weight, order=order)
        else:
            boxes[f, :] = tracker.update(imgs, order_weight, None, f, boxes,
                                         hsi_cube=cubes[f], order=order)
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default=','.join(str(x) for x in DEFAULT_SCALES))
    ap.add_argument('--seqs', default=','.join(DEFAULT_SEQS))
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--context', type=float, default=0.5)
    ap.add_argument('--instance_sz', type=int, default=271)
    ap.add_argument('--min_target_sz', type=float, default=10,
                    help='目标尺寸下限（原实现写死 10px）；缩到 10px 以下时会人为放大预测框')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    scales = [float(x) for x in args.scales.split(',') if x.strip()]
    seqs = [x.strip() for x in args.seqs.split(',') if x.strip()]

    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    json_path = os.path.join(OUT_DIR, 'degrade.json')
    rows = []
    if os.path.exists(json_path) and not args.overwrite:
        try:
            rows = json.load(open(json_path, encoding='utf-8'))
        except Exception:
            rows = []

    ds = HOT2022(DATA_ROOT, subset='test', sub_dir='HSI', check_integrity=False)

    for seq in seqs:
        idx = ds.seq_names.index(seq)
        img_files, anno = ds[idx]
        if args.frames > 0:
            img_files = img_files[:args.frames]
            anno = anno[:args.frames]
        n = len(img_files)

        print('=' * 78, flush=True)
        print('[%s] %d 帧，原生目标 %.1f×%.1f px' % (
            seq, n, np.mean(anno[:, 2]), np.mean(anno[:, 3])), flush=True)

        # 原生立方体只解一次，后续各尺度从缓存重采样（省 8 倍读盘）
        t0 = time.time()
        cubes0 = [X2Cube(np.array(Image.open(f))).astype(np.float32) for f in img_files]
        H, W = cubes0[0].shape[:2]
        print('  立方体缓存完成 %d×%d×%d  [%.1fs]' % (H, W, cubes0[0].shape[2], time.time() - t0), flush=True)

        for s in scales:
            key = dict(seq=seq, scale=s)
            hit = next((r for r in rows if r['seq'] == seq and abs(r['scale'] - s) < 1e-9
                        and abs(r.get('min_target_sz', 10) - args.min_target_sz) < 1e-9), None)
            if hit is not None and not args.overwrite:
                print('  [跳过] s=%.2f 已有 %.4f' % (s, hit['success']), flush=True)
                continue

            t1 = time.time()
            cubes = [resize_cube(c, s) for c in cubes0]
            nH, nW = cubes[0].shape[:2]
            bound = (nW, nH)
            boxes = track_one(cubes, (nH, nW), anno, s, args.context, args.instance_sz,
                              args.min_target_sz)
            prec, succ, merr = eval_sequence(boxes, anno * s, bound)

            p_real = float(np.mean(np.sqrt(anno[:, 2] * anno[:, 3]) * s))
            rec = dict(seq=seq, scale=s, success=succ, precision=prec, mean_err=merr,
                       p_real=p_real, cube_hw=[int(nH), int(nW)],
                       n_cell=round(63.5 / 8.0, 4), min_target_sz=args.min_target_sz)
            rows = [r for r in rows if not (r['seq'] == seq and abs(r['scale'] - s) < 1e-9
                                            and abs(r.get('min_target_sz', 10) - args.min_target_sz) < 1e-9)]
            rows.append(rec)
            json.dump(rows, open(json_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

            print('  s=%.2f  cube %4d×%4d  P_real=%6.2f px  Succ=%.4f  P@20=%.4f  err=%.3f  [%.0fs]'
                  % (s, nH, nW, p_real, succ, prec, merr, time.time() - t1), flush=True)

    report(rows, seqs, scales)


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------
def report(rows, seqs, scales):
    if not rows:
        return
    md = ['# 合成分辨率退化实验（Synthetic Degradation）\n',
          '> 归一化几何固定：`P = 63.5`、`N_cell = 7.94`、`instance_sz = 271`、`context = 0.5`。',
          '> 唯一变化量 = 目标在原始数据中的**真实像素数** `P_real`。',
          '> 立方体在空间上按 s 重采样，GT 框同步乘 s；`s = 1.0` 为与 `aligned_scan` p63 相同的路径（校验用）。\n']

    md += ['## 表 1　Success 随真实像素数的变化\n']
    tot = {}
    for r in rows:
        tot.setdefault(r['scale'], []).append(r['success'])
    md.append('| s | 真实目标像素 P_real | 立方体尺寸 | ' + ' | '.join(seqs) + ' | 均值 | 相对 s=1.0 |')
    md.append('|---' * (len(seqs) + 5) + '|')
    base = np.mean([r['success'] for r in rows if abs(r['scale'] - 1.0) < 1e-9]) if any(
        abs(r['scale'] - 1.0) < 1e-9 for r in rows) else None
    for s in sorted(set(r['scale'] for r in rows)):
        rs = {r['seq']: r for r in rows if abs(r['scale'] - s) < 1e-9}
        vals = [rs[q]['success'] for q in seqs if q in rs]
        if len(vals) < len(seqs):
            continue
        m = float(np.mean(vals))
        ref = rs[seqs[0]]
        delta = ('%+.4f' % (m - base)) if base is not None else '—'
        md.append('| %.2f | %.2f px | %d×%d | %s | **%.4f** | %s |' % (
            s, ref['p_real'], ref['cube_hw'][0], ref['cube_hw'][1],
            ' | '.join('%.4f' % v for v in vals), m, delta))
    md.append('')

    # 判读
    md += ['## 判读\n']
    srt = sorted(set(r['scale'] for r in rows))
    means = {}
    for s in srt:
        v = [r['success'] for r in rows if abs(r['scale'] - s) < 1e-9]
        means[s] = float(np.mean(v)) if v else float('nan')

    if base is not None:
        up = [(s, means[s]) for s in srt if s > 1.0]
        dn = [(s, means[s]) for s in srt if s < 1.0]
        if up:
            md.append('- 上采样一侧（s>1，真实信息不增加）：%s；极差 %.4f'
                      % (' / '.join('%.2f→%.4f' % (s, v) for s, v in up),
                         max(v for _, v in up) - min(v for _, v in up)))
        if dn:
            md.append('- 下采样一侧（s<1，真实信息减少）：%s；极差 %.4f'
                      % (' / '.join('%.2f→%.4f' % (s, v) for s, v in dn),
                         max(v for _, v in dn) - min(v for _, v in dn)))
        md.append('')

    md += ['## 限制\n',
           '- 上采样（s>1）用双三次插值，**不增加信息**，只检验"归一化环节是否丢掉了已有信息"。',
           '- 下采样用 INTER_AREA（面积平均），是一种**理想抗混叠**；真实低分辨率传感器还伴随模糊与噪声，'
           '故本实验给出的是退化影响的下界。',
           '- 通道注意力的分组排序会随分辨率轻微变化，这是数据驱动的正常反应，不是额外变量。',
           '- 仅 4 个序列 × %d 帧，绝对数值高于全序列，组间比较有效。' % 0]

    path = os.path.join(OUT_DIR, 'degrade.md')
    open(path, 'w', encoding='utf-8').write('\n'.join(md))
    print('\n报告写入 %s' % path, flush=True)


if __name__ == '__main__':
    main()
