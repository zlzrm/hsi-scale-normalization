# -*- coding: utf-8 -*-
r"""
V1 实验入口：baseline 与 V1 可切换，逐序列输出 Precision / Success / FPS / GJR。

用法（在 SiamBAG 目录下执行）:
    # 冒烟测试：跑 1 个序列的前 60 帧
    python run_v1.py --variant v1 --seq coke --max_frames 60

    # 单序列全量对比
    python run_v1.py --variant baseline --seq coke
    python run_v1.py --variant v1       --seq coke

    # 全部 35 个测试序列（每个 variant 约 1.5~2.5 小时，视显卡）
    python run_v1.py --variant v1 --seq all

输出:
    experiments/results/<variant>/<seq>.txt     OPE 格式 (x,y,w,h)
    experiments/gjr/<variant>/<seq>.csv         逐帧 GJR 与中心误差
    experiments/summary_<variant>.json          逐序列指标汇总
"""

from __future__ import absolute_import, print_function

import os
import sys
import json
import glob
import time
import argparse

import numpy as np
from PIL import Image

import _bootstrap      # noqa: E402,F401  (must precede siambag / HyperTools / got10k)

from got10k.datasets import HOT2022
from got10k.utils.metrics import rect_iou, center_error
from siambag import TrackerSiamBAG

DATA_ROOT = _bootstrap.data_root()
NET_PATH = './pretrained/siamrpn/model.pth'
EXP_ROOT = './experiments'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', default='v1', choices=['baseline', 'v1'])
    p.add_argument('--seq', default='coke', help="序列名，或 'all'")
    p.add_argument('--max_frames', type=int, default=0, help='0 表示不限制（调试用）')
    p.add_argument('--visualize', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    # TAG / TSG 超参（便于消融时命令行直接改，不用改代码）
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--beta', type=float, default=0.3)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--lam', type=float, default=0.7)
    p.add_argument('--hyst', type=float, default=0.02)
    p.add_argument('--dwell', type=int, default=5)
    p.add_argument('--no_ema', action='store_true')
    p.add_argument('--no_hyst', action='store_true')
    p.add_argument('--no_dwell', action='store_true')
    p.add_argument('--no_sim', action='store_true')
    p.add_argument('--no_dis', action='store_true')
    p.add_argument('--no_rebuild', action='store_true', help='关闭模板核重建（仅用于严格退化测试）')
    p.add_argument('--affinity', default='corr', choices=['corr', 'energy'])
    # RTU：PSR 门控的模板更新（与 variant 正交，baseline 上也能开）
    p.add_argument('--rtu', action='store_true', help='启用可靠模板更新')
    p.add_argument('--rtu_eta', type=float, default=0.15)
    p.add_argument('--rtu_psr', type=float, default=6.0)
    p.add_argument('--rtu_interval', type=int, default=5)
    p.add_argument('--rtu_start', type=int, default=10)
    p.add_argument('--rtu_debug', action='store_true')
    p.add_argument('--scale_factors', default='',
                   help='逗号分隔的尺度搜索因子，如 0.92,0.96,1.0,1.04,1.08；留空用原配置 [0.98,1,1.02]')
    p.add_argument('--context', type=float, default=0.5,
                   help='context padding 系数。P=exemplar/(1+2c) 决定目标在实例图上的像素数')
    p.add_argument('--small_hack', action='store_true', default=None,
                   help='启用原始的小目标特判(ins=287)。默认关闭以隔离变量')
    p.add_argument('--instance_sz', type=int, default=271,
                   help='搜索图像尺寸；需满足 (ins-127)%%8==0。271=原配置，543=分辨率翻倍')
    p.add_argument('--pfg', action='store_true', help='启用可靠性门控融合（PFG）')
    p.add_argument('--pfg_gamma', type=float, default=1.0)
    p.add_argument('--subset', default='test', choices=['test', 'train'],
                   help='在训练集上自检时用 train（诊断过拟合/管线问题）')
    p.add_argument('--net', default=NET_PATH, help='SiamRPN 权重路径，默认用原始预训练')
    p.add_argument('--tag', default='', help='附加到输出目录名的后缀，用于区分消融')
    return p.parse_args()


def eval_sequence(boxes, anno, bound):
    """OPE: precision@20px / success(AUC)。与 got10k 一致，跳过第 1 帧。"""
    b = boxes[1:]
    g = anno[1:]
    n = min(len(b), len(g))
    b, g = b[:n], g[:n]

    ious = rect_iou(b, g, bound=bound)
    errs = center_error(b, g)          # 已按目标尺寸归一化的中心误差

    success = float(np.mean([(ious >= t).mean() for t in np.arange(0, 1.01, 0.05)]))
    precision = float(np.mean(errs <= 20))   # 20 像素阈值（HOT 数据集惯例）
    auc_err = float(np.mean(errs))           # 平均归一化中心误差，越小越好
    return precision, success, auc_err, ious, errs


def build_tracker(args, seq_name, gjr_path):
    kw = dict(
        variant=args.variant,
        seq_name=seq_name,
        gjr_log=gjr_path,
        tag_alpha=args.alpha, tag_beta=args.beta, tag_eta=args.eta, tag_tau=args.tau,
        ema_lambda=args.lam, ema_enable=(not args.no_ema),
        hyst_delta=args.hyst, hyst_enable=(not args.no_hyst),
        dwell=args.dwell, dwell_enable=(not args.no_dwell),
        tag_use_sim=(not args.no_sim), tag_use_dis=(not args.no_dis),
        tag_affinity=args.affinity,
        rebuild_enable=(not args.no_rebuild),
        rtu_enable=args.rtu,
        rtu_eta=args.rtu_eta,
        rtu_psr_thr=args.rtu_psr,
        rtu_interval=args.rtu_interval,
        rtu_start=args.rtu_start,
        rtu_debug=args.rtu_debug,
        instance_sz=args.instance_sz,
        context=args.context,
        small_hack=(args.small_hack is True),
        scale_factors=args.scale_factors,
        fusion_enable=args.pfg,
        fusion_gamma=args.pfg_gamma,
    )
    return TrackerSiamBAG(net_path=args.net, **kw)


def run_one(args, seq_name, tag_dir):
    ds = HOT2022(DATA_ROOT, subset=args.subset, sub_dir='HSI', check_integrity=False)
    idx = ds.seq_names.index(seq_name)
    img_files, anno = ds[idx]
    if args.max_frames > 0:
        img_files = img_files[:args.max_frames]
        anno = anno[:args.max_frames]

    first = np.array(Image.open(img_files[0]))
    W = (first.shape[1] - 4 + 1) // 4
    H = (first.shape[0] - 4 + 1) // 4
    bound = (W, H)

    out_dir = os.path.join(EXP_ROOT, 'results', tag_dir)
    gjr_dir = os.path.join(EXP_ROOT, 'gjr', tag_dir)
    for d in (out_dir, gjr_dir):
        if not os.path.isdir(d):
            os.makedirs(d)
    res_file = os.path.join(out_dir, '%s.txt' % seq_name)
    gjr_file = os.path.join(gjr_dir, '%s.csv' % seq_name)

    if os.path.exists(res_file) and not args.overwrite:
        print('  [跳过] 已有结果，加 --overwrite 覆盖:', res_file)
        return None
    if os.path.exists(gjr_file):
        os.remove(gjr_file)      # GJR 是追加写，重跑必须清空

    print('-' * 78)
    print('[%s] variant=%s frames=%d bound=%s' % (seq_name, args.variant, len(img_files), bound))
    tracker = build_tracker(args, seq_name, gjr_file if args.variant else gjr_file)

    t0 = time.time()
    boxes, times = tracker.track(img_files, anno[0, :], sub_dir='HSI', visualize=args.visualize)
    elapsed = time.time() - t0

    np.savetxt(res_file, boxes, fmt='%.2f', delimiter=',')

    precision, success, mean_err, ious, errs = eval_sequence(boxes, anno, bound)
    n = len(errs)
    fps = float(n / max(elapsed, 1e-6))

    # --- GJR 汇总与相关性 ---
    gjr_mean = gjr_w_mean = corr = float('nan')
    if os.path.exists(gjr_file):
        import csv as _csv
        rows = list(_csv.DictReader(open(gjr_file, encoding='utf-8')))
        if rows:
            g = np.array([float(r['gjr']) for r in rows])[1:]      # 跳过首帧 0
            gw = np.array([float(r['gjr_w']) for r in rows])[1:]
            gjr_mean = float(np.nanmean(g)) if len(g) else float('nan')
            gjr_w_mean = float(np.nanmean(gw)) if len(gw) else float('nan')
            m = min(len(g), len(errs))
            if m > 10 and np.std(g[:m]) > 0:
                corr = float(np.corrcoef(g[:m], errs[:m])[0, 1])

    print('  Precision=%.4f  Success=%.4f  meanErr=%.4f  FPS=%.1f  GJR=%.4f  GJR_w=%.4f  corr(GJR,err)=%.3f  [%.1fs]'
          % (precision, success, mean_err, fps, gjr_mean, gjr_w_mean, corr, elapsed))

    return dict(seq=seq_name, precision=precision, success=success, mean_err=mean_err,
                fps=fps, gjr=gjr_mean, gjr_w=gjr_w_mean, corr=corr, frames=n)


def main():
    args = parse_args()
    tag_dir = args.variant + (('_' + args.tag) if args.tag else '')

    ds = HOT2022(DATA_ROOT, subset=args.subset, sub_dir='HSI', check_integrity=False)
    if args.seq == 'all':
        seqs = ds.seq_names
    else:
        seqs = [s.strip() for s in args.seq.split(',') if s.strip()]
    for s in seqs:
        if s not in ds.seq_names:
            print('序列不存在:', s)
            sys.exit(1)

    print('=' * 78)
    print('V1 实验 | variant=%s | 序列数=%d | max_frames=%s' %
          (args.variant, len(seqs), args.max_frames or '不限'))
    print('超参: alpha=%.2f beta=%.2f eta=%.2f tau=%.2f lam=%.2f hyst=%.3f dwell=%d ema=%s hyst_on=%s dwell_on=%s sim=%s dis=%s'
          % (args.alpha, args.beta, args.eta, args.tau, args.lam, args.hyst, args.dwell,
             not args.no_ema, not args.no_hyst, not args.no_dwell,
             not args.no_sim, not args.no_dis))
    print('=' * 78)

    records = []
    for s in seqs:
        r = run_one(args, s, tag_dir)
        if r:
            records.append(r)

    if not records:
        print('没有产生新结果。')
        return

    # 汇总
    keys = ['precision', 'success', 'mean_err', 'fps', 'gjr', 'gjr_w']
    print('=' * 78)
    print('%-14s %8s %8s %9s %7s %8s %8s' % ('seq', 'P@20', 'Succ', 'meanErr', 'FPS', 'GJR', 'GJR_w'))
    for r in records:
        print('%-14s %8.4f %8.4f %9.4f %7.1f %8.4f %8.4f'
              % (r['seq'], r['precision'], r['success'], r['mean_err'], r['fps'], r['gjr'], r['gjr_w']))
    print('-' * 78)
    print('%-14s %8.4f %8.4f %9.4f %7.1f %8.4f %8.4f'
          % ('MEAN', np.mean([r['precision'] for r in records]),
             np.mean([r['success'] for r in records]),
             np.mean([r['mean_err'] for r in records]),
             np.mean([r['fps'] for r in records]),
             np.nanmean([r['gjr'] for r in records]),
             np.nanmean([r['gjr_w'] for r in records])))

    out = os.path.join(EXP_ROOT, 'summary_%s.json' % tag_dir)
    old = []
    if os.path.exists(out):
        old = json.load(open(out, encoding='utf-8'))
        done = {r['seq'] for r in records}
        old = [r for r in old if r['seq'] not in done]
    json.dump(old + records, open(out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('汇总已写入:', out)


if __name__ == '__main__':
    main()
