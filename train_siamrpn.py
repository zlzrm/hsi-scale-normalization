# -*- coding: utf-8 -*-
"""
SiamBAG / SiamRPN 微调训练脚本
=============================

设计说明
--------
1. 从 `pretrained/siamrpn/model.pth` **微调**，不从头训练。
   理由：90.4M 参数 + 12900 帧，从头训必然达不到 0.62 的基线水平；
   而原权重是 VID/COCO 级别的通用预训练，微调只需让它适配 HOT2020 的
   数据分布与新的几何参数 (context, instance_sz)。

2. **几何参数是可变的第一等公民**。
   SiamRPN 的 context 设置决定了两个量：
       P    = exemplar_sz / (1 + 2*context)   目标在实例图上的像素数（分辨率）
       rho  = (1+2*context)*(instance_sz-exemplar_sz) / (2*exemplar_sz)   覆盖半径/目标边长
   二者满足  instance_sz = exemplar_sz + 2*rho*P 。
   因此改 context 必须同时改 instance_sz 才能保持覆盖范围不变。
   本脚本用 --context/--instance_sz 显式控制，并在启动时把 P 和 rho 打印出来。

3. 每个 batch 只随机取 SiamBAG 的**一个波段分组**做前向（共 6 组）。
   因为推理时 6 组共享同一套 SiamRPN 权重，跨 iter 轮换即可让权重见到全部
   6 种伪彩分布，而单次前向只有 1 组开销（相比 6 组省 6 倍算力）。

用法
----
    # 微调基线配置（复现 0.62 附近）
    python train_siamrpn.py --context 0.5 --instance_sz 271 --epochs 15 --tag base

    # 高分辨率档（P=96，覆盖不变）
    python train_siamrpn.py --context 0.161 --instance_sz 343 --epochs 15 --tag hi96

    # 只训 head，冻结骨干
    python train_siamrpn.py --freeze_backbone --epochs 10 --tag base_headonly
"""

import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import _bootstrap      # noqa: E402,F401  (must precede siambag / HyperTools / got10k)

from HyperTools import getHsiFrameEx
from image_enhance import hisEqulColor_global
from siambag import SiamRPN

DATA_ROOT = _bootstrap.data_root()
CHANNEL_CKPT = './pretrained/final_whisper_35_videos_channel.pth'
PRETRAINED = './pretrained/siamrpn/model.pth'

EXEMPLAR_SZ = 127
TOTAL_STRIDE = 8
RATIOS = [0.33, 0.5, 1, 2, 3]
SCALES = [8, ]
ANCHOR_NUM = len(RATIOS) * len(SCALES)

# 分辨率档位预设：**固定覆盖半径 rho=1.134，只改分辨率 P**。
# 做法：先取满足 (instance_sz-127)%8==0 的 instance_sz，再反解 context：
#       1+2c = 2*rho*exemplar_sz/(instance_sz-exemplar_sz)
# 这样每档只有 P 一个变量，rho 与响应图之外的一切都对齐，消融才干净。
#   P       context   instance_sz   response  相对算力
#   45.9    0.8848    231           14        0.73x
#   63.5    0.5001    271           19        1.00x  <- 原始 SiamBAG 配置
#   77.6    0.3183    303           23        1.25x
#   95.2    0.1668    343           28        1.60x
#   127.0   0.0001    415           37        2.35x
TIERS = {
    'p46': dict(context=0.8848, instance_sz=231),
    'p63': dict(context=0.5001, instance_sz=271),
    'p78': dict(context=0.3183, instance_sz=303),
    'p95': dict(context=0.1668, instance_sz=343),
    'p127': dict(context=0.0001, instance_sz=415),
}


# ----------------------------------------------------------------- 几何工具
def geometry(context, instance_sz):
    """返回 (P, rho) 便于人工核对。"""
    p = EXEMPLAR_SZ / (1.0 + 2.0 * context)
    rho = (1.0 + 2.0 * context) * (instance_sz - EXEMPLAR_SZ) / (2.0 * EXEMPLAR_SZ)
    return p, rho


def required_instance(p, rho):
    """给定分辨率 P 与覆盖 rho，反解所需的 instance_sz。"""
    return EXEMPLAR_SZ + 2.0 * rho * p


def create_anchors(response_sz):
    """与 TrackerSiamBAG._create_anchors 完全一致。"""
    anchors = np.zeros((ANCHOR_NUM, 4), dtype=np.float32)
    size = TOTAL_STRIDE * TOTAL_STRIDE
    ind = 0
    for ratio in RATIOS:
        w = int(np.sqrt(size / ratio))
        h = int(w * ratio)
        for scale in SCALES:
            anchors[ind, 0] = 0
            anchors[ind, 1] = 0
            anchors[ind, 2] = w * scale
            anchors[ind, 3] = h * scale
            ind += 1
    anchors = np.tile(anchors, response_sz * response_sz).reshape((-1, 4))
    begin = -(response_sz // 2) * TOTAL_STRIDE
    xs, ys = np.meshgrid(begin + TOTAL_STRIDE * np.arange(response_sz),
                         begin + TOTAL_STRIDE * np.arange(response_sz))
    xs = np.tile(xs.flatten(), (ANCHOR_NUM, 1)).flatten()
    ys = np.tile(ys.flatten(), (ANCHOR_NUM, 1)).flatten()
    anchors[:, 0] = xs.astype(np.float32)
    anchors[:, 1] = ys.astype(np.float32)
    return anchors


def crop_patch(image, center, size, out_size, pad_color):
    """与 TrackerSiamBAG._crop_and_resize 一致（保持推理/训练同构）。"""
    size = round(size)
    corners = np.concatenate((np.round(center - (size - 1) / 2),
                              np.round(center - (size - 1) / 2) + size))
    corners = np.round(corners).astype(int)
    pads = np.concatenate((-corners[:2], corners[2:] - image.shape[:2]))
    npad = max(0, int(pads.max()))
    if npad > 0:
        if np.ndim(pad_color) == 0:
            bval = float(pad_color)
        else:
            bval = tuple(float(x) for x in np.asarray(pad_color).reshape(-1)[:3])
        image = cv2.copyMakeBorder(image, npad, npad, npad, npad,
                                   cv2.BORDER_CONSTANT, value=bval)
    corners = (corners + npad).astype(int)
    patch = image[corners[0]:corners[2], corners[1]:corners[3]]
    if patch.size == 0:
        patch = np.zeros((max(2, size), max(2, size), image.shape[2]), dtype=image.dtype)
    patch = cv2.resize(patch, (out_size, out_size))
    return patch


def box_iou(a, b):
    """a: (N,4) x,y,w,h ; b: (4,) x,y,w,h -> (N,)"""
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    area_a = a[:, 2] * a[:, 3]
    area_b = b[2] * b[3]
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


class LoRAConv2d(nn.Module):
    """给冻结的 Conv2d 挂一条低秩旁路。

    初始时 B 为零初始化，所以输出与 base 完全一致 —— 训练前**严格等价**于
    原始 SiamBAG，不存在"先损伤再学习"的问题（实测全参数微调 600 iter 会把
    coke 从 0.655 打到 0.484，那部分损伤会掩盖我们要测的分辨率收益）。

    旁路参数 r=8 时约 20 万，占原模型 90.44M 的 0.23%。
    """

    def __init__(self, base, r=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.A = nn.Conv2d(base.in_channels, r, base.kernel_size,
                           base.stride, base.padding, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def inject_lora(net, r=8, alpha=16.0, freeze_bn=True):
    """把 net.feature 里的 Conv2d 逐个替换为 LoRAConv2d。"""
    seq = net.feature
    n = 0
    for i, m in enumerate(seq):
        if isinstance(m, nn.Conv2d):
            seq[i] = LoRAConv2d(m, r, alpha)
            n += 1
    if freeze_bn:
        for m in seq.modules():
            if isinstance(m, nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False
                m.eval()
    return n


def siam_batch_forward(net, z, x, anchor_num=ANCHOR_NUM):
    """批量版 SiamRPN 前向，与 SiamRPN.learn+inference 数值等价。

    原实现 view 成 (4A,512,k,k) 只在 batch=1 时成立；训练需要 batch 并行。
    这里用 unfold + bmm 把"逐样本互相关"批量化：
        out[b, o, l] = sum_{ic,kh,kw} kernel[b,o,ic,kh,kw] * x_unfold[b, ic*k*k+kh*k+kw, l]
    """
    B = z.shape[0]
    fz = net.feature(z)
    fx = net.feature(x)

    kr = net.conv_reg_z(fz)
    kc = net.conv_cls_z(fz)
    k = kr.shape[-1]
    kr = kr.view(B, 4 * anchor_num, 512, k, k).reshape(B, 4 * anchor_num, -1)
    kc = kc.view(B, 2 * anchor_num, 512, k, k).reshape(B, 2 * anchor_num, -1)

    x_reg = net.conv_reg_x(fx)
    x_cls = net.conv_cls_x(fx)
    ur = F.unfold(x_reg, k)      # (B, 512*k*k, L)
    uc = F.unfold(x_cls, k)
    out_reg = torch.bmm(kr, ur)  # (B, 4A, L)
    out_cls = torch.bmm(kc, uc)  # (B, 2A, L)

    L = out_reg.shape[-1]
    R = int(round(L ** 0.5))
    out_reg = out_reg.view(B, 4 * anchor_num, R, R)
    out_cls = out_cls.view(B, 2 * anchor_num, R, R)
    out_reg = net.adjust_reg(out_reg)
    return out_reg, out_cls


# ----------------------------------------------------------------- 数据集
class HOTPairDataset(Dataset):
    """HOT2020 序列内的 (模板帧, 搜索帧) 对采样。

    每个 batch 处理一个波段分组（在训练循环里按 batch 随机选组），
    因此这里返回全部 k 组伪彩图，由 collate 之后按组索引取用。

    pool 不为 None 时，只从 pool 指定的 (序列下标, 帧下标) 采样，
    用于按目标尺度分桶的多档训练。
    """

    def __init__(self, seqs, context, instance_sz, samples_per_epoch,
                 z_shift=4, x_shift=8, z_scale=0.05, x_scale=0.03,
                 max_interval=100, load_groups=2, seed=0, pool=None):
        self.seqs = seqs
        self.context = context
        self.instance_sz = instance_sz
        self.n = samples_per_epoch
        self.z_shift = z_shift
        self.x_shift = x_shift
        self.z_scale = z_scale
        self.x_scale = x_scale
        self.max_interval = max_interval
        self.load_groups = load_groups   # 每帧只取前 k 组（省 CPU），训练随机换 k
        self.seed = seed
        self.pool = pool

    def __len__(self):
        return self.n

    def _prep(self, path):
        """读一帧 -> 6 组伪彩图（float32, 已做全局均衡，与推理一致）。"""
        arr, _, _, _ = getHsiFrameEx(Image.open(path), CHANNEL_CKPT)
        groups = []
        for g in arr:
            im = np.asarray(g)
            im = hisEqulColor_global(im.astype(np.uint8))
            groups.append(im.astype(np.float32))
        return groups

    def __getitem__(self, idx):
        rng = random.Random((self.seed + idx) * 7919)
        if self.pool is not None:
            si, zi = self.pool[rng.randrange(len(self.pool))]
            seq = self.seqs[si]
        else:
            si = rng.randrange(len(self.seqs))
            seq = self.seqs[si]
        n = len(seq['frames'])
        if n < 3:
            return self.__getitem__((idx + 1) % self.n)

        if self.pool is None:
            zi = rng.randrange(n - 1)
        zi = min(zi, n - 2)

        # 采样直到"搜索帧目标尺寸/模板帧目标尺寸"落在合理区间。
        # 原因：anchor 只有单一尺度（面积 4096），目标在实例图上约 63.5px 时
        # IoU 才达标；若搜索帧目标大 1.4 倍，GT 变成 88.9px，最大 IoU 仅 0.52，
        # 一个正样本都没有，该样本只会教网络"全是背景"。HOT2020 里有序列
        # 内部尺寸剧变（car3 从 15088 缩到 1136），必须过滤。
        xi, bz, bx = None, None, None
        for _try in range(5):
            xi = min(n - 1, zi + rng.randint(1, self.max_interval))
            bz = seq['anno'][min(zi, len(seq['anno']) - 1)]
            bx = seq['anno'][min(xi, len(seq['anno']) - 1)]
            sz_z = np.sqrt(max(bz[2], 1e-3) * max(bz[3], 1e-3))
            sz_x = np.sqrt(max(bx[2], 1e-3) * max(bx[3], 1e-3))
            if 0.75 <= sz_x / sz_z <= 1.33:
                break
            zi = rng.randrange(n - 1)
            zi = min(zi, n - 2)
        bz = bz.copy()
        bx = bx.copy()

        gz = self._prep(seq['frames'][zi])
        gx = self._prep(seq['frames'][xi])

        ctx, ins = self.context, self.instance_sz

        # ---- 模板几何（加轻微抖动，提升鲁棒性）----
        wz = bz[2] * rng.uniform(1 - self.z_scale, 1 + self.z_scale)
        hz = bz[3] * rng.uniform(1 - self.z_scale, 1 + self.z_scale)
        cz = np.array([bz[0] + bz[2] / 2, bz[1] + bz[3] / 2], dtype=np.float32)
        cz = cz + np.array([rng.uniform(-self.z_shift, self.z_shift),
                            rng.uniform(-self.z_shift, self.z_shift)], dtype=np.float32)
        z_sz = np.sqrt((wz + ctx * (wz + hz)) * (hz + ctx * (wz + hz)))
        x_sz = z_sz * ins / EXEMPLAR_SZ

        # ---- 搜索几何 ----
        wx = bx[2] * rng.uniform(1 - self.x_scale, 1 + self.x_scale)
        hx = bx[3] * rng.uniform(1 - self.x_scale, 1 + self.x_scale)
        cx = np.array([bx[0] + bx[2] / 2, bx[1] + bx[3] / 2], dtype=np.float32)
        cx = cx + np.array([rng.uniform(-self.x_shift, self.x_shift),
                            rng.uniform(-self.x_shift, self.x_shift)], dtype=np.float32)

        # ---- 裁剪（组间共用同一几何，保证 6 组空间对齐）----
        k = min(self.load_groups, len(gz))
        pick = rng.sample(range(len(gz)), k)     # 每次随机取 k 组
        z_imgs, x_imgs = [], []
        for gi in pick:
            avg = np.mean(gz[gi], axis=(0, 1))
            z_imgs.append(crop_patch(gz[gi], cz, z_sz, EXEMPLAR_SZ, avg))
            x_imgs.append(crop_patch(gx[gi], cx, x_sz, ins, avg))
        z_img = np.stack(z_imgs, 0)
        x_img = np.stack(x_imgs, 0)

        # ---- GT 框转到实例图坐标 ----
        scale = ins / x_sz
        g = np.array([(bx[0] - (cx[0] - x_sz / 2)) * scale,
                      (bx[1] - (cx[1] - x_sz / 2)) * scale,
                      bx[2] * scale, bx[3] * scale], dtype=np.float32)

        return (torch.from_numpy(z_img), torch.from_numpy(x_img),
                torch.from_numpy(g), torch.tensor(float(x_sz)))


# ----------------------------------------------------------------- 标签
def build_labels(anchors, gt_box, response_sz, instance_sz,
                 pos_thr=0.6, neg_thr=0.3):
    """返回 cls_target (5,R,R) in {1,0,-1}, reg_target (5,4,R,R), pos_mask (5,R,R)

    注意 anchor 的 (cx,cy) 是**相对搜索区中心**的偏移（范围 ±(R//2)*8），
    所以绝对中心 = instance_sz/2 + cx。早期版本误用 R*8/2 作基准，
    会整体偏移约 60px，训练直接崩（Success 0.07）。
    """
    R = response_sz
    a = anchors.copy()
    centre = instance_sz / 2.0
    boxes = np.stack([a[:, 0] + centre - a[:, 2] / 2,
                      a[:, 1] + centre - a[:, 3] / 2,
                      a[:, 2], a[:, 3]], axis=1)
    iou = box_iou(boxes, gt_box)                     # (5*R*R,)

    cls_t = np.full((ANCHOR_NUM, R, R), -1.0, dtype=np.float32)
    reg_t = np.zeros((ANCHOR_NUM, 4, R, R), dtype=np.float32)

    iou_flat = iou
    iou = iou.reshape(ANCHOR_NUM, R, R)
    pos = iou >= pos_thr
    neg = iou <= neg_thr

    # force match：没有正样本时，强制把 IoU 最大的 anchor 标为正。
    # 否则该样本只提供负样本，网络会学到"全是背景"（实测会把模型训崩）。
    if not pos.any():
        k = int(np.argmax(iou_flat))
        ai, rem = k // (R * R), k % (R * R)
        pos[ai, rem // R, rem % R] = True

    cls_t[neg] = 0.0
    cls_t[pos] = 1.0

    # 回归目标（归一化偏移）
    gx, gy, gw, gh = gt_box
    acx = boxes[:, 0] + boxes[:, 2] / 2
    acy = boxes[:, 1] + boxes[:, 3] / 2
    aw, ah = boxes[:, 2], boxes[:, 3]
    dx = (gx + gw / 2 - acx) / aw
    dy = (gy + gh / 2 - acy) / ah
    dw = np.log(gw / aw)
    dh = np.log(gh / ah)
    reg = np.stack([dx, dy, dw, dh], axis=1).reshape(ANCHOR_NUM, 4, R, R)
    for a in range(ANCHOR_NUM):
        if pos[a].any():
            reg_t[a][:, pos[a]] = reg[a][:, pos[a]]

    return (torch.from_numpy(cls_t), torch.from_numpy(reg_t),
            torch.from_numpy(pos.astype(np.float32)))


# ----------------------------------------------------------------- 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', default='train', choices=['train'])
    ap.add_argument('--tier', default='', choices=[''] + list(TIERS.keys()),
                    help='分辨率档位预设，会覆盖 --context/--instance_sz。推荐直接用它')
    ap.add_argument('--context', type=float, default=0.5)
    ap.add_argument('--instance_sz', type=int, default=271)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--iters_per_epoch', type=int, default=1200)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--backbone_lr_ratio', type=float, default=0.1)
    ap.add_argument('--weight_decay', type=float, default=5e-4)
    ap.add_argument('--freeze_backbone', action='store_true')
    ap.add_argument('--lora', action='store_true',
                    help='只训练低秩旁路（初始严格等价 baseline）')
    ap.add_argument('--lora_r', type=int, default=8)
    ap.add_argument('--lora_alpha', type=float, default=16.0)
    ap.add_argument('--num_workers', type=int, default=6)
    ap.add_argument('--load_groups', type=int, default=2,
                    help='每帧预处理几组伪彩（随机取用）；2 可省一半 CPU')
    ap.add_argument('--pos_thr', type=float, default=0.6)
    ap.add_argument('--neg_thr', type=float, default=0.3)
    ap.add_argument('--max_interval', type=int, default=100)
    ap.add_argument('--tag', default='run')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=PRETRAINED)
    ap.add_argument('--resume', default='')
    ap.add_argument('--out', default='', help='输出目录；默认 experiments/train/<tag>')
                   # F 盘空间紧张时可指向 C 盘
    args = ap.parse_args()

    if args.tier:
        args.context = TIERS[args.tier]['context']
        args.instance_sz = TIERS[args.tier]['instance_sz']
        if not args.tag or args.tag == 'run':
            args.tag = args.tier

    if (args.instance_sz - EXEMPLAR_SZ) % TOTAL_STRIDE != 0:
        raise SystemExit('instance_sz=%d 不合法：(%d-127) 必须是 %d 的倍数，'
                         '否则响应图与 anchors 对不上'
                         % (args.instance_sz, args.instance_sz, TOTAL_STRIDE))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    p, rho = geometry(args.context, args.instance_sz)
    response_sz = (args.instance_sz - EXEMPLAR_SZ) // TOTAL_STRIDE + 1
    print('=' * 78)
    print('SiamBAG 微调 | tag=%s' % args.tag)
    print('  几何: context=%.3f  instance_sz=%d' % (args.context, args.instance_sz))
    print('  => 目标在实例图上的像素数 P = %.1f px（基线 63.5）' % p)
    print('  => 覆盖半径 rho = %.3f 倍目标边长（基线 1.13）' % rho)
    print('  => 响应图 %d x %d, anchors %d' % (response_sz, response_sz,
                                                response_sz * response_sz * ANCHOR_NUM))
    print('  => 算力相对基线 = %.2fx' % ((args.instance_sz / 271.0) ** 2))
    print('=' * 78)

    seqs = scan_sequences(os.path.join(DATA_ROOT, args.subset))
    print('训练序列: %d 个, 总帧数 %d' % (len(seqs), sum(len(s['frames']) for s in seqs)))

    ds = HOTPairDataset(seqs, args.context, args.instance_sz,
                        samples_per_epoch=args.iters_per_epoch * args.batch_size,
                        max_interval=args.max_interval,
                        load_groups=args.load_groups, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, drop_last=True,
                    persistent_workers=(args.num_workers > 0))

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net = SiamRPN().to(device)
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location=device))
        print('已从 %s 恢复' % args.resume)
    else:
        net.load_state_dict(torch.load(args.init, map_location=device))
        print('已加载预训练权重 %s' % args.init)

    # 参数分组：backbone 与 head 用不同 lr
    if args.lora:
        n_lora = inject_lora(net, args.lora_r, args.lora_alpha)
        net = net.to(device)   # 新建的 A/B 默认在 CPU，必须跟随主模型
        # 冻结除低秩旁路之外的一切（含 RPN head），否则"参数高效"不成立
        for prm in net.parameters():
            prm.requires_grad = False
        for name_, prm in net.named_parameters():
            if '.A.' in name_ or '.B.' in name_:
                prm.requires_grad = True
        lora_params = [prm for prm in net.parameters() if prm.requires_grad]
        n_par = sum(prm.numel() for prm in lora_params)
        print('已注入 LoRA 到 %d 个卷积层，可训参数 %.1f K (占全模型 %.2f%%)'
              % (n_lora, n_par / 1e3, 100.0 * n_par / 90.44e6))
        groups = [{'params': lora_params, 'lr': args.lr}]
        bb, hd = [], []
    else:
        bb, hd = [], []
        for name, prm in net.named_parameters():
            (bb if name.startswith('feature.') else hd).append(prm)
    if args.lora:
        pass
    elif args.freeze_backbone:
        for prm in bb:
            prm.requires_grad = False
        groups = [{'params': hd, 'lr': args.lr}]
        print('骨干已冻结，只训练 head')
    else:
        groups = [{'params': bb, 'lr': args.lr * args.backbone_lr_ratio},
                  {'params': hd, 'lr': args.lr}]

    optimizer = torch.optim.SGD(groups, momentum=0.9,
                                weight_decay=args.weight_decay)
    total_iters = args.epochs * args.iters_per_epoch
    warmup = min(2 * args.iters_per_epoch, total_iters // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda it: ((it + 1) / max(1, warmup) if it < warmup
                    else 0.1 ** ((it - warmup) / max(1, total_iters - warmup))))

    anchors_t = torch.from_numpy(create_anchors(response_sz)).to(device)
    anchors_np = create_anchors(response_sz)

    out_dir = args.out or os.path.join('experiments', 'train', args.tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    log_path = os.path.join(out_dir, 'log.txt')
    log_f = open(log_path, 'a', encoding='utf-8')
    best = 1e9
    gstep = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        net.train()
        if args.lora:
            # BN 用原始统计量（重估实测有害：0.655 -> 0.379）
            for m in net.feature.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        run_cls, run_reg, cnt = 0.0, 0.0, 0
        for bi, (z, x, g, _xsz) in enumerate(dl):
            if bi >= args.iters_per_epoch:
                break
            z = z.to(device, non_blocking=True)
            x = x.to(device, non_blocking=True)

            # 每个 batch 随机取一个波段分组（6 组共享权重，跨 iter 轮换）
            B, G = z.shape[0], z.shape[1]
            gi = random.randrange(G)
            zi = z[:, gi].permute(0, 3, 1, 2).float()
            xi = x[:, gi].permute(0, 3, 1, 2).float()

            # 逐样本构造标签（GT 框不同，不能合并）
            cls_t, reg_t, pos_m = [], [], []
            for j in range(B):
                gt = g[j].cpu().numpy().astype(np.float32)
                c, r_, m = build_labels(anchors_np, gt, response_sz,
                                        args.instance_sz,
                                        args.pos_thr, args.neg_thr)
                cls_t.append(c)
                reg_t.append(r_)
                pos_m.append(m)
            cls_t = torch.stack(cls_t).to(device)        # (B,5,R,R)
            reg_t = torch.stack(reg_t).to(device)        # (B,5,4,R,R)
            pos_m = torch.stack(pos_m).to(device)        # (B,5,R,R)

            out_reg, out_cls = siam_batch_forward(net, zi, xi)

            # out_cls: (B, 10, R, R) -> 通道 0..4 为 neg，5..9 为 pos
            B_, C_, R_, _ = out_cls.shape
            logit = out_cls.view(B_, 2, ANCHOR_NUM, R_, R_).permute(0, 2, 1, 3, 4)
            logit = logit.reshape(B_ * ANCHOR_NUM, 2, R_, R_)
            target = cls_t.reshape(B_ * ANCHOR_NUM, R_, R_)

            valid = (target >= 0).float()
            pos_mask = (target > 0.5)
            n_pos = pos_mask.sum().clamp(min=1).float()
            n_neg = ((target < 0.5) & (target >= 0)).sum().clamp(min=1).float()

            # 双通道 one-hot：[neg, pos]
            t01 = target.clamp(min=0.0)
            target2 = torch.stack([1.0 - t01, t01], dim=1)          # (BA,2,R,R)
            w = torch.where(pos_mask, 0.5 / n_pos, 0.5 / n_neg)
            w2 = w.unsqueeze(1).expand_as(target2)
            v2 = valid.unsqueeze(1).expand_as(target2)
            bce = F.binary_cross_entropy_with_logits(logit, target2, reduction='none')
            loss_cls = (bce * v2 * w2).sum()

            reg_pred = out_reg.view(B_, ANCHOR_NUM, 4, R_, R_)
            reg_pred = reg_pred.reshape(B_ * ANCHOR_NUM, 4, R_, R_)
            reg_tgt = reg_t.reshape(B_ * ANCHOR_NUM, 4, R_, R_)
            pm = pos_mask.view(B_ * ANCHOR_NUM, R_, R_).unsqueeze(1).expand_as(reg_pred)
            loss_reg = F.smooth_l1_loss(reg_pred[pm], reg_tgt[pm], reduction='sum') / n_pos

            loss = loss_cls + loss_reg

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            optimizer.step()
            sched.step()

            run_cls += loss_cls.item()
            run_reg += loss_reg.item()
            cnt += 1
            gstep += 1

            if bi % 50 == 0:
                msg = ('[%s] ep %d/%d it %d/%d | cls %.4f reg %.4f | lr %.2e | %.0fs'
                       % (args.tag, epoch + 1, args.epochs, bi, args.iters_per_epoch,
                          run_cls / cnt, run_reg / cnt,
                          optimizer.param_groups[-1]['lr'], time.time() - t0))
                print(msg)
                log_f.write(msg + '\n')
                log_f.flush()

        avg = (run_cls + run_reg) / max(1, cnt)
        msg = ('>>> [%s] epoch %d 完成 | cls %.4f reg %.4f | 用时 %.1f 分钟'
               % (args.tag, epoch + 1, run_cls / max(1, cnt), run_reg / max(1, cnt),
                  (time.time() - t0) / 60.0))
        print(msg)
        log_f.write(msg + '\n')
        log_f.flush()

        # 只保留 best 与 last：每个权重 361MB，逐 epoch 保存会很快写满磁盘
        # （实测 F 盘 101G 被 5 份 checkpoint 写到 100% 导致保存失败）
        torch.save(net.state_dict(), os.path.join(out_dir, 'last.pth'))
        if avg < best:
            best = avg
            torch.save(net.state_dict(), os.path.join(out_dir, 'best.pth'))
            print('    保存 best.pth (loss=%.4f)' % best)

    log_f.close()
    print('训练完成，输出目录: %s' % out_dir)


def scan_sequences(root):
    out = []
    for d in sorted(os.listdir(root)):
        hsi = os.path.join(root, d, 'HSI')
        if not os.path.isdir(hsi):
            continue
        frames = sorted(glob.glob(os.path.join(hsi, '*.png')))
        gt = os.path.join(hsi, 'groundtruth_rect.txt')
        if not frames or not os.path.exists(gt):
            continue
        try:
            anno = np.loadtxt(gt)
        except Exception:
            continue
        if anno.ndim == 1:
            anno = anno[None, :]
        if anno.shape[1] < 4:
            continue
        anno = anno[:, :4].astype(np.float32)
        n = min(len(frames), len(anno))
        out.append(dict(name=d, frames=frames[:n], anno=anno[:n]))
    return out


if __name__ == '__main__':
    main()
