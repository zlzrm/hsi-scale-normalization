# -*- coding: utf-8 -*-
r"""
geometry_transfer.py —— 「几何匹配能否移动峰顶」的 4x3 迁移矩阵

要回答的问题
------------
剖面实验发现：未重训权重下，精度在 N_cell=7.94 处达峰（P=63.5），
偏离即崩。审稿人一定会问：

    "峰顶在 63.5，只是因为权重是在 63.5 上训的。你在别的几何上重训，
     峰顶不就移过去了吗？"

本实验正面检验这个反驳。

设计
----
3 个几何档位（均满足 (instance_sz-127)%8==0 且 rho≈1.134，只让 P 变）：
    p63  context 0.5001  instance 271  P=63.5  响应图 19   ← 原始配置
    p67  context 0.4480  instance 279  P=67.0  响应图 20   ← 温和偏移
    p78  context 0.3183  instance 303  P=77.6  响应图 23   ← 较大偏移

3 个权重：W0（原始预训练）、W63、W67、W78（各自在对应几何上全参微调）
→ 4x3 = 12 格。对角格「权重与评测几何匹配」，非对角格「不匹配」。

判读逻辑
--------
- 若 W78@p78 > W78@p63  → 几何匹配**相对**有益（训练起作用了）
- 若 W78@p78 < W0@p63   → 但绝对值仍低于原始配置 → 数据量不足以补回损失
- 若连 W63@p63 都 < W0@p63 → 复现既有结论（微调本身有害）

为什么用全参微调而不是 LoRA
--------------------------
`inject_lora` 只替换 net.feature 里的 Conv2d（骨干），检测头仍是冻结的。
换几何后锚框网格与响应图尺寸都变，**检测头必须能改**，否则"匹配训练"
根本无从发生。因此三臂统一用全参微调。

权重与配置严格对齐既有对照 fix_e1（600 iter / lr 5e-4 / batch 8 / seed 0），
因此 W63@p63 应能复现 coke 上的 0.4839（原权重 0.6552），可作为管线自检。

用法
----
    python geometry_transfer.py               # 训练(缺失则训) + 全矩阵评测
    python geometry_transfer.py --eval_only   # 只做评测
"""

import os
import sys
import json
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = 'C:/temp_siambag_ckpt'          # F 盘只剩 <1GB，权重写 C 盘
EXP = os.path.join(HERE, 'experiments')
SEQ = 'coke,car3,board,trucker'
FRAMES = 100
PRETRAINED = './pretrained/siamrpn/model.pth'

GEOM = [
    ('p63', dict(context=0.5001, instance_sz=271)),
    ('p67', dict(context=0.4480, instance_sz=279)),
    ('p78', dict(context=0.3183, instance_sz=303)),
]

TRAIN_ARGS = dict(epochs=1, iters_per_epoch=600, batch_size=8,
                  lr=5e-4, weight_decay=5e-4, seed=0,
                  num_workers=6, load_groups=2)


def sh(cmd):
    print('$ ' + ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    if p.returncode != 0:
        print('!! 失败 rc=%d' % p.returncode, flush=True)
        print(p.stdout[-3000:], flush=True)
        print(p.stderr[-3000:], flush=True)
    return p.returncode == 0


def ckpt_of(arm):
    return os.path.join(CKPT_ROOT, arm, 'best.pth').replace('\\', '/')


def train_arm(arm, g):
    out = os.path.join(CKPT_ROOT, arm).replace('\\', '/')
    if os.path.exists(os.path.join(out, 'best.pth')):
        print('[跳过训练] %s 已有 best.pth' % arm, flush=True)
        return True
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, 'train_siamrpn.py',
           '--context', str(g['context']), '--instance_sz', str(g['instance_sz']),
           '--tag', arm, '--out', out, '--init', PRETRAINED]
    for k, v in TRAIN_ARGS.items():
        cmd += ['--' + k, str(v)]
    ok = sh(cmd)
    return ok and os.path.exists(os.path.join(out, 'best.pth'))


def eval_cell(wname, wpath, gname, g):
    tag = 'gt_%s_at_%s' % (wname, gname)
    js = os.path.join(EXP, 'summary_baseline_%s.json' % tag)
    if os.path.exists(js):
        try:
            d = json.load(open(js, encoding='utf-8'))
            if len(d) >= 4:
                print('[跳过评测] %s' % tag, flush=True)
                return {r['seq']: r for r in d}
        except Exception:
            pass
    cmd = [sys.executable, 'run_v1.py', '--variant', 'baseline',
           '--seq', SEQ, '--max_frames', str(FRAMES),
           '--context', str(g['context']), '--instance_sz', str(g['instance_sz']),
           '--net', wpath, '--tag', tag, '--overwrite']
    if not sh(cmd):
        return None
    d = json.load(open(js, encoding='utf-8'))
    return {r['seq']: r for r in d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_only', action='store_true')
    args = ap.parse_args()

    weights = [('W0', PRETRAINED)]
    if not args.eval_only:
        for arm, g in GEOM:
            print('\n' + '=' * 70, flush=True)
            print('训练 %s  (context=%.4f instance=%d)' % (arm, g['context'], g['instance_sz']),
                  flush=True)
            print('=' * 70, flush=True)
            if train_arm(arm, g):
                weights.append((arm, ckpt_of(arm)))
            else:
                print('!! %s 训练失败，跳过' % arm, flush=True)
    else:
        for arm, g in GEOM:
            p = ckpt_of(arm)
            if os.path.exists(p):
                weights.append((arm, p))

    print('\n参与评测的权重: %s' % [w[0] for w in weights], flush=True)

    matrix = {}
    for wname, wpath in weights:
        for gname, g in GEOM:
            print('\n--- %s @ %s ---' % (wname, gname), flush=True)
            d = eval_cell(wname, wpath, gname, g)
            if not d:
                continue
            succ = sum(r['success'] for r in d.values()) / len(d)
            err = sum(r['mean_err'] for r in d.values()) / len(d)
            matrix[(wname, gname)] = dict(success=succ, mean_err=err,
                                          per_seq={k: v['success'] for k, v in d.items()})
            print('    %s @ %s : Succ=%.4f err=%.2f' % (wname, gname, succ, err), flush=True)

    # ---------------- 落盘 ----------------
    gdir = os.path.join(EXP, 'grid')
    os.makedirs(gdir, exist_ok=True)
    ser = {'%s@%s' % k: v for k, v in matrix.items()}
    json.dump(ser, open(os.path.join(gdir, 'transfer.json'), 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)

    names = [w[0] for w in weights]
    cols = [g[0] for g in GEOM]
    md = ['# 几何迁移矩阵：几何匹配能否移动峰顶\n',
          '评测：%s，每序列 %d 帧；权重为全参微调 600 iter / lr 5e-4 / seed 0\n' % (SEQ, FRAMES),
          '## Success（对角线=权重与几何匹配）\n',
          '| 权重 \\ 评测几何 | ' + ' | '.join(
              '%s (P=%s)' % (c, {'p63': '63.5', 'p67': '67.0', 'p78': '77.6'}[c]) for c in cols) + ' |',
          '|---' * (len(cols) + 1) + '|']
    for w in names:
        cells = []
        for c in cols:
            v = matrix.get((w, c))
            s = '%.4f' % v['success'] if v else '—'
            if w == c:
                s = '**%s**' % s
            cells.append(s)
        md.append('| %s | %s |' % (w, ' | '.join(cells)))

    md += ['', '## 判定\n']
    for arm in ['p63', 'p67', 'p78']:
        if (arm, arm) in matrix and (arm, 'p63') in matrix:
            diag = matrix[(arm, arm)]['success']
            off = matrix[(arm, 'p63')]['success']
            md.append('- %s：匹配 %.4f vs 不匹配(评 p63) %.4f → 差值 **%+.4f**'
                      % (arm, diag, off, diag - off))
    if ('W0', 'p63') in matrix:
        b0 = matrix[('W0', 'p63')]['success']
        md.append('- 原始权重 p63 基准：**%.4f**' % b0)
        for arm in ['p63', 'p67', 'p78']:
            if (arm, arm) in matrix:
                md.append('- %s 匹配训练后 vs 原始基准：**%+.4f**'
                          % (arm, matrix[(arm, arm)]['success'] - b0))

    with open(os.path.join(gdir, 'transfer.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('\n' + '\n'.join(md))
    print('\n已写出 experiments/grid/transfer.md / .json')


if __name__ == '__main__':
    main()
