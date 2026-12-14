# -*- coding: utf-8 -*-
r"""
make_figures.py —— 生成论文图 1–6

数据来源（只读已有实验产物，不重算指标）：
    experiments/grid/aligned.json   -> 图 3 正交剖面
    experiments/grid/degrade.json   -> 图 5 退化曲线
    图 1/2/4/6 的数值在脚本内以常量给出，来源见 config_audit.md 与 transfer.md

输出：experiments/figs/fig{1..6}_*.png（300 dpi）+ 同名 .pdf（矢量）

用法：python make_figures.py
"""

import os
import json
import collections

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
GDIR = os.path.join(HERE, 'experiments', 'grid')
OUT = os.path.join(HERE, 'experiments', 'figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9.5,
    'legend.fontsize': 7.2,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

C = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73',
     'red': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9',
     'grey': '#666666', 'dark': '#333333'}


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, '%s.%s' % (name, ext)))
    plt.close(fig)
    print('  ->', name)


# ================================================================ 图 1
def fig1_config():
    """配置收敛：rho 分散 25%，P 全部相等（点图，避免标签互压）。"""
    rows = [                      # (方法, rho, 骨干)
        ('SiamRPN++', 1.0079, 'ResNet-50'),
        ('SiamCAR',   1.0079, 'ResNet-50'),
        ('SiamBAN',   1.0079, 'ResNet-50'),
        ('SENSE',     1.0079, 'ResNet-50'),
        ('SiamBAG',   1.1339, 'AlexNet'),
        ('SiamRPN',   1.2598, 'AlexNet'),
    ]
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ypos = np.arange(len(rows))[::-1]

    for y, (name, rho, bb) in zip(ypos, rows):
        col = C['blue'] if bb == 'ResNet-50' else C['orange']
        ax.plot([0.96, rho], [y, y], color='#CCCCCC', lw=0.8, zorder=1)
        ax.plot(rho, y, 'o', ms=5.5, mfc=col, mec='white', mew=0.6, zorder=3)
        ax.text(rho + 0.013, y, '%.4f' % rho, va='center', ha='left',
                fontsize=7.2, color=col)

    # 骨干写进行标签，省掉图例（图例会压住末行数据点）
    ax.set_yticks(ypos)
    ax.set_yticklabels(['%s\n(%s)' % (r[0], r[2]) for r in rows], fontsize=7.0,
                       linespacing=1.15)
    ax.set_xlim(0.96, 1.38)
    ax.set_ylim(-0.55, len(rows) + 1.05)
    ax.set_xlabel('Search radius  $\\rho=(S_{ins}-S_{ex})/(2P)$')
    ax.set_xticks([1.00, 1.10, 1.20, 1.30])
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', ls=':', lw=0.5, color='#DDDDDD', zorder=0)
    ax.set_axisbelow(True)

    ax.text(0.965, len(rows) + 0.95,
            '$P$ = 63.50 and $N_{cell}$ = 7.94 in all six;\n'
            '$\\rho$ varies by 25%',
            fontsize=7.2, va='top', ha='left', linespacing=1.4)

    save(fig, 'fig1_config_convergence')


# ================================================================ 图 2
def fig2_schematic():
    """示意：裁剪 -> 归一化到 127 -> stride 8 后只占 7.94 格。"""
    fig, ax = plt.subplots(figsize=(4.25, 2.10))
    ax.set_xlim(0, 12)
    ax.set_ylim(-1.0, 6)
    ax.axis('off')

    CAP_Y = 1.95          # 三段说明文字共用基线

    # ---------- 阶段 1：输入帧 + 裁剪框
    ax.add_patch(Rectangle((0.15, 2.35), 2.30, 2.85, fc='#F4F4F4',
                           ec=C['grey'], lw=0.8))
    ax.add_patch(Rectangle((0.80, 3.00), 0.80, 1.55, fc=C['red'], alpha=0.30,
                           ec=C['red'], lw=0.8))
    ax.text(1.20, 3.78, 'target', fontsize=6, ha='center', va='center',
            color=C['dark'], rotation=90)
    ax.add_patch(Rectangle((0.55, 2.75), 1.55, 2.05, fill=False,
                           ec=C['blue'], lw=0.9, ls='-'))
    ax.text(1.30, 5.45, 'input frame', fontsize=7, ha='center', va='bottom')
    ax.text(1.30, CAP_Y, 'crop with $c$=0.5', fontsize=6.8,
            ha='center', va='top', linespacing=1.3)

    # ---------- 箭头 1
    ax.add_patch(FancyArrowPatch((2.62, 3.70), (3.18, 3.70), arrowstyle='-|>',
                                 mutation_scale=7, lw=0.7, color='black'))

    # ---------- 阶段 2：127x127 归一化图
    ax.add_patch(Rectangle((3.30, 2.62), 1.45, 2.10, fc='white',
                           ec=C['blue'], lw=0.9))
    ax.add_patch(Rectangle((3.78, 3.22), 0.50, 0.86, fc=C['red'], alpha=0.30,
                           ec=C['red'], lw=0.8))
    ax.text(4.02, CAP_Y, 'resize to 127×127\n$P$ = 63.5 px', fontsize=6.8,
            ha='center', va='top', linespacing=1.3)

    # ---------- 箭头 2
    ax.add_patch(FancyArrowPatch((4.92, 3.70), (5.45, 3.70), arrowstyle='-|>',
                                 mutation_scale=7, lw=0.7, color='black'))

    # ---------- 阶段 3：19x19 特征图，中心 8x8 高亮
    n, cell = 19, 0.075
    gx, gy = 5.60, 2.85
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((gx + i * cell, gy + j * cell), cell, cell,
                                   fc='white', ec='#D5D5D5', lw=0.2))
    kg = 8
    off = (n - kg) // 2
    ax.add_patch(Rectangle((gx + off * cell, gy + off * cell), kg * cell,
                           kg * cell, fc=C['red'], alpha=0.28, ec=C['red'],
                           lw=0.8))
    ax.text(gx + n * cell / 2, 5.45, '$N_{cell}$ = 7.94 cells', fontsize=7.6,
            ha='center', va='bottom', color=C['red'], fontweight='bold')
    ax.text(gx + n * cell / 2, CAP_Y, '19×19 map\n1 cell = 8 px',
            fontsize=6.8, ha='center', va='top', linespacing=1.3)

    ax.text(6.0, -0.15,
            'The target always occupies 7.94 feature cells,\n'
            'whatever its true size in the frame.',
            fontsize=7.0, ha='center', va='center', style='italic',
            linespacing=1.4)

    save(fig, 'fig2_normalization_schematic')


# ================================================================ 图 3
def fig3_profiles():
    """正交剖面：P 方向平台 + 悬崖，rho 方向平坦。共用纵轴。"""
    d = json.load(open(os.path.join(GDIR, 'aligned.json'), encoding='utf-8'))
    armP = sorted([r for r in d if r['arm'] == 'P'], key=lambda r: r['N_cell'])
    armR = sorted([r for r in d if r['arm'] == 'rho'], key=lambda r: r['rho'])

    xP = [r['N_cell'] for r in armP]
    yP = [r['success'] for r in armP]
    xR = [r['rho'] for r in armR]
    yR = [r['success'] for r in armR]

    rngP = max(yP) - min(yP)
    rngR = max(yR) - min(yR)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), sharey=True)
    axL, axR = axes
    YLIM = (0.0, 0.93)

    # ---------------- 左：P 臂
    axL.axvspan(7.94, 8.81, color=C['green'], alpha=0.13, zorder=0)
    axL.plot(xP, yP, '-o', color=C['red'], ms=4.4, lw=1.1, mec='white',
             mew=0.6, zorder=3)
    axL.axvline(7.94, color=C['grey'], ls=':', lw=0.8, zorder=1)

    axL.text(8.45, 0.905, 'plateau', fontsize=7.6, color=C['green'],
             ha='center', va='top', fontweight='bold')
    axL.text(9.60, 0.048, '7.94 (all six implementations)', fontsize=6.3,
             color=C['grey'], ha='left', va='bottom')

    axL.text(5.60, 0.115, '0.110', fontsize=6.8, ha='right', va='center',
             color=C['red'])
    axL.annotate('0.186', xy=(11.90, 0.186), xytext=(12.3, 0.235),
                 fontsize=6.8, ha='center', color=C['red'])
    axL.annotate('0.773', xy=(8.37, 0.7727), xytext=(13, 7),
                 textcoords='offset points', fontsize=6.8, ha='left',
                 color=C['red'])

    axL.set_xlabel('Normalized grid cells  $N_{cell}=P/\\mathrm{stride}$')
    axL.set_ylabel('Success (AUC)')
    axL.set_title('(a) target pixel count', fontsize=9, pad=6)
    axL.set_xlim(4.6, 13.2)
    axL.text(0.035, 0.72, 'range = %.4f' % rngP, transform=axL.transAxes,
             fontsize=7.4, va='top', color=C['red'], fontweight='bold')

    # ---------------- 右：rho 臂
    axR.plot(xR, yR, '-o', color=C['blue'], ms=4.4, lw=1.1, mec='white',
             mew=0.6, zorder=3)
    axR.axhline(np.mean(yR), color=C['blue'], ls='--', lw=0.6, alpha=0.45)

    axR.set_xlabel('Search radius  $\\rho$')
    axR.set_title('(b) search range', fontsize=9, pad=6)
    axR.set_xlim(0.55, 1.85)
    axR.set_xticks([0.693, 0.882, 1.134, 1.386, 1.701])
    axR.set_xticklabels(['0.69', '0.88', '1.13', '1.39', '1.70'])
    axR.text(0.035, 0.72, 'range = %.4f' % rngR, transform=axR.transAxes,
             fontsize=7.4, va='top', color=C['blue'], fontweight='bold')
    axR.text(1.20, 0.30, 'search area\n2.87× → 7.29×', fontsize=6.4,
             ha='center', va='center', color=C['grey'], linespacing=1.2)

    for a in axes:
        a.set_ylim(*YLIM)
        a.grid(axis='y', ls=':', lw=0.5, color='#DDDDDD', zorder=0)

    fig.text(0.5, -0.055,
             'Same y-axis for both panels; the sensitivity ratio between the '
             'two directions is %.1f×.' % (rngP / rngR),
             ha='center', fontsize=7.2, style='italic')

    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig3_orthogonal_profiles')


# ================================================================ 图 4
def fig4_matrix():
    """几何迁移矩阵热图，对角线 = 权重与几何匹配。"""
    rows = ['$W_0$ (original)', 'trained @ p63', 'trained @ p67', 'trained @ p78']
    cols = ['eval @ p63\n($P$=63.5)', 'eval @ p67\n($P$=67.0)', 'eval @ p78\n($P$=77.6)']
    M = np.array([
        [0.7506, 0.7727, 0.3699],
        [0.6101, 0.6168, 0.2079],
        [0.6100, 0.6356, 0.2335],
        [0.5687, 0.6295, 0.2292],
    ])

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    im = ax.imshow(M, cmap='GnBu', vmin=0.18, vmax=0.80, aspect='auto')

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, '%.4f' % v, ha='center', va='center', fontsize=7.8,
                    color='white' if v > 0.52 else 'black',
                    fontweight='bold' if (i - 1) == j else 'normal')

    for k in range(3):
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False,
                               ec=C['red'], lw=1.7, zorder=5))

    ax.set_xticks(range(3))
    ax.set_xticklabels(cols, fontsize=7.2)
    ax.set_yticks(range(4))
    ax.set_yticklabels(rows, fontsize=7.2)
    ax.set_xlabel('Evaluation geometry')
    ax.set_ylabel('Weights')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label('Success (AUC)', fontsize=7.2)
    cb.ax.tick_params(labelsize=6.8)
    cb.outline.set_linewidth(0.5)

    ax.set_title('red boxes: weights match the geometry', fontsize=7.0, pad=5)

    save(fig, 'fig4_geometry_transfer')


# ================================================================ 图 5
def fig5_degrade():
    """退化曲线：8 个序列，11–185 px。只有 <7 px 才退化。"""
    rows = json.load(open(os.path.join(GDIR, 'degrade.json'), encoding='utf-8'))
    idx = collections.OrderedDict()          # 主口径：同一格取最后一次运行
    for r in rows:
        idx[(r['seq'], round(r['scale'], 2))] = r

    seqs = ['basketball', 'rider2', 'trucker', 'coke', 'board', 'car3',
            'excavator', 'hand']
    cols = [C['red'], C['orange'], C['green'], C['blue'], C['purple'],
            C['sky'], C['grey'], '#8B4513']
    mks = ['s', '^', 'v', 'o', 'D', 'P', 'X', '*']

    fig, ax = plt.subplots(figsize=(4.15, 2.95))
    ax.axvspan(4.0, 7.0, color=C['red'], alpha=0.07, zorder=0)
    ax.axvline(7.94, color=C['grey'], ls='--', lw=0.8, zorder=1)

    for q, col, mk in zip(seqs, cols, mks):
        pts = sorted([(r['p_real'], r['success']) for (s, _), r in idx.items()
                      if s == q])
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, '-' + mk, color=col, ms=3.6, lw=0.9, mec='white',
                mew=0.4, label=q, alpha=0.95)

    ax.set_xscale('log')
    ax.set_xlim(4.2, 300)
    ax.set_ylim(0.42, 0.88)
    ax.set_xticks([5, 7, 10, 20, 50, 100, 200])
    ax.set_xticklabels(['5', '7', '10', '20', '50', '100', '200'])
    ax.set_xlabel('True target size  $P_{real}$  (px, log scale)')
    ax.set_ylabel('Success (AUC)')
    ax.grid(ls=':', lw=0.5, color='#DDDDDD', zorder=0)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc='lower right', frameon=True, framealpha=0.93,
              handlelength=1.5, columnspacing=0.8, borderpad=0.35,
              labelspacing=0.3)

    # 上限提示（竖直虚线）
    ax.text(8.4, 0.845, '$N_{cell}$ = 7.94', fontsize=6.6, color=C['grey'],
            ha='left', va='top')
    # 退化起点
    ax.annotate('degradation onset\n$P_{real}<7$ px\n(≈ one cell per true pixel)',
                xy=(5.6, 0.483), xytext=(11.5, 0.485), fontsize=6.6,
                color=C['red'], va='center', ha='left', linespacing=1.35,
                arrowprops=dict(arrowstyle='->', lw=0.6, color=C['red'],
                                shrinkA=2, shrinkB=2))
    # 平坦区间说明
    ax.text(290, 0.60,
            'range = 0.027 over 5× resampling (4 seqs)\n'
            'vs 0.663 for $N_{cell}$',
            fontsize=6.6, ha='right', va='center', style='italic',
            linespacing=1.4)

    save(fig, 'fig5_resolution_degradation')


# ================================================================ 图 6
def fig6_sensitivity():
    """三个可动量在同一把尺子上的极差。"""
    labels = ['$N_{cell}$\n5.73→11.90', '$P_{real}$\n15.8→79.1 px',
              '$\\rho$\n0.69→1.70']
    vals = [0.6628, 0.0274, 0.0153]
    notes = ['normalized geometry', 'true resolution', 'search range']
    cols = [C['red'], C['orange'], C['blue']]

    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    y = np.arange(3)[::-1]
    ax.barh(y, vals, height=0.46, color=cols, alpha=0.90, edgecolor='white')

    for yy, v, nt in zip(y, vals, notes):
        ax.text(v + 0.014, yy + 0.02, '%.4f' % v, va='center', ha='left',
                fontsize=7.8, fontweight='bold')
        ax.text(v + 0.014, yy - 0.15, nt, va='center', ha='left',
                fontsize=6.2, color=C['grey'])

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.65, 2.55)
    ax.set_xlabel('Success range over the scanned interval')
    ax.grid(axis='x', ls=':', lw=0.5, color='#DDDDDD', zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)

    # 与 N_cell 的倍数关系（放在右侧空白）
    ax.text(0.78, y[1], '24× smaller\nthan $N_{cell}$', fontsize=6.6,
            color=C['orange'], ha='left', va='center', linespacing=1.35)
    ax.text(0.78, y[2], '43× smaller\nthan $N_{cell}$', fontsize=6.6,
            color=C['blue'], ha='left', va='center', linespacing=1.35)

    save(fig, 'fig6_sensitivity')


def main():
    print('generating figures ->', OUT)
    for f in (fig1_config, fig2_schematic, fig3_profiles,
              fig4_matrix, fig5_degrade, fig6_sensitivity):
        f()
    print('done')


if __name__ == '__main__':
    main()
