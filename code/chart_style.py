"""
Name: chart_style.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Shared paths, colors and chart helpers for the cart abandonment analysis.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_DIR = os.path.join(ROOT, 'data', 'raw')
PROC_DIR = os.path.join(ROOT, 'data', 'processed')
FIG_DIR = os.path.join(ROOT, 'output', 'eda', 'figures')
TAB_DIR = os.path.join(ROOT, 'output', 'eda', 'tables')
COURSE_CODE_DIR = os.path.join(ROOT, 'course_code')

for folder in [PROC_DIR, FIG_DIR, TAB_DIR]:
    os.makedirs(folder, exist_ok = True)

# Colors
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'
YELLOW = '#eda100'
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
DIVERGING = ['#256abf', '#86b6ef', '#f0efec', '#f0a39b', '#c93b3b']

plt.rcParams.update({
    'font.family': ['Segoe UI', 'DejaVu Sans'],
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.titlelocation': 'left',
    'axes.edgecolor': AXIS,
    'axes.labelcolor': INK2,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
})


def style_axes(ax, grid_axis = 'y'):
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.tick_params(length = 0)
    if grid_axis:
        ax.grid(axis = grid_axis, color = GRID, linewidth = 0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)


def new_figure(nrows = 1, ncols = 1, figsize = (8.0, 4.0), grid_axis = 'y', **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize = figsize, **kwargs)
    for ax in (axes.flat if hasattr(axes, 'flat') else [axes]):
        style_axes(ax, grid_axis)
    return fig, axes


def rate_bars(ax, table, title, overall, xlabel = None, rate_col = 'Abandon Rate', n_col = 'N'):
    """Bar chart of abandonment rate (%) by level, with the overall rate as a dashed line."""
    labels = [str(i) for i in table.index]
    values = table[rate_col].values * 100.0
    ax.bar(labels, values, color = BLUE, width = 0.64)
    ax.axhline(overall * 100.0, color = MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
    for i, (v, n) in enumerate(zip(values, table[n_col].values)):
        ax.text(i, v + 1.5, f'{v:.0f}%', ha = 'center', color = INK, fontsize = 8.5)
        ax.text(i, 2.0, f'{n:,}', ha = 'center', color = '#ffffff', fontsize = 7)
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.tick_params(axis = 'x', labelsize = 8 if len(labels) <= 6 else 7)
    if xlabel:
        ax.set_xlabel(xlabel)


def save(fig, name):
    path = os.path.join(FIG_DIR, name + '.png')
    fig.savefig(path, dpi = 160, bbox_inches = 'tight')
    plt.close(fig)
    return path
