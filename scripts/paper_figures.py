"""Draw the figures of the paper's examples from the current results.

    python -m scripts.paper_figures [--out results/figures] [--samples 3000] [--seed 0]

Figures (file names are those used by the paper):
  ex30_rev.png             Fig. 2: Duffing, non-convex sets, reachable set over [0, T] (gray) and
                           within the KRTB bounds (orange), one simulated trajectory (dashed)
  ex31_rev.png             Fig. 3: the same for the disjoint target
  ex4_rev.png              Fig. 6: stable limit cycle, the two reach-time windows within the horizon and the
                           target that is not reached
  ex5_rev.png              Fig. 7: saddle point system, backward reachable set of the target set
  ex60_w1000_h400_new.png  Fig. 8(a): cart-pole states and pole position over time, the unsafe sets,
                           the collision-time bounds (red) and the reach-time bounds (blue)
  ex62_new.png             Fig. 8(b): cart-pole snapshots within the reach-time horizon, the wall of X_U^2
  ex61_new.png             Fig. 8(c): cart-pole snapshots within the collision-time bounds, the wall of X_U^1
  ex70_rev.png             Fig. 9: multi-agent consensus, the communication graph read from the coupling terms of
                           the benchmark, the nodes numbered as the agents of Table I and placed as in the
                           earlier figure; its data also holds the principal eigenvalues that the paper lists
                           next to the graph (the tabular is written by scripts.paper_table)
  ex71_rev.png             Fig. 10: multi-agent consensus, the reachable sets of the agents over the horizon,
                           each in the agent's plane, with the initial, target and unsafe sets
Next to each figure a JSON file records the data it was drawn from (bounds, horizon, sample
counts, the trajectory shown; for a phase-plane figure also its view and the box around what is
drawn). The phase-plane figures share one axes rectangle, so that they are the same size; their
ranges are centred on what is drawn; their vector field is drawn more sparsely than in the report
(PAPER_DENSITY), since they stand alone in the paper; their labels and annotations are placed
automatically where they cover none of the drawn content, the name of each set beside that set,
clearly nearer to it than to any other set and apart from the other names; the trajectory shown starts at the
centre of the initial set. The reach-time bounds are read from results/summary/krtb, the
trajectories are simulated with tools.common.simulate from the benchmark's own vector field.
"""

import argparse
import math
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from scripts.paper_table import numbered_eigenvalues, principal_eigenvalues  # noqa: E402
from tools.common import jsonio, load_benchmark, paths  # noqa: E402
from tools.common.results import summary_path  # noqa: E402
from tools.common.sets import Box, Union  # noqa: E402
from tools.common.simulate import simulate  # noqa: E402

OUT_DIR = paths.RESULTS_DIR / "figures"
KRTB_SETTING = "setting_0"

# The style of the paper's figures. scripts.report draws its figures to the same standard.
STYLE = {
    "stream": "#b4bcd9", "initial": "#3457d5", "initial_edge": "#1b2f8a", "target": "#b22222", "target_edge": "#7a1414",
    "reach": "#8f8f8f", "within": "#ff8c00", "trajectory": "black",
    "font": 20, "label": 24, "axis": 25, "tick": 19,
}
# Font sizes are in points of the saved figure. The paper prints the phase-plane figures at 0.7 of the column
# width (2.44 in) and a figure of PHASE_FIGSIZE at 0.37 of its size: tick labels 7 pt, axis titles 9.3 pt, set
# names 8.9 pt and annotations 7.4 pt, against 10 pt text and 8 pt captions.
FONT = ["DejaVu Sans"]
PHASE_FIGSIZE = (6.6, 6.2)  # the phase-plane figures (Figs. 2, 3, 6, 7 and 10), saved at 150 dpi
PHASE_AXES = {"left": 0.18, "right": 0.975, "bottom": 0.14, "top": 0.975}  # the same axes rectangle in every figure
STREAM = {"grid": 60, "linewidth": 0.8, "density": 1.6, "arrowsize": 1.1}  # the vector field behind them
PAPER_DENSITY = 1.0  # ... and behind the paper's own figures, which stand alone and are read at a larger size
PHASE_OPTIONS = {  # arguments of figure_duffing for the phase-plane figures other than Figs. 2 and 3; the
    # ranges are centred on what is drawn, as are the default ranges of figure_duffing for Figs. 2 and 3
    # the unreachable target of NL-SLC_UNR_BOX is drawn as well
    "ex4_rev.png": {"xlim": (-1.4, 1.95), "ylim": (-1.65, 1.65), "other": "NL_SLC_FIN_UNR_BOX"},
    # the backward reachable set over the time horizon of the benchmark
    "ex5_rev.png": {"xlim": (-1.1, 2.4), "ylim": (-1.4, 2.1), "t_end": 1.3},
}
FIGURES = {  # paper file name -> (benchmark, drawing function)
    "ex30_rev.png": ("DUFF_FIN_REA_NONCONVEX_LEVEL_SET", "duffing"),
    "ex31_rev.png": ("DUFF_FIN_REA_DISJOINT_BOX", "duffing"),
    "ex4_rev.png": ("NL_SLC_FIN_REA_BOX", "duffing"),
    "ex5_rev.png": ("NL_EIG_FIN_BACKWARD_REA_BOX", "duffing"),
    "ex60_w1000_h400_new.png": ("CP_LQR_FIN_REA_UNSAFE", "cartpole_time"),
    "ex62_new.png": ("CP_LQR_FIN_REA_UNSAFE", "cartpole_reach"),
    "ex61_new.png": ("CP_LQR_FIN_REA_UNSAFE", "cartpole_collision"),
    "ex70_rev.png": ("MAS_CON_FIN_REA_BOX", "mas_graph"),
    "ex71_rev.png": ("MAS_CON_FIN_REA_BOX", "multiagent"),
}


def bounds_of(bid, setting=KRTB_SETTING):
    """The KRTB reach-time bounds and the witness of a benchmark."""
    record = jsonio.read_json(summary_path("krtb", bid, setting))
    return [tuple(map(float, iv)) for iv in record["reach_time_bounds"]], (record["extra"].get("witness") or {}).get("x0")


def ceil2(x):
    return math.ceil(100 * x - 1e-9) / 100


def fmt(iv, digits=2):
    """[a, b] with `digits` decimals; an integer end (the horizon) without decimals."""
    return "[" + ", ".join(f"{v:g}" if float(v).is_integer() else f"{v:.{digits}f}" for v in iv) + "]"


# ----------------------------------------------------------------------------- phase plane (Figs. 2, 3, 6 and 7)


def phase_figure():
    """A phase-plane figure of the paper's size, in its font."""
    plt.rcParams["font.family"] = FONT
    return plt.subplots(figsize=PHASE_FIGSIZE)


def draw_streamlines(ax, rhs, xlim, ylim, density=STREAM["density"]):
    """The vector field as light streamlines behind everything, as in Figs. 2 and 3."""
    gx, gy = np.meshgrid(np.linspace(*xlim, STREAM["grid"]), np.linspace(*ylim, STREAM["grid"]))
    with np.errstate(all="ignore"):
        F = rhs(np.c_[gx.ravel(), gy.ravel()])
    F = np.where(np.isfinite(F), F, 0.0)
    ax.streamplot(gx, gy, F[:, 0].reshape(gx.shape), F[:, 1].reshape(gx.shape), color=STYLE["stream"],
                  linewidth=STREAM["linewidth"], density=density, arrowsize=STREAM["arrowsize"], zorder=1)


def finish_phase_axes(ax, xlim, ylim, xlabel="$x_1$", ylabel="$x_2$"):
    """Limits, labels and tick sizes of the paper's phase-plane axes, in the fixed axes rectangle:
    the plot area is the same in every figure, whatever is drawn or written in it."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, fontsize=STYLE["axis"])
    ax.set_ylabel(ylabel, fontsize=STYLE["axis"])
    ax.tick_params(labelsize=STYLE["tick"])
    ax.figure.subplots_adjust(**PHASE_AXES)


# ----------------------------------------------------------------------------- placing text

LABEL_GAP = 0.06  # data units kept clear around a text box
ARROW_CLEARANCE = 0.03  # an arrow passing closer than this to a drawn point counts as crossing it
TIP_RADIUS = 0.08  # ... except around its tip, which by design ends on the region it points at
ARROW_LENGTH = 0.35  # the preferred length of an annotation's arrow (data units)
SET_LABEL_GAP = 0.05  # between a set and its name
AMBIGUITY_MARGIN = 0.15  # a set's name is at least this much nearer to its own set than to any other set
NAME_SPACING = 0.2  # ... and at least this far from the names of the other sets
SAME_PLACE = 0.2  # reachable sets of two intervals whose centres are closer than this share one annotation


def text_size(ax, text, fontsize):
    """Width and height of a text in data units (the axes limits and position must be final)."""
    t = ax.text(0, 0, text, fontsize=fontsize)
    bb = t.get_window_extent(renderer=ax.figure.canvas.get_renderer())
    t.remove()
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x1 - x0, y1 - y0


def box_points(x, y, w, h, step=0.03):
    """Points filling a box, to count a placed text as an obstacle for the next one."""
    gx, gy = np.meshgrid(np.arange(x, x + w + step, step), np.arange(y, y + h + step, step))
    return np.c_[gx.ravel(), gy.ravel()]


def points_near_segment(P, a, b, clearance, tip_radius=0.0):
    """How many of the points P lie within `clearance` of the segment a-b, ignoring those within
    `tip_radius` of b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    near = np.linalg.norm(P - (a + t[:, None] * ab), axis=1) < clearance
    return int(np.sum(near & (np.linalg.norm(P - b, axis=1) >= tip_radius)))


def inside_axes(ax, x, y, w, h):
    """Whether the w x h text box at (x, y) lies inside the axes, LABEL_GAP clear of the frame."""
    (x_lo, x_hi), (y_lo, y_hi) = ax.get_xlim(), ax.get_ylim()
    g = LABEL_GAP
    return x >= x_lo + g and y >= y_lo + g and x + w <= x_hi - g and y + h <= y_hi - g


def covered_points(obstacles, x, y, w, h):
    """How many obstacle points the w x h text box at (x, y) covers, with LABEL_GAP around it."""
    g = LABEL_GAP
    return int(np.sum((obstacles[:, 0] >= x - g) & (obstacles[:, 0] <= x + w + g)
                      & (obstacles[:, 1] >= y - g) & (obstacles[:, 1] <= y + h + g)))


def box_distance(a, b):
    """The distance between two boxes [[x_lo, x_hi], [y_lo, y_hi]], 0 where they overlap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gap = np.maximum(0.0, np.maximum(a[:, 0] - b[:, 1], b[:, 0] - a[:, 1]))
    return float(np.hypot(*gap))


def clear_spot(ax, w, h, candidates, obstacles, anchor=None, region=None):
    """The lower-left corner (x, y) of the w x h text box, chosen among the candidates: inside the axes,
    covering the fewest obstacle points and, among equals, nearest to `anchor`.

    With `region` (points of what the text describes), the text gets an arrow to the region's point nearest
    to it, and the obstacle points that the arrow would cross count as covered too. Returns (x, y, tip)."""
    best = None
    for x, y in candidates:
        if not inside_axes(ax, x, y, w, h):
            continue
        covered = covered_points(obstacles, x, y, w, h)
        c = np.array([x + w / 2, y + h / 2])
        tip = None
        if region is not None:
            tip = region[np.argmin(np.linalg.norm(region - c, axis=1))]
            # the arrow leaves the box's edge; the obstacles it crosses on its way count, those at its tip do not
            start = c + (tip - c) * min(1.0, (w / 2) / max(abs(tip[0] - c[0]), 1e-9), (h / 2) / max(abs(tip[1] - c[1]), 1e-9))
            covered += points_near_segment(obstacles, start, tip, ARROW_CLEARANCE, TIP_RADIUS)
        if tip is not None:  # among clear spots, the one whose arrow has the preferred length
            dist = abs(float(np.linalg.norm(tip - start)) - ARROW_LENGTH)
        else:
            dist = 0.0 if anchor is None else float(np.linalg.norm(c - np.asarray(anchor)))
        key = (covered, dist)
        if best is None or key < best[0]:
            best = (key, (x, y, tip))
    return best[1]


def label_set(ax, s, text, obstacles, others=(), names=()):
    """Write the name of a set next to it; returns the points of the text box and the box.

    The name stands SET_LABEL_GAP from the set's extent: beside one of its sides, centred on any point of that
    side, or at a corner. Of these places it takes the one that covers the fewest drawn points; among equals,
    one that is AMBIGUITY_MARGIN nearer to its own set than to any of `others` (the extents of the other sets
    drawn) and NAME_SPACING away from the `names` already written (their boxes), so that it cannot be read as
    the name of another set; then the one nearest to the set, at a side rather than a corner. Points inside
    the set's extent do not count as covered: the name never goes there."""
    own = extent(s)
    (x0, x1), (y0, y1) = own
    obstacles = obstacles[~((obstacles[:, 0] >= x0) & (obstacles[:, 0] <= x1)
                            & (obstacles[:, 1] >= y0) & (obstacles[:, 1] <= y1))]
    w, h = text_size(ax, text, STYLE["label"])
    g = SET_LABEL_GAP
    xs, ys = np.linspace(x0, x1, 5) - w / 2, np.linspace(y0, y1, 5) - h / 2  # centred on points of a side
    candidates = ([(x, y1 + g) for x in xs] + [(x, y0 - g - h) for x in xs]  # above, below
                  + [(x1 + g, y) for y in ys] + [(x0 - g - w, y) for y in ys]  # right, left
                  + [(x1 + g, y1 + g), (x0 - g - w, y1 + g), (x1 + g, y0 - g - h), (x0 - g - w, y0 - g - h)])
    best = None
    for x, y in candidates:
        if not inside_axes(ax, x, y, w, h):
            continue
        box = [[x, x + w], [y, y + h]]
        d_own = box_distance(box, own)
        ambiguous = (any(box_distance(box, o) < d_own + AMBIGUITY_MARGIN for o in others)
                     or any(box_distance(box, n) < NAME_SPACING for n in names))
        off_centre = float(np.hypot(x + w / 2 - (x0 + x1) / 2, y + h / 2 - (y0 + y1) / 2))
        key = (covered_points(obstacles, x, y, w, h), ambiguous, round(d_own, 3), off_centre)
        if best is None or key < best[0]:
            best = (key, (x, y))
    x, y = best[1]
    ax.text(x, y, text, fontsize=STYLE["label"], ha="left", va="bottom", zorder=8)
    return box_points(x, y, w, h), [[x, x + w], [y, y + h]]


def annotate_region(ax, text, region, obstacles, step=0.1, fontsize=STYLE["font"]):
    """Write `text` (two lines) with an arrow to the nearest point of `region`, on the spot of a grid over the
    axes that covers the least and whose arrow crosses the least; returns the points of the text box."""
    w, h = text_size(ax, text, fontsize)
    (x_lo, x_hi), (y_lo, y_hi) = ax.get_xlim(), ax.get_ylim()
    candidates = [(x, y) for x in np.arange(x_lo, x_hi, step) for y in np.arange(y_lo, y_hi, step)]
    region = np.asarray(region)[::max(1, len(region) // 2000)]
    x, y, tip = clear_spot(ax, w, h, candidates, obstacles, region=region)
    ax.annotate(text, xy=tuple(tip), xytext=(x, y), fontsize=fontsize, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "lw": 1.3, "shrinkB": 2}, zorder=9)
    return box_points(x, y, w, h)


def central_point(s, rng):
    """A point in the middle of a set: the centre of a box, else the sample nearest to the samples' mean."""
    if isinstance(s, Box):
        return s.bounds.mean(axis=1)
    P = s.sample(2000, rng)
    return P[np.argmin(np.linalg.norm(P - P.mean(axis=0), axis=1))]


def draw_set(ax, s, color, edge, label=None, where="above", n=400):
    """A box as a rectangle, anything else as the filled zero sub-level set of its inside function;
    the label, if any, above or below the set."""
    if isinstance(s, Box):
        (x0, x1), (y0, y1) = s.bounds
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, edgecolor=edge, lw=1.2, zorder=6))
        cx, top, bottom = (x0 + x1) / 2, y1, y0
    else:
        (x0, x1), (y0, y1) = s.bounding_box()
        gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        g = s.inside_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contourf(gx, gy, g, levels=[-np.inf, 0], colors=[color], zorder=6)
        ax.contour(gx, gy, g, levels=[0], colors=[edge], linewidths=1.2, zorder=6)
        inside = np.c_[gx.ravel(), gy.ravel()][g.ravel() <= 0]
        cx, top, bottom = inside[:, 0].mean(), inside[:, 1].max(), inside[:, 1].min()
    if label is None:
        return
    if where == "above":
        ax.text(cx + 0.12, top + 0.02, label, fontsize=STYLE["label"], ha="center", va="bottom", zorder=8)
    else:
        ax.text(cx + 0.12, bottom - 0.03, label, fontsize=STYLE["label"], ha="center", va="top", zorder=8)


def extent(s, n=400):
    """The extent [[x_lo, x_hi], [y_lo, y_hi]] of a set as it is drawn: of a box, else of the zero sub-level set
    of its inside function within its bounding box."""
    if isinstance(s, Box):
        return np.asarray(s.bounds, float)
    (x0, x1), (y0, y1) = s.bounding_box()
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    P = np.c_[gx.ravel(), gy.ravel()]
    P = P[s.inside_function(P) <= 0]
    return np.c_[P.min(axis=0), P.max(axis=0)]


def content_box(points, sets):
    """The box [[x_lo, x_hi], [y_lo, y_hi]] around everything drawn in a phase-plane figure apart from the
    vector field and the texts: the reachable set, the trajectory and the sets."""
    E = np.array([np.c_[P.min(axis=0), P.max(axis=0)] for P in points] + [extent(s) for s in sets])
    return np.c_[E[:, :, 0].min(axis=0), E[:, :, 1].max(axis=0)]


def reachable_points(bm, horizon, n_samples, rng, n_points):
    """Trajectory points of sampled initial states: (times, states) stacked over all samples."""
    X0 = np.vstack([bm.initial_set.sample(n_samples - n_samples // 3, rng), bm.initial_set.boundary_sample(n_samples // 3, rng)])
    T, X = [], []
    for x0 in X0:
        t, x, _ = simulate(bm.problem_system, x0, horizon, n_points=n_points)
        T.append(t)
        X.append(x)
    return np.concatenate(T), np.vstack(X), len(X0)


def figure_duffing(bid, n_samples, rng, xlim=(-1.2, 1.9), ylim=(-0.95, 2.15), t_end=None, other=None,
                   density=STREAM["density"]):
    """The reachable set of a 2D benchmark within its KRTB reach-time bounds (orange) and outside them (grey),
    with a trajectory through the middle of the initial set, up to t_end (default: the end of the last bound
    rounded up to 0.01 s). Figs. 2 and 3 use the default ranges. `density` is that of the streamlines.

    The ranges of the paper's figures are centred on what is drawn (content_box), not on the origin: the
    margins left and right of it are equal, and so are those below and above it. Figs. 2 and 3 share one view,
    centred on the content of both.

    `other` is a second benchmark with the same system and initial set whose reach-time bounds are empty. Its
    target set is drawn too, and the two target sets are named X_F^1 (of `bid`) and X_F^2 (of `other`).

    A backward benchmark is drawn as the forward problem of the paper that it restates: its initial set is the
    paper's target set X_F and its target set the paper's initial set X_0, the trajectories follow -f from X_F and
    the streamlines show f."""
    bm = load_benchmark(bid)
    ob = load_benchmark(other) if other else None
    backward = bm.direction == "backward"
    intervals, _ = bounds_of(bid)
    if ob is not None and (backward or bounds_of(other)[0]):
        raise ValueError(f"{other}: needs a forward benchmark and empty reach-time bounds")
    t_end = ceil2(max(hi for _, hi in intervals)) if t_end is None else float(t_end)
    horizon = (0.0, t_end)
    T, X, n0 = reachable_points(bm, horizon, n_samples, rng, n_points=int(300 * t_end))
    within = np.zeros(len(T), dtype=bool)
    for lo, hi in intervals:
        within |= (T >= lo) & (T <= hi)
    x0 = np.asarray(central_point(bm.initial_set, rng), float)  # a trajectory through the middle of the reachable set
    t_w, X_w, _ = simulate(bm.problem_system, x0, horizon, n_points=int(300 * t_end))

    # the sets with their names in the paper and their roles there
    if backward:
        sets = [(bm.target_set, "$X_0$", "initial"), (bm.initial_set, "$X_F$", "target")]
    else:
        targets = bm.target_set.sets if isinstance(bm.target_set, Union) else [bm.target_set]
        # several targets are numbered from the top, as in the paper (X_F^0 is reached first)
        targets = sorted(targets, key=lambda s: -s.bounding_box()[1, 1])
        names = ["$X_F$"] if len(targets) == 1 else [f"$X_F^{k}$" for k in range(len(targets))]
        if ob is not None:
            targets, names = [bm.target_set, ob.target_set], ["$X_F^1$", "$X_F^2$"]
        sets = [(bm.initial_set, "$X_0$", "initial")] + [(s, name, "target") for s, name in zip(targets, names)]

    fig, ax = phase_figure()
    finish_phase_axes(ax, xlim, ylim)  # first: the text placement below measures texts in data units
    draw_streamlines(ax, bm.system.rhs, xlim, ylim, density)
    ax.scatter(X[~within, 0], X[~within, 1], s=1.5, color=STYLE["reach"], lw=0, zorder=2, rasterized=True)
    ax.scatter(X[within, 0], X[within, 1], s=1.5, color=STYLE["within"], lw=0, zorder=3, rasterized=True)
    ax.plot(X_w[:, 0], X_w[:, 1], "--", color=STYLE["trajectory"], lw=1.2, zorder=4)
    for s, _, role in sets:
        draw_set(ax, s, STYLE[role], STYLE[role + "_edge"])
    # texts go where they cover nothing that is drawn: the reachable set, the trajectory, the sets, other texts
    obstacles = [X[::max(1, len(X) // 40000)], X_w]
    for s, _, _ in sets:
        obstacles.append(s.sample(300, rng))
    extents, names = [extent(s) for s, _, _ in sets], []
    for k, (s, name, _) in enumerate(sets):
        points, name_box = label_set(ax, s, name, np.vstack(obstacles), extents[:k] + extents[k + 1:], names)
        obstacles.append(points)
        names.append(name_box)
    # one annotation per interval, pointing at the orange points of that interval (upper one first); intervals
    # whose points lie at the same place (the passes of a periodic orbit) share one annotation
    what = "Backward reachable\nset in " if backward else "Reachable set in\n"
    groups = []  # [[intervals], points]
    for iv in intervals:
        R = X[(T >= iv[0]) & (T <= iv[1])]
        near = next((g for g in groups if np.linalg.norm(g[1].mean(axis=0) - R.mean(axis=0)) < SAME_PLACE), None)
        if near is None:
            groups.append([[iv], R])
        else:
            near[0].append(iv)
            near[1] = np.vstack([near[1], R])
    for ivs, R in sorted(groups, key=lambda g: -g[1][:, 1].mean()):
        obstacles.append(annotate_region(ax, what + " and\n".join(fmt(iv) for iv in ivs), R, np.vstack(obstacles)))
    data = {"benchmark": bid, "reach_time_bounds": intervals, "horizon": list(horizon), "num_initial_samples": n0,
            "view": [list(map(float, xlim)), list(map(float, ylim))],
            "content_box": content_box([X, X_w], [s for s, _, _ in sets]).round(4).tolist(),
            "trajectory_x0": x0.tolist(), "trajectory": {"t": t_w.round(4).tolist(), "x": X_w.round(5).tolist()}}
    if ob is not None:
        data = {**data, "other_benchmark": other, "other_reach_time_bounds": []}
    return fig, data


# ----------------------------------------------------------------------------- multi-agent consensus (Fig. 10)

UNSAFE_BENCHMARKS = {"$X_U^1$": "MAS_CON_FIN_UNR_SAFE_0", "$X_U^2$": "MAS_CON_FIN_UNR_SAFE_1"}  # their targets
MAS_STYLE = {"unsafe": "#ff8c00", "unsafe_edge": "#a35400"}  # the unsafe sets, orange as in the earlier figure
# The map behind the agents, as in the earlier figure: the image, its place in data coordinates, which is also
# the view, and its opacity.
MAS_MAP = {"image": Path(__file__).resolve().parent / "assets" / "base_map.png",
           "extent": (-2.8, 2.8, -2.8, 2.8), "alpha": 0.4}


def projections(s, planes):
    """The distinct projections of a box onto the planes, as 2D boxes."""
    out = []
    for i, j in planes:
        b = Box(np.asarray(s.bounds, float)[[i, j]])
        if not any(np.allclose(b.bounds, o.bounds) for o in out):
            out.append(b)
    return out


def figure_multiagent(bid, n_samples, rng):
    """The reachable sets of the agents over the time horizon (grey), each projected onto the agent's plane (the
    visualization planes of the benchmark, one per agent) and drawn in one axes, with the trajectory from the
    centre of the initial set (dashed) and the projections of the sets: the initial sets X_0^k, the target set X_F
    (a box shell around the origin whose hole is far too small to be seen) and the unsafe sets X_U^1 and X_U^2 (the
    targets of the two unreachable benchmarks). There is no vector field: an agent's velocity depends on the other
    agents. A map lies behind, as in the earlier figure; the view is the map, with the same span on both axes."""
    bm = load_benchmark(bid)
    horizon = tuple(map(float, bm.time_horizon))
    n_points = int(50 * horizon[1])
    T, X, n0 = reachable_points(bm, horizon, n_samples, rng, n_points=n_points)
    x0 = bm.initial_set.bounds.mean(axis=1)
    _, X_w, _ = simulate(bm.problem_system, x0, horizon, n_points=n_points)
    planes = [tuple(p) for p in bm.vis_dims]
    P = np.vstack([X[:, [i, j]] for i, j in planes])
    W = [X_w[:, [i, j]] for i, j in planes]
    R = float(bm.target_set.outer_radius)
    target = Box([[-R, R], [-R, R]])
    initial = [Box(bm.initial_set.bounds[[i, j]]) for i, j in planes]
    unsafe = [(name, b) for name, other in UNSAFE_BENCHMARKS.items()
              for b in projections(load_benchmark(other).target_set, planes)]
    sets = initial + [target] + [b for _, b in unsafe]
    box = content_box([P] + W, sets)
    view = MAS_MAP["extent"]
    xlim, ylim = view[:2], view[2:]

    fig, ax = phase_figure()
    ax.imshow(plt.imread(MAS_MAP["image"]), extent=view, alpha=MAS_MAP["alpha"], aspect="auto", zorder=0)
    finish_phase_axes(ax, xlim, ylim, xlabel="$x_i$", ylabel="$y_i$")
    ax.scatter(P[:, 0], P[:, 1], s=1.5, color=STYLE["reach"], lw=0, zorder=2, rasterized=True)
    for w in W:
        ax.plot(w[:, 0], w[:, 1], "--", color=STYLE["trajectory"], lw=1.0, zorder=4)
    for b in initial:
        draw_set(ax, b, STYLE["initial"], STYLE["initial_edge"])
    for _, b in unsafe:
        draw_set(ax, b, MAS_STYLE["unsafe"], MAS_STYLE["unsafe_edge"])
    draw_set(ax, target, STYLE["target"], STYLE["target_edge"])
    # names next to the sets where they cover the least; the small target, where all the agents meet, gets an arrow
    obstacles = [P[::max(1, len(P) // 60000)]] + W + [b.sample(300, rng) for b in sets]
    named = [(b, f"$X_0^{{{k}}}$") for k, b in enumerate(initial, start=1)] + [(b, name) for name, b in unsafe]
    names = []
    for b, name in named:
        points, name_box = label_set(ax, b, name, np.vstack(obstacles), [extent(o) for o in sets if o is not b],
                                     names)
        obstacles.append(points)
        names.append(name_box)
    annotate_region(ax, "$X_F$", target.sample(200, rng), np.vstack(obstacles), fontsize=STYLE["label"])
    data = {"benchmark": bid, "unsafe_benchmarks": list(UNSAFE_BENCHMARKS.values()),
            "reach_time_bounds": bounds_of(bid)[0], "horizon": list(horizon), "num_initial_samples": n0,
            "planes": [list(p) for p in planes], "view": [list(xlim), list(ylim)], "content_box": box.round(4).tolist(),
            "trajectory_x0": x0.tolist(), "map": MAS_MAP["image"].name}
    return fig, data


# The communication graph (Fig. 9). The earlier figure was drawn by networkx at random places, which cannot be
# drawn again; the nodes stand where they stood there: their centres, by agent, in inches of its 6.4 x 4.8 in canvas,
# measured from the image. The figure is the part of that canvas the paper showed (its trim), and the nodes, edges
# and labels have the sizes of the earlier figure (networkx: node_size 1000, linewidths and width 2, font_size 15),
# so that it prints as before.
GRAPH_NODES = {1: (1.23, 2.84), 2: (3.32, 2.73), 3: (1.33, 1.73), 4: (3.09, 3.57), 5: (5.33, 1.46), 6: (3.01, 0.85),
               7: (4.08, 1.79), 8: (5.05, 3.90)}
GRAPH_VIEW = ((0.90, 5.67), (0.51, 4.23))
GRAPH_STYLE = {"node_size": 1000, "linewidth": 2, "font": 15}


def communication_graph(bm, planes):
    """The edges between the agents, read from the coupling terms of the benchmark: agents k and l are neighbours
    when the equation of a coordinate of k has a term in the difference of that coordinate of k and l. Every
    coordinate must give the same graph, and no term may couple different coordinates."""
    coord_of = {i + 1: (k, c) for k, plane in enumerate(planes, start=1) for c, i in enumerate(plane)}
    graphs = []
    for c in range(len(planes[0])):
        edges = set()
        for k, plane in enumerate(planes, start=1):
            for pair in re.findall(r"x(\d+) - x(\d+)", bm.system.equations[plane[c]]):
                (k1, c1), (k2, c2) = (coord_of[int(i)] for i in pair)
                if c1 != c or c2 != c or k not in (k1, k2):
                    raise ValueError(f"agent {k}, coordinate {c + 1}: the term in x{pair[0]} - x{pair[1]} couples "
                                     "other coordinates or other agents")
                edges.add(tuple(sorted((k1, k2))))
        graphs.append(sorted(edges))
    if any(g != graphs[0] for g in graphs):
        raise ValueError("the coordinates of the agents are coupled on different graphs")
    return graphs[0]


def figure_mas_graph(bid):
    """The communication graph of the agents (Fig. 9), read from the benchmark, with the nodes numbered as the
    agents of Table I (agent k at the k-th visualization plane) and placed as in the earlier figure. The data
    also holds the principal eigenvalues of the KRTB result that the paper lists next to the graph, numbered by
    k as there."""
    bm = load_benchmark(bid)
    planes = [tuple(p) for p in bm.vis_dims]
    if sorted(GRAPH_NODES) != list(range(1, len(planes) + 1)):
        raise ValueError(f"{bid} has {len(planes)} agents, the graph places {len(GRAPH_NODES)}")
    edges = communication_graph(bm, planes)
    (x0, x1), (y0, y1) = GRAPH_VIEW
    fig = plt.figure(figsize=(x1 - x0, y1 - y0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    for a, b in edges:
        (xa, ya), (xb, yb) = GRAPH_NODES[a], GRAPH_NODES[b]
        ax.plot([xa, xb], [ya, yb], color="black", lw=GRAPH_STYLE["linewidth"], zorder=1)
    xs, ys = zip(*GRAPH_NODES.values())
    ax.scatter(xs, ys, s=GRAPH_STYLE["node_size"], color="white", edgecolors="black",
               linewidths=GRAPH_STYLE["linewidth"], zorder=2)
    for k, (x, y) in GRAPH_NODES.items():
        ax.text(x, y, str(k), fontsize=GRAPH_STYLE["font"], ha="center", va="center", zorder=3)
    data = {"benchmark": bid, "edges": [list(e) for e in edges],
            "nodes": {str(k): list(p) for k, p in GRAPH_NODES.items()}, "view": [list(v) for v in GRAPH_VIEW],
            # k -> [real, imaginary], as in the paper
            "principal_eigenvalues": {str(k): [re, im] for k, re, im in numbered_eigenvalues(principal_eigenvalues())}}
    return fig, data


# ----------------------------------------------------------------------------- cart-pole (Fig. 8)

WALL_BENCHMARKS = {"X_U^1": "CP_LQR_FIN_REA_UNSAFE", "X_U^2": "CP_LQR_FIN_UNR_SAFE"}
# Font sizes (points of the saved figure) of the cart-pole figure. The paper prints (a) at the column width,
# 0.35 of its size (texts 8 pt, the axis title 9 pt), and (b) and (c) side by side at one height, about 0.33 of
# theirs (tick labels about 7 pt, texts 7 to 8 pt and axis titles 8.5 pt).
TIME_FONT = {"tick": 23, "axis": 26, "legend": 23, "wall": 23, "note": 23}
SNAPSHOT_FONT = {"tick": 22, "axis": 27, "time": 25, "wall": 23}
# Colours of (a), in those of the other figures: the unsafe sets orange (X_U^2, inside X_U^1, darker), the
# collision-time bounds red and the reach-time bounds blue (as the caption says), the pole position black (the
# mass in (b) and (c)); the four states in a set checked for colour-blind separation (all pairs).
TIME_COLORS = {"states": ("#3457d5", "#56b4e9", "#66a61e", "#c2417d"), "pole": "black", "unsafe": "#ff8c00",
               "collision": "#b22222", "reach": "#3457d5"}


def cartpole_walls():
    """The walls w of the unsafe sets {p + l sin(theta) >= w}, read from the targets 'w - x1 - sin(x3)' of the configs."""
    return {name: float(load_benchmark(bid).raw["target_sets"][0]["function"].split(" - ")[0])
            for name, bid in WALL_BENCHMARKS.items()}


def wall_label(name, wall):
    return f"${name}=\\{{x\\,|\\,p+l\\sin{{(\\theta)}}\\geq {wall:g}\\}}$"


def cartpole_trajectory(bm, t_end, n_points=2401):
    x0 = bm.initial_set.bounds[:, 0]  # the initial set is a point
    t, X, _ = simulate(bm.problem_system, x0, (0.0, t_end), n_points=n_points)
    l = bm.raw["system"]["parameters"]["l"]
    return t, X, X[:, 0] + l * np.sin(X[:, 2])


def cartpole_bounds():
    """Collision-time bounds (unsafe benchmark) and reach-time bounds (convergence benchmark)."""
    collision, _ = bounds_of("CP_LQR_FIN_REA_UNSAFE")
    reach, _ = bounds_of("CP_LQR_FIN_REA_CONVERGE")
    return collision[0], reach[0]


def figure_cartpole_time(bid):
    bm = load_benchmark(bid)
    collision, reach = cartpole_bounds()
    t_end = float(load_benchmark("CP_LQR_FIN_REA_CONVERGE").time_horizon[1])
    t, X, tip = cartpole_trajectory(bm, t_end)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for k, (name, c) in enumerate(zip(("p", "v", r"$\theta$", r"$\dot{\theta}$"), TIME_COLORS["states"])):
        ax.plot(t, X[:, k], color=c, lw=1.4, label=name)
    ax.plot(t, tip, color=TIME_COLORS["pole"], lw=2.6, label="Pole position")
    walls = cartpole_walls()
    w1, w2 = walls["X_U^1"], walls["X_U^2"]
    # room for the band of X_U^2 above its wall and for the annotations of the bounds below the curves
    ylim = (min(-1.5, X.min() - 1.8), max(2.5, X.max() + 0.3, w2 + 1.0))
    ax.axhspan(w1, ylim[1], color=TIME_COLORS["unsafe"], alpha=0.2, lw=0, zorder=0)
    ax.axhspan(w2, ylim[1], color=TIME_COLORS["unsafe"], alpha=0.3, lw=0, zorder=0)
    # the wall labels at the right end of their bands, where the state has settled; the legend is above the axes
    x_text = 0.45 * t_end
    for name, y in (("X_U^2", (w2 + ylim[1]) / 2), ("X_U^1", (w1 + w2) / 2)):
        ax.text(0.985 * t_end, y, wall_label(name, walls[name]), fontsize=TIME_FONT["wall"], va="center", ha="right")
    ax.axvspan(*collision, fc=TIME_COLORS["collision"], alpha=0.22, lw=0, zorder=0)
    ax.axvspan(*reach, fc=TIME_COLORS["reach"], alpha=0.18, lw=0, zorder=0)
    for x, c in ((collision[1], "collision"), (reach[0], "reach")):  # the inner edges of the bands
        ax.axvline(x, color=TIME_COLORS[c], lw=1.2, alpha=0.8, zorder=1)
    ax.set_xlabel("t", fontsize=TIME_FONT["axis"])
    ax.tick_params(labelsize=TIME_FONT["tick"])
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0, 1.0, 0.0), mode="expand", ncol=5,
              fontsize=TIME_FONT["legend"], frameon=False, borderaxespad=0.2, handlelength=1.6)  # the full width
    ax.set_xlim(0, t_end)
    ax.set_ylim(*ylim)
    fig.tight_layout(pad=0.3)  # the axes as wide as the tick labels allow
    # the bounds below the curves, standing on one line near the bottom, placed once the layout is final (texts
    # inside the axes do not change it): the reach text inside its band, in two lines or else three, when it fits
    # there, else left of the band with an arrow; the collision text right of its band with an arrow (the band is
    # narrow)
    y_low = ylim[0] + 0.25
    arrow = {"arrowstyle": "->", "lw": 1.5}
    collision_text = f"Collision-time bounds\n{fmt(collision, 3)}"
    y_note = y_low + text_size(ax, collision_text, TIME_FONT["note"])[1] / 2  # the middle of its two lines
    ax.annotate(collision_text, xy=(collision[1], y_note), xytext=(collision[1] + 0.55, y_note),
                fontsize=TIME_FONT["note"], va="center", arrowprops=arrow)
    reach_text = f"Reach-time bounds\n{fmt(reach, 3)}"
    fits = [text for text in (reach_text, f"Reach-time\nbounds\n{fmt(reach, 3)}")
            if text_size(ax, text, TIME_FONT["note"])[0] < 0.95 * (reach[1] - reach[0])]
    if fits:
        ax.text((reach[0] + reach[1]) / 2, y_low, fits[0], fontsize=TIME_FONT["note"], va="bottom", ha="center")
    else:
        right = reach[0] > 0.5 * t_end
        ax.annotate(reach_text, xy=(reach[0], y_note), xytext=(reach[0] - 0.35 if right else x_text, y_note),
                    fontsize=TIME_FONT["note"], va="center", ha="right" if right else "left", arrowprops=arrow)
    box = ax.get_position()
    data = {"benchmark": bid, "collision_time_bounds": list(collision), "reach_time_bounds": list(reach),
            "horizon": [0.0, t_end], "x0": bm.initial_set.bounds[:, 0].tolist(),
            "axes_left_right": [round(box.x0, 4), round(box.x1, 4)],  # fractions of the width, to align (b) and (c)
            "trajectory": {"t": t.round(4).tolist(), "x": X.round(5).tolist(), "pole_position": tip.round(5).tolist()}}
    return fig, data


RAIL, WALL_TOP, YLIM = 1.45, 0.95, (-0.3, 1.95)  # snapshots: overhead rail, top of the walls, vertical range
# The snapshots (b) and (c) share one scale (inches per unit of p and of height) and the same margins (inches), so
# the two images have the same height and, printed at one height, the same scale and font size. LABEL_DROP is the
# distance from the bottom of the axes down to the label p, below the tick labels.
SNAPSHOT_SCALE = 1.37
SNAPSHOT_MARGINS = {"left": 0.12, "right": 0.12, "bottom": 0.9, "top": 0.1, "gap": 0.15}
LABEL_DROP = 0.47


def draw_cartpole(ax, p, theta, l, alpha, cart_color, pole_color, tip_color, lw=2.2, size=0.05, zorder=3):
    """The cart on the overhead rail and the pole hanging from it (theta from the hanging vertical)."""
    w, h = 0.8, 0.18
    ax.add_patch(Rectangle((p - w / 2, RAIL), w, h, facecolor=cart_color, edgecolor="black", lw=1.2, alpha=alpha, zorder=zorder))
    tip = (p + l * np.sin(theta), RAIL - l * np.cos(theta))
    ax.plot([p, tip[0]], [RAIL, tip[1]], color=pole_color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([tip[0]], [tip[1]], "o", color=tip_color, ms=14, alpha=alpha, zorder=zorder + 2)
    return tip


def draw_scene(ax, x_lo, x_hi):
    """The floor (hatched below) and the overhead rail."""
    ax.axhline(0, color="black", lw=2, zorder=1)
    ax.add_patch(Rectangle((x_lo, -0.2), x_hi - x_lo, 0.2, facecolor="none", edgecolor="black", hatch="/", lw=0, zorder=1))
    ax.axhline(RAIL, color="black", lw=3, zorder=1)


def draw_wall(ax, wall):
    """The wall constrains the pole tip p + l sin(theta): it stands on the floor up to the height of the hanging mass,
    below the rail, so the cart passes over it."""
    ax.add_patch(Rectangle((wall, 0), 0.15, WALL_TOP, facecolor="none", edgecolor="black", hatch="///", lw=1.5, zorder=2))
    ax.text(wall + 0.22, 0.45, f"$p + l\\sin\\theta$\n$\\geq {wall:g}$", fontsize=SNAPSHOT_FONT["wall"], ha="left",
            va="center")


def figure_cartpole_snapshots(bid, interval, wall, label_wall, n_snapshots=40):
    bm = load_benchmark(bid)
    t_end = float(load_benchmark("CP_LQR_FIN_REA_CONVERGE").time_horizon[1])
    t, X, tip = cartpole_trajectory(bm, t_end)
    l = bm.raw["system"]["parameters"]["l"]
    lo, hi = interval
    times = np.linspace(lo, hi, n_snapshots)
    idx = [int(np.argmin(np.abs(t - tau))) for tau in times]
    x_lo = min(X[idx, 0].min() - 0.65, -0.65)
    reach = max(X[idx, 0].max() + 0.45, tip[idx].max() + 0.3)  # the right end of the motion (carts are 0.8 wide)
    broken = wall - reach > 1.2  # a far wall: break the p axis between the motion and the wall
    x_hi = reach if broken else max(reach, wall + 1.3)  # room for the wall label right of the wall
    w_lo, w_hi = wall - 0.3, wall + 1.45
    m, k = SNAPSHOT_MARGINS, SNAPSHOT_SCALE
    widths = [k * (x_hi - x_lo)] + ([k * (w_hi - w_lo)] if broken else [])  # the panels, in inches
    height = k * (YLIM[1] - YLIM[0])
    span = sum(widths) + m["gap"] * (len(widths) - 1)
    fig = plt.figure(figsize=(m["left"] + span + m["right"], m["bottom"] + height + m["top"]))
    W, H = fig.get_size_inches()
    ax = fig.add_axes([m["left"] / W, m["bottom"] / H, widths[0] / W, height / H])
    if broken:  # two panels at the same scale, the gap between them left out (marked by the break symbols)
        ax_w = fig.add_axes([(m["left"] + widths[0] + m["gap"]) / W, m["bottom"] / H, widths[1] / W, height / H],
                            sharey=ax)
        draw_scene(ax_w, w_lo, w_hi)
        draw_wall(ax_w, wall)
        ax_w.set_xlim(w_lo, w_hi)
        ax_w.set_aspect("equal")
        ax_w.spines["left"].set_visible(False)
        ax_w.tick_params(left=False, labelsize=SNAPSHOT_FONT["tick"])
        ax_w.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.spines["right"].set_visible(False)
        for a, xs in ((ax, (1, 1)), (ax_w, (0, 0))):  # the break symbols on the top and bottom frame lines
            for y in (0, 1):
                a.plot([xs[0] - 0.02, xs[1] + 0.02], [y - 0.02, y + 0.02], transform=a.transAxes, color="black",
                       lw=1.2, clip_on=False)
    else:
        draw_wall(ax, wall)
    draw_scene(ax, x_lo, x_hi)
    for j, i in enumerate(idx):
        alpha = 1.0 if j == 0 else 0.12 + 0.6 * j / (len(idx) - 1) if label_wall == "end" else 0.9 * (1 - j / len(idx)) + 0.08
        first = j == 0
        tip_xy = draw_cartpole(ax, X[i, 0], X[i, 2], l, alpha, "royalblue" if first else "white",
                               "royalblue" if first else "royalblue", "black" if first else "gray", lw=2.2 if first else 0.8,
                               zorder=6 if first else 3)
        if first:  # the time label below the hanging mass, or left of it when the masses move on to the right
            label = f"$t={lo:g}$" if float(lo).is_integer() else f"$t={lo:.3f}$"
            if label_wall == "start":
                ax.text(tip_xy[0] - 0.12, tip_xy[1], label, fontsize=SNAPSHOT_FONT["time"], ha="right", va="center")
            else:
                ax.text(tip_xy[0], tip_xy[1] - 0.13, label, fontsize=SNAPSHOT_FONT["time"], ha="center", va="top")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.tick_params(labelsize=SNAPSHOT_FONT["tick"])
    ax.xaxis.set_major_locator(MultipleLocator(1.0))  # few tick labels: they are large for the narrow panels
    ax.set_xlabel("p", fontsize=SNAPSHOT_FONT["axis"])  # centred under all the panels, at the same depth in both
    ax.xaxis.set_label_coords(span / 2 / widths[0], -LABEL_DROP / height)
    data = {"benchmark": bid, "interval": list(interval), "wall": wall, "snapshot_times": times.round(4).tolist(),
            "x0": bm.initial_set.bounds[:, 0].tolist(), "max_pole_position_in_interval": float(tip[idx].max()),
            "broken_axis": bool(broken), "size_inches": [float(W), float(H)]}
    return fig, data


def figure_cartpole_reach(bid):
    _, reach = cartpole_bounds()
    collision, _ = cartpole_bounds()
    return figure_cartpole_snapshots(bid, (collision[1], reach[1]), cartpole_walls()["X_U^2"], "end")


def figure_cartpole_collision(bid):
    collision, _ = cartpole_bounds()
    return figure_cartpole_snapshots(bid, collision, cartpole_walls()["X_U^1"], "start")


DRAW = {"duffing": None, "cartpole_time": figure_cartpole_time, "cartpole_reach": figure_cartpole_reach,
        "cartpole_collision": figure_cartpole_collision, "mas_graph": figure_mas_graph}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--samples", type=int, default=3000, help="initial states simulated for the reachable sets")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="+", help="file names to draw (default: all)")
    args = parser.parse_args(argv)
    out = paths.REPO_ROOT / args.out if not str(args.out).startswith("/") else type(OUT_DIR)(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = FONT
    for name, (bid, kind) in FIGURES.items():
        if args.only and name not in args.only:
            continue
        if kind == "duffing":
            fig, data = figure_duffing(bid, args.samples, np.random.default_rng(args.seed), density=PAPER_DENSITY,
                                       **PHASE_OPTIONS.get(name, {}))
        elif kind == "multiagent":
            fig, data = figure_multiagent(bid, args.samples, np.random.default_rng(args.seed))
        else:
            fig, data = DRAW[kind](bid)
        fig.savefig(out / name, dpi=150)
        plt.close(fig)
        jsonio.write_json(out / (name.rsplit(".", 1)[0] + ".json"), {"figure": name, **data})
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
