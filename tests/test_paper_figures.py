"""The figures of the paper's examples (scripts.paper_figures) are drawn from the stored results."""

import numpy as np
import pytest

from scripts import paper_figures as pf


def test_interval_formatting():
    assert pf.fmt((5.048, 5.8307)) == "[5.05, 5.83]"
    assert pf.fmt((8.5504, 12.0), 3) == "[8.550, 12]"  # the horizon end without decimals
    assert pf.ceil2(5.9626) == 5.97 and pf.ceil2(5.84) == 5.84


def test_duffing_figure_uses_the_stored_bounds():
    fig, data = pf.figure_duffing("DUFF_FIN_REA_DISJOINT_BOX", 30, np.random.default_rng(0))
    assert len(fig.axes) == 1 and len(data["reach_time_bounds"]) == 2
    assert data["horizon"][1] == pf.ceil2(data["reach_time_bounds"][1][1])
    assert len(data["trajectory"]["t"]) == len(data["trajectory"]["x"])
    pf.plt.close(fig)


def test_cartpole_figures():
    fig, data = pf.figure_cartpole_time("CP_LQR_FIN_REA_UNSAFE")
    assert data["collision_time_bounds"][0] == 0.0 and data["reach_time_bounds"][1] == 12.0
    walls = pf.cartpole_walls()
    assert walls == {"X_U^1": 1.3, "X_U^2": 3.7}  # read from the targets of the configs
    assert max(data["trajectory"]["pole_position"]) > walls["X_U^1"]  # the pole reaches the first wall ...
    pf.plt.close(fig)
    fig, data = pf.figure_cartpole_reach("CP_LQR_FIN_REA_UNSAFE")
    assert data["wall"] == 3.7 and data["max_pole_position_in_interval"] < 3.7  # ... but never the second
    assert data["broken_axis"]  # the far wall is drawn behind a break of the p axis
    pf.plt.close(fig)
    fig, data = pf.figure_cartpole_collision("CP_LQR_FIN_REA_UNSAFE")
    assert data["wall"] == 1.3 and not data["broken_axis"]
    np.testing.assert_allclose([data["snapshot_times"][0], data["snapshot_times"][-1]], data["interval"], atol=1e-4)
    pf.plt.close(fig)


def texts_of(fig):
    return {t.get_text(): np.array(t.get_position()) for t in fig.axes[0].texts}


def test_periodic_figure_draws_the_unreached_target_and_one_annotation():
    fig, data = pf.figure_duffing("NL_SLC_FIN_REA_BOX", 30, np.random.default_rng(0), **pf.PHASE_OPTIONS["ex4_rev.png"])
    texts = texts_of(fig)
    assert {"$X_0$", "$X_F^1$", "$X_F^2$"} <= set(texts)  # the target of NL-SLC_UNR_BOX is drawn and named too
    notes = [t for t in texts if t.startswith("Reachable set in")]
    assert len(notes) == 1 and notes[0].count("[") == 2  # both passes lie at the same place: one annotation
    assert len(data["reach_time_bounds"]) == 2 and data["other_benchmark"] == "NL_SLC_FIN_UNR_BOX"
    assert data["horizon"][1] == pf.ceil2(data["reach_time_bounds"][1][1])
    pf.plt.close(fig)


def label_boxes(fig, names):
    """The boxes [[x_lo, x_hi], [y_lo, y_hi]] of the texts `names` in data units."""
    ax = fig.axes[0]
    renderer, inv = fig.canvas.get_renderer(), ax.transData.inverted()
    out = {}
    for t in ax.texts:
        if t.get_text() in names:
            bb = t.get_window_extent(renderer=renderer)
            (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            out[t.get_text()] = [[x0, x1], [y0, y1]]
    return out


def test_set_names_stand_next_to_their_own_sets():
    # Fig. 6: the names of the initial set and of the reached target stood far from their sets and close to each
    # other; each name now stands next to its set and clearly nearer to it than to any other set
    fig, _ = pf.figure_duffing("NL_SLC_FIN_REA_BOX", 30, np.random.default_rng(0), **pf.PHASE_OPTIONS["ex4_rev.png"])
    bm, ob = pf.load_benchmark("NL_SLC_FIN_REA_BOX"), pf.load_benchmark("NL_SLC_FIN_UNR_BOX")
    sets = {"$X_0$": bm.initial_set, "$X_F^1$": bm.target_set, "$X_F^2$": ob.target_set}
    boxes = label_boxes(fig, sets)
    assert set(boxes) == set(sets)
    for name, box in boxes.items():
        d = {other: pf.box_distance(box, pf.extent(s)) for other, s in sets.items()}
        assert d[name] < 0.1
        assert all(d[name] + pf.AMBIGUITY_MARGIN <= d[o] for o in d if o != name)
        assert all(pf.box_distance(box, b) >= pf.NAME_SPACING for o, b in boxes.items() if o != name)
    # X_0 beside its set, not diagonally off a corner (0.071 before, 0.113 between the names of X_0 and X_F^1)
    assert pf.box_distance(boxes["$X_0$"], pf.extent(sets["$X_0$"])) == pytest.approx(pf.SET_LABEL_GAP, abs=1e-3)
    pf.plt.close(fig)


def test_backward_figure_names_the_sets_as_in_the_paper():
    bm = pf.load_benchmark("NL_EIG_FIN_BACKWARD_REA_BOX")
    fig, data = pf.figure_duffing(bm.id, 30, np.random.default_rng(0), **pf.PHASE_OPTIONS["ex5_rev.png"])
    texts = texts_of(fig)
    assert any(t.startswith("Backward reachable") for t in texts)
    # the config states the time-reversed problem: its target set is the paper's X_0, its initial set the paper's X_F
    x0, xf = bm.target_set.bounds.mean(axis=1), bm.initial_set.bounds.mean(axis=1)
    assert np.linalg.norm(texts["$X_0$"] - x0) < np.linalg.norm(texts["$X_0$"] - xf)
    assert np.linalg.norm(texts["$X_F$"] - xf) < np.linalg.norm(texts["$X_F$"] - x0)
    assert data["horizon"] == [0.0, float(bm.time_horizon[1])]
    pf.plt.close(fig)


@pytest.mark.parametrize("name", ["ex30_rev.png", "ex31_rev.png", "ex4_rev.png", "ex5_rev.png"])
def test_phase_plane_view_is_centred_on_what_is_drawn(name):
    fig, data = pf.figure_duffing(pf.FIGURES[name][0], 30, np.random.default_rng(0), **pf.PHASE_OPTIONS.get(name, {}))
    view, box = np.array(data["view"]), np.array(data["content_box"])
    lower, upper = box[:, 0] - view[:, 0], view[:, 1] - box[:, 1]  # the margins left and below, right and above
    assert min(lower.min(), upper.min()) > 0.1  # nothing drawn touches the frame
    assert np.all(np.abs(lower - upper) < 0.12)  # not centred on the origin: equal margins on opposite sides
    pf.plt.close(fig)


def test_other_benchmark_must_have_empty_bounds():
    with pytest.raises(ValueError, match="empty reach-time bounds"):
        pf.figure_duffing("NL_SLC_FIN_REA_BOX", 5, np.random.default_rng(0), other="DUFF_FIN_REA_BOX")


def test_multiagent_figure_draws_every_agent_and_the_unsafe_sets():
    fig, data = pf.figure_multiagent("MAS_CON_FIN_REA_BOX", 10, np.random.default_rng(0))
    texts = set(texts_of(fig))
    assert {f"$X_0^{{{k}}}$" for k in range(1, 9)} | {"$X_U^1$", "$X_U^2$"} <= texts  # one name per agent and set
    assert any(a.get_text() == "$X_F$" for a in fig.axes[0].texts)
    view, box = np.array(data["view"]), np.array(data["content_box"])
    assert np.allclose(view[:, 1] - view[:, 0], view[0, 1] - view[0, 0])  # the same span on both axes
    assert np.all(box[:, 0] > view[:, 0]) and np.all(box[:, 1] < view[:, 1])  # nothing drawn touches the frame
    assert len(data["planes"]) == 8 and data["horizon"] == [0.0, 7.0]
    assert len(fig.axes[0].images) == 1  # the map behind
    pf.plt.close(fig)


def test_communication_graph_is_read_from_the_benchmark():
    fig, data = pf.figure_mas_graph("MAS_CON_FIN_REA_BOX")
    assert sorted(t.get_text() for t in fig.axes[0].texts) == [str(k) for k in range(1, 9)]  # agents 1..8
    edges = {tuple(e) for e in data["edges"]}
    assert len(edges) == 16 and {(1, 2), (1, 3), (1, 4), (1, 6), (7, 8)} <= edges
    assert all(a < b for a, b in edges)
    # the principal eigenvalues listed next to the graph: 16 for the 16-dimensional system, numbered by k
    eig = data["principal_eigenvalues"]
    assert list(eig) == [str(k) for k in range(1, 17)] and all(re < 0 for re, _ in eig.values())
    assert eig["15"][1] == -eig["16"][1] > 0  # the complex pair, numbered 15 and 16
    pf.plt.close(fig)


def test_communication_graph_rejects_coupled_coordinates():
    class Bm:  # agent 1 at (x1, x2), agent 2 at (x3, x4); the first coordinate of 1 coupled with the second of 2
        class system:
            equations = ["sin(x1 - x4)", "sin(x2 - x4)", "sin(x3 - x1)", "sin(x4 - x2)"]
    with pytest.raises(ValueError, match="couples"):
        pf.communication_graph(Bm, [(0, 1), (2, 3)])
