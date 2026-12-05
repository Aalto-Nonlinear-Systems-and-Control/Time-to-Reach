import re

from scripts.paper_table import (SYSTEMS, build_rows, eigenvalue_rows, krtb_cells, main, numbered_eigenvalues,
                                 tool_cell)
from tools.common import list_benchmarks, load_benchmark
from tools.common.support import box_to_box_reason

TRUTH_REACHABLE = {"verdict": "reachable_witness", "extra": {"in_target_times": [[1.0, 2.0]]}}


def record(verdict, detail="", **runtime):
    return {"benchmark": "X", "expected_result": "reachable", "verdict": verdict, "detail": detail,
            "runtime_s": {"total": 9.0, **runtime}, "reach_time_bounds": None, "horizon_covered": True}


def test_every_benchmark_appears_once():
    ids = [bid for _, _, benchmarks in SYSTEMS for bid, _ in benchmarks]
    assert sorted(ids) == sorted(list_benchmarks())


def test_cell_labels():
    assert tool_cell("cora", record("reachable_possible", reach=1.0, check=0.5), TRUTH_REACHABLE) == \
        {"label": "Ukn", "time": 1.5, "reason": None}
    assert tool_cell("dreach", record("reachable_possible", dreach=2.0), TRUTH_REACHABLE)["label"] == \
        "$\\delta$-Rea"
    # unreachable claimed where simulation reaches the target
    assert tool_cell("cora", record("unreachable_proven", reach=1.0, check=0.5), TRUTH_REACHABLE)["label"] == \
        "$\\times$"
    cell = tool_cell("sosbc", record("unsupported", "non-polynomial dynamics (sin)"), TRUTH_REACHABLE)
    assert cell["label"] == "N/A" and "trigonometric" in cell["reason"]
    # as in the arXiv table: N/A without a note for the set-propagation tools
    cell = tool_cell("cora", record("unsupported", box_to_box_reason(load_benchmark("DUFF_FIN_REA_BALL"))),
                     TRUTH_REACHABLE)
    assert cell["label"] == "N/A" and cell["reason"] is None
    assert tool_cell("hj", record("out_of_memory", "grid of 100^4 nodes"), TRUTH_REACHABLE) == \
        {"label": "OOM", "time": 9.0, "reason": None}
    assert tool_cell("dreach", None, TRUTH_REACHABLE)["label"] == "--"


def test_krtb_columns_time_the_eigenpairs_and_the_bounds():
    r = record("reachable_witness", eigenpairs=4.0, bounds=0.02, krtb=4.02, witness_search=5.0)
    r.update(reach_time_bounds=[[1.0, 2.0]], extra={"eigenfunctions": {"method": "path_integral"}})
    eig, cell = krtb_cells(r, TRUTH_REACHABLE, 1)
    assert eig["time"] == 4.0 and cell == {"label": "Rea", "time": 0.02, "reason": None}  # witness not included


def test_krtb_labels_from_results():
    rows = {bid: cells for _, _, benchmarks in build_rows([("krtb", "setting_0")]) for bid, _, cells in benchmarks}
    assert rows["NL_SLC_FIN_REA_BOX"][0]["label"] == "Analytical"
    assert rows["NL_SLC_FIN_REA_BOX"][1]["label"] == "PRea"  # two windows, one target
    assert rows["DUFF_FIN_REA_DISJOINT_BOX"][1]["label"] == "Rea"  # two windows, two targets
    assert rows["DUFF_FIN_UNR_BOX"][1]["label"] == "Inc"


def test_writes_the_tables(tmp_path):
    assert main(["--out-dir", str(tmp_path)]) == 0
    tex = (tmp_path / "paper_table.tex").read_text()
    assert "\\label{tab:benchmark}" in tex and tex.count("DUFF\\_") == 6
    assert "\\label{tab: multi-agent initial sets}" in (tmp_path / "paper_table_mas.tex").read_text()
    assert {p.name for p in tmp_path.iterdir()} == {"paper_table.tex", "paper_table_mas.tex", "paper_table_tcst.tex",
                                                    "paper_table_mas_tcst.tex", "paper_mas_eigenvalues_tcst.tex"}


def test_tcst_layout(tmp_path):
    main(["--out-dir", str(tmp_path)])
    tex = (tmp_path / "paper_table_tcst.tex").read_text()
    assert "|" not in re.search(r"\\begin\{tabular\}\{(.*)\}\n", tex)[1]  # no vertical rules
    assert tex.index("\\caption") < tex.index("\\begin{threeparttable}")  # IEEEtran: the caption above the table
    assert tex.count("\\multicolumn{8}{l}{\\textit{") == len(SYSTEMS)  # a row above each group
    assert tex.count("\\hspace{1em}") == sum(len(b) for _, _, b in SYSTEMS)
    assert "\\scriptsize" not in tex and "adjustbox" not in tex
    # the limits come from the settings of the tools; the link is a \url, not a footnote mark
    assert "Out of memory (8 GB)" in tex and "Time out (1800 s)" in tex and "\\url{" in tex
    assert "Not run" not in tex and "Unsound" not in tex  # only the labels that occur are explained
    mas = (tmp_path / "paper_table_mas_tcst.tex").read_text()
    assert mas.count("\\rowcolor") == 4 and mas.count("\\\\\n") == 2 + 8 and "igenvalue" not in mas
    eig = [line for line in (tmp_path / "paper_mas_eigenvalues_tcst.tex").read_text().splitlines()
           if line.strip().startswith("$") and "lambda" not in line]
    assert eig[0].strip().startswith("$1, 2$") and eig[-1].strip().startswith("$15, 16$ & $-0.627 \\pm")
    assert len(eig) == 8  # 16 eigenvalues of the 16-dimensional system, two to a row


def test_eigenvalue_rows_count_a_complex_pair_twice():
    lams = [(-1.0, 0.0), (-2.0, 0.0), (-4.0, 0.0), (-3.0, 1.0), (-5.0, 0.0)]
    rows = eigenvalue_rows(lams)
    assert rows == [([1, 2], ["-1.000", "-2.000"]), ([3, 4, 5], ["-4.000", "-3.000 \\pm 1.000j"]), ([6], ["-5.000"])]
    assert numbered_eigenvalues(lams) == [(1, -1.0, 0.0), (2, -2.0, 0.0), (3, -4.0, 0.0), (4, -3.0, 1.0),
                                          (5, -3.0, -1.0), (6, -5.0, 0.0)]
