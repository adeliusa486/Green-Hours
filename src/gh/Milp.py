"""Mixed-integer linear programs, solved by a current version of HiGHS.

SciPy 1.11 contains an old version.  On some programs of gh.Response it reports an
optimum and a proven bound that feasible plans undercut by up to 0.3%.  One of them is
kept in tests/PlannerRegression.npz.
"""
import time
from types import SimpleNamespace

import highspy
import numpy as np
from scipy.sparse import csc_matrix

INF = highspy.kHighsInf


def solve(c, A, row_lo, row_hi, lo, hi, integrality, gap=1e-4, limit=60.0):
    """min c.x subject to row_lo <= A x <= row_hi and lo <= x <= hi, with x_j integer
    where integrality[j] is not zero.  The search ends when the relative gap is reached or
    after `limit` seconds of processor time.  Time on the clock would cut it short whenever
    the computer is busy with something else.

    Returns x (None without a solution), fun, bound (proven lower bound), gap (relative)
    and message."""
    A = csc_matrix(A)
    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = A.shape
    lp.col_cost_ = np.asarray(c, float)
    lp.col_lower_ = np.clip(np.asarray(lo, float), -INF, INF)
    lp.col_upper_ = np.clip(np.asarray(hi, float), -INF, INF)
    lp.row_lower_ = np.clip(np.asarray(row_lo, float), -INF, INF)
    lp.row_upper_ = np.clip(np.asarray(row_hi, float), -INF, INF)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_ = A.indptr, A.indices
    lp.a_matrix_.value_ = A.data
    whole = np.asarray(integrality) != 0
    if whole.any():
        kinds = highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger
        lp.integrality_ = [kinds[int(w)] for w in whole]
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, mip_rel_gap=float(gap)).items():
        h.setOptionValue(k, v)
    end = time.process_time() + limit

    def stop(event):
        if time.process_time() > end:
            event.interrupt()

    for event in (h.cbMipInterrupt, h.cbSimplexInterrupt):
        event.subscribe(stop)
    h.passModel(lp)
    h.run()
    info, status = h.getInfo(), h.getModelStatus()
    message = h.modelStatusToString(status)
    if info.primal_solution_status != 2:                        # no feasible point
        return SimpleNamespace(x=None, fun=np.inf, bound=-np.inf, gap=np.inf,
                               message=message)
    fun = info.objective_function_value
    if whole.any():
        bound = info.mip_dual_bound
    else:
        bound = fun if status == highspy.HighsModelStatus.kOptimal else -np.inf
    return SimpleNamespace(x=np.array(h.getSolution().col_value), fun=fun, bound=bound,
                           gap=(fun - bound) / max(abs(fun), 1e-300), message=message)
