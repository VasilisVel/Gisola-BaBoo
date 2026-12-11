#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#    Copyright (C) 2026 Velentzas Vasilis
#    Method and original MATLAB code: Jiří Zahradník (2026), Charles University, Prague
#    Python port: Velentzas Vasilis

#    This file is part of Gisola-BaBoo, which is based on Gisola.
#    It is free software: you can redistribute it and/or modify it under the terms
#    of the GNU General Public License as published by the Free Software Foundation,
#    either version 3 of the License, or any later version. It is distributed
#    WITHOUT ANY WARRANTY. See <https://www.gnu.org/licenses/>.

"""
mouse_sm.py -- Mouse I detection on accelerograms (strong-motion records).

Port of MATLAB my_realmouseSM.m (Jiri Zahradnik, summer 2026).
It is the accelerometer counterpart of mouse.py (broadband seismometers) and is
called by the pipeline together with it when Stream.MouseAlgorithm is 2.

An accelerometer has a flat response down to 0 Hz, so a "mouse" is simply a step
in the recorded acceleration. After one integration the record becomes a velocity
and the step becomes a change of slope. The method:

  1. remove the mean of the pre-event noise, normalise by the peak;
  2. integrate once (cumulative sum);
  3. fit two straight lines that are continuous at a breakpoint
     (grid search of the breakpoint, 50 positions);
  4. the misfit is |fit - record| / |record|; the acceleration step is the
     change of slope times the peak (converted to m/s^2).

The fit of every breakpoint is a closed form from cumulative sums, so one trace
takes about a millisecond.

A trace is flagged when misfit < 0.5, the slope after the breakpoint is more
than 5 times the slope before it, and the step is at least DEFAULT_MIN_SIZE m/s^2.
"""

import numpy as np

try:
    from modules import config
    _HAS_CONFIG = True
except Exception:
    _HAS_CONFIG = False

DEFAULT_MIN_SIZE = 5.0e-4        # m/s^2, smallest step that counts as a mouse
SLOPE_RATIO = 5.0                # |slope2| / |slope1| must exceed this (as in the MATLAB code)


def fit_two_lines(y, dt, nsteps=50):
    """
    Best continuous two-line fit of the integrated record y.

    Returns dict: k (index of the breakpoint), t_break, s1, s2 (slopes, units of y per s),
    misfit (= |fit - y| / |y|).
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    t = np.arange(n) * dt
    ks = np.arange(2, n - 3, max(n // nsteps, 1))      # MATLAB k = 3:loopstep:N-3 (1-based)
    if ks.size == 0:
        raise ValueError('record too short')

    # cumulative sums for the left least-squares line on points 0..k
    c1 = np.cumsum(t)
    c2 = np.cumsum(t * t)
    cy = np.cumsum(y)
    cty = np.cumsum(t * y)
    cyy = np.cumsum(y * y)
    # the same sums for the total, for the right part (k..end) = total - left + point k
    n_l = (ks + 1).astype(np.float64)
    st, stt, sy, sty, syy = c1[ks], c2[ks], cy[ks], cty[ks], cyy[ks]
    den = n_l * stt - st * st
    s1 = (n_l * sty - st * sy) / den
    b1 = (sy - s1 * st) / n_l
    # residual of the left part
    res_l = syy - 2 * s1 * sty - 2 * b1 * sy + s1 * s1 * stt + 2 * s1 * b1 * st + n_l * b1 * b1

    tb = t[ks]
    yb = s1 * tb + b1                                  # value of the left line at the breakpoint
    # right part: points k..end, model yb + s2*(t - tb), s2 by least squares through (tb, yb)
    # sums over k..end
    R1 = c1[-1] - c1[ks] + tb
    R2 = c2[-1] - c2[ks] + tb * tb
    Ry = cy[-1] - cy[ks] + y[ks]
    Rty = cty[-1] - cty[ks] + tb * y[ks]
    Ryy = cyy[-1] - cyy[ks] + y[ks] * y[ks]
    m = (n - ks).astype(np.float64)                    # number of points k..end
    # u = t - tb, v = y - yb
    Su2 = R2 - 2 * tb * R1 + m * tb * tb
    Suv = Rty - tb * Ry - yb * R1 + m * tb * yb
    Sv2 = Ryy - 2 * yb * Ry + m * yb * yb
    s2 = Suv / Su2
    # the breakpoint sample belongs to both sums but is counted once (as gR(2:end) in MATLAB)
    res_r = Sv2 - 2 * s2 * Suv + s2 * s2 * Su2 - (y[ks] - yb) ** 2
    err = np.sqrt(np.maximum(res_l + res_r, 0.0)) / np.sqrt(cyy[-1])
    j = int(np.argmin(err))
    return {'k': int(ks[j]), 't_break': float(tb[j]), 's1': float(s1[j]), 's2': float(s2[j]),
            'misfit': float(err[j])}


def characterize(data, dt, pwavetime, count2ground):
    """
    One component. data in counts. Returns dict with t_break, step (m/s^2), misfit, s1, s2.
    """
    y = np.asarray(data, dtype=np.float64)
    n_noise = max(int(round((pwavetime - 0.1 * pwavetime) / dt)), 1)
    y = y - y[:n_noise].mean()
    peak = np.max(np.abs(y))
    if peak == 0:
        raise ValueError('dead channel')
    y_int = np.cumsum(y / peak) * dt
    r = fit_two_lines(y_int, dt)
    r['step'] = (r['s2'] - r['s1']) * peak * count2ground
    r['peak'] = peak
    return r


def _limits(min_size):
    if min_size is None:
        min_size = DEFAULT_MIN_SIZE
    return float(min_size) if min_size else None


def check(stream, t_start_origin=10, t_min=0, t_max=120, inventory=None,
          misfit_threshold=0.50, min_size=None):
    """
    Pipeline entry point (same call as mouse.check()). Returns the IDs of the traces
    that have a mouse I: misfit < misfit_threshold, |slope2| > 5 |slope1| and
    |step| >= min_size (m/s^2).
    """
    min_size = _limits(min_size)
    st = stream.copy()
    if inventory:
        st.attach_response(inventory)
    flagged = []
    for tr in st:
        try:
            dt = tr.stats.delta
            endtime = min(t_start_origin + t_max, (tr.stats.npts - 1) * dt)
            n_use = int(round(endtime / dt)) + 1
            count2ground = 1.0 / tr.stats.response.instrument_sensitivity.value
            r = characterize(tr.data[:n_use], dt, t_start_origin, count2ground)
            ratio_ok = abs(r['s2']) > SLOPE_RATIO * abs(r['s1'])
            detected = (r['misfit'] < misfit_threshold and ratio_ok and
                        (min_size is None or abs(r['step']) >= min_size))
            if _HAS_CONFIG:
                config.logger.info(
                    'Mouse (accelerometer) check %s for %s: misfit=%.3f step=%.1e m/s2 at %.0f s',
                    'DETECTED' if detected else 'OK', tr.get_id(), r['misfit'], r['step'], r['t_break'])
            if detected:
                flagged.append(tr.get_id())
        except Exception as exc:
            if _HAS_CONFIG:
                config.logger.warning('Mouse (accelerometer) check failed for %s: %s -- treating as contaminated',
                                      tr.get_id(), exc)
            flagged.append(tr.get_id())
    return flagged


def _self_test(datadir):
    """python mouse_sm.py <folder with FSKSMunc.dat, Invert.dat ...>: the example of the MATLAB code."""
    import os
    A = np.loadtxt(os.path.join(datadir, 'FSKSMunc.dat'))
    dt = A[1, 0] - A[0, 0]
    c2g = 314e-8
    endtime, pwave = 500.0, 120.0
    n_use = int(round(endtime / dt)) + 1
    expected = {'N': (180.02, -5.836534e-05, 0.489908), 'E': (140.02, -1.605169e-03, 0.046652),
                'Z': (270.02, 2.188918e-05, 0.910792)}
    for col, name in zip((1, 2, 3), 'NEZ'):
        r = characterize(A[:n_use, col], dt, pwave, c2g)
        e = expected[name]
        print('%s: t=%.2f step=%.6e misfit=%.6f   expected t=%.2f step=%.6e misfit=%.6f'
              % (name, r['t_break'], r['step'], r['misfit'], e[0], e[1], e[2]))


if __name__ == '__main__':
    import sys
    _self_test(sys.argv[1] if len(sys.argv) > 1 else '.')
