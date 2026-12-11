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
mouse.py — Real-record fling-step (mouse) characterisation and detection.

Port of MATLAB my_realmouse_v02.m (Jiří Zahradník, summer 2026).
The previous single-type algorithm (Jiří Vackář, 2015) is preserved in mouse2.py.

──────────────────────────────────────────────────────────────────────────────
ALGORITHM OVERVIEW
──────────────────────────────────────────────────────────────────────────────

A seismic "mouse" (also called fling step) is a long-period artefact in a
broadband seismometer record caused by a permanent ground displacement or
velocity offset at the sensor.  Two physical origins produce two waveform
shapes:

  Mouse I  — acceleration step (e.g. a sudden velocity ramp):
             the instrument sees a linear velocity ramp which integrates to
             a quadratic displacement trend.  After double-integrating the
             instrument's count record, Mouse I appears as the double-integral
             of the seismometer's unit-step response.

  Mouse II — velocity step (e.g. a sudden displacement offset):
             single-integral of the seismometer's unit-step response.

Both types are built analytically from the sensor's pole–zero description
(no scipy needed — the step response is computed via partial-fraction
decomposition of H(s)/s).  The two templates are then fitted jointly to
the integrated displacement record using ordinary least squares, with an
independent time shift for each type.  A 2-D grid search over (shift₁, shift₂)
is fully vectorised with pre-computed dot-product matrices.

──────────────────────────────────────────────────────────────────────────────
PUBLIC API
──────────────────────────────────────────────────────────────────────────────

    check(stream, t_start_origin, t_min, t_max, inventory=None,
          amplitude_threshold=0.20)
        Pipeline entry point — same signature as mouse2.check().
        Returns a list of trace IDs that are flagged as mouse-contaminated.

    characterize(y, zeros, poles, gain, count2ground, instTcorner,
                 dt, endtime, pwavetime, swavetime, timlim=20.0)
        Low-level single-array characterisation; returns a structured dict.

──────────────────────────────────────────────────────────────────────────────
REFERENCES
──────────────────────────────────────────────────────────────────────────────
Zahradník, J. (2026). my_realmouse_v02.m — script for real-record mouse
    identification. Unpublished MATLAB code, Charles University Prague.
Vackář, J. (2015). MouseTrap v0.2.1.
    http://geo.mff.cuni.cz/~vackar/mouse/
"""

import os
import sys
import numpy as np

# sys.path is already set by the caller in the Gisola pipeline.
# We only need config for logging inside the pipeline check() entry point.
try:
    import config
    _HAS_CONFIG = True
except ImportError:
    _HAS_CONFIG = False

# threadpoolctl is used to run the 2-D search with one BLAS thread (see check())
try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:
    _threadpool_limits = None

# scipy is preferred for the step response (identical to MATLAB's step()).
# If it is not installed the module falls back to the built-in pure-NumPy
# partial-fraction implementation which gives the same numerical result for
# systems with simple (non-repeated) poles.
try:
    from scipy.signal import ZerosPolesGain as _ZPK
    from scipy.signal import step as _scipy_step
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

# band-pass filters of lf_hf (see _lf_hf); without scipy lf_hf is None and the extra rule is not used
try:
    from scipy.signal import butter as _butter, sosfiltfilt as _sosfiltfilt
except ImportError:
    _butter = _sosfiltfilt = None


# ══════════════════════════════════════════════════════════════════════════════
# STEP-RESPONSE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def _step_response_scipy(zeros, poles, gain, t):
    """scipy path — wraps scipy.signal.step for a ZPK continuous-time system."""
    system = _ZPK(zeros, poles, gain)
    _, y = _scipy_step(system, T=np.asarray(t, dtype=float))
    return y


def _step_response_pfrac(zeros, poles, gain, t):
    """
    Pure-NumPy analytical step response via partial-fraction decomposition.

    For H(s) = gain·∏(s−zᵢ)/∏(s−pₖ) the step response y(t) is the inverse
    Laplace transform of H(s)/s:

        H(s)/s  = R₀/s  +  ∑ₖ Rₖ/(s−pₖ)

    where:
        R₀  = H(0)   (DC gain; 0 for the typical seismometer where H(0)=0)
        Rₖ  = [gain · ∏(pₖ−zᵢ) / pₖ] / ∏_{j≠k}(pₖ−pⱼ)

    Time-domain:
        y(t) = R₀ + ∑ₖ Rₖ · exp(pₖ · t)

    Valid for systems with simple (non-repeated) poles.  The Guralp 3T and
    most broadband seismometers have simple poles, so this is exact.
    """
    z = np.asarray(zeros, dtype=complex)
    p = np.asarray(poles, dtype=complex)
    t = np.asarray(t, dtype=float)
    n = len(p)

    # ── DC residue (pole at s = 0 only if H(0) ≠ 0) ─────────────────────────
    num0 = gain * (np.prod(-z) if len(z) else 1.0)
    den0 = np.prod(-p)
    R0 = (num0 / den0) if abs(num0) > 1e-40 else 0.0

    # ── Residues at each finite pole ─────────────────────────────────────────
    # Rₖ = [gain·∏(pₖ−zᵢ) / pₖ] / ∏_{j≠k}(pₖ−pⱼ)
    R = np.zeros(n, dtype=complex)
    for k in range(n):
        pk = p[k]
        if abs(pk) < 1e-30:
            # pole exactly at origin: residue from the s=0 term above
            continue
        num_k  = gain * np.prod(pk - z) / pk
        den_k  = np.prod([pk - p[j] for j in range(n) if j != k])
        R[k]   = num_k / den_k if abs(den_k) > 1e-60 else 0.0

    # ── Synthesise y(t) = R₀ + ∑ₖ Rₖ exp(pₖ t) ─────────────────────────────
    y = np.full(len(t), complex(R0), dtype=complex)
    for k in range(n):
        if abs(R[k]) > 0:
            y += R[k] * np.exp(p[k] * t)
    return np.real(y)


def _reference_gain(zeros, poles):
    """
    Gain that makes the response of the sensor equal to 1 at 1 Hz.

    The synthetic mice are normalised by their peak (_build_synthetic_mice), so the
    absolute gain of the sensor has no effect on them. With the real gain (e.g. 5e20 for
    an instrument with 11 poles and 6 zeros) the step response computed by scipy overflows
    and the synthetic mice become NaN, so no mouse can be found at that station. A gain
    that gives a response of order 1 avoids it. Falls back to 1.0 if it cannot be computed.
    """
    try:
        s = 2j * np.pi
        z = np.asarray(zeros, dtype=complex)
        p = np.asarray(poles, dtype=complex)
        log_h = np.sum(np.log(np.abs(s - z))) - np.sum(np.log(np.abs(s - p)))
        g = float(np.exp(-log_h))
        return g if np.isfinite(g) and g > 0 else 1.0
    except Exception:
        return 1.0


def _step_response(zeros, poles, gain, t):
    """
    Step response of the sensor (the *gain* argument is not used, see _reference_gain);
    scipy when available, and the exact partial-fraction formula if scipy fails or gives
    a result that is not finite.
    """
    g = _reference_gain(zeros, poles)
    y = None
    if _HAS_SCIPY:
        try:
            y = _step_response_scipy(zeros, poles, g, t)
        except Exception:
            y = None
    if y is None or not np.all(np.isfinite(y)):
        y = _step_response_pfrac(zeros, poles, g, t)
    return y


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC MICE CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def _build_synthetic_mice(zeros, poles, gain, dt, endtime, swavetime):
    """
    Construct normalised synthetic Mouse I and Mouse II templates.

    Both templates are zero before *swavetime* and contain the relevant
    integral of the seismometer's unit-step response from *swavetime* onward.

    Parameters
    ----------
    zeros, poles : array-like of complex
        Poles and zeros of the seismometer's velocity transfer function.
    gain : float
        A₀ normalisation constant (pole-zero gain).
    dt : float
        Sample interval in seconds.
    endtime : float
        Total record length in seconds (= signal duration).
    swavetime : float
        S-wave arrival time in seconds from trace start.  The synthetic step
        is placed at this time (zero before, step response after).

    Returns
    -------
    mouse1 : 1-D ndarray  Mouse I  (double-integrated step response), normalised.
    mouse2 : 1-D ndarray  Mouse II (single-integrated step response), normalised.
    Both have length  round(endtime/dt) + 1  (same as the signal array).
    """
    # ── Step response for the interval [swavetime, endtime] ──────────────────
    trgh   = round((endtime - swavetime) / dt) * dt   # length of step-response segment
    t_step = np.arange(0.0, trgh + dt, dt)            # time axis for step response
    y      = _step_response(zeros, poles, gain, t_step)

    # Normalise by the peak of the raw step response (MATLAB: y = y / max(y)).
    peak_y = y.max()
    if peak_y > 1e-30:
        y /= peak_y

    # ── Prepend zeros for [0, swavetime) ─────────────────────────────────────
    numzeros = round(swavetime / dt)
    n_total  = round(endtime   / dt) + 1      # total samples in the full record
    y_full   = np.concatenate([np.zeros(numzeros), y])[:n_total]

    # ── Mouse II: integrate once and normalise ────────────────────────────────
    # Mouse II represents a velocity step: single integral of the step response.
    mouse2 = np.cumsum(y_full) * dt
    peak2  = mouse2.max()
    if peak2 > 1e-30:
        mouse2 /= peak2

    # ── Mouse I: integrate again and normalise ────────────────────────────────
    # Mouse I represents an acceleration step (velocity ramp): double integral.
    mouse1 = np.cumsum(mouse2) * dt
    peak1  = mouse1.max()
    if peak1 > 1e-30:
        mouse1 /= peak1

    return mouse1, mouse2


# ══════════════════════════════════════════════════════════════════════════════
# VECTORISED 2-D GRID SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def _build_shift_matrix(template, loopvals, numpo, taperlen):
    """
    Build a matrix whose rows are time-shifted and taper-trimmed copies of
    *template*.

    Row k corresponds to the integer shift loopvals[k] (positive = shift right,
    i.e. the template arrives later).  The trim removes the first taperlen−1
    and last taperlen samples to match MATLAB's ``taperlen:numpo-taperlen``
    (1-based, inclusive).

    Parameters
    ----------
    template : 1-D array of length numpo
    loopvals : integer array of shift values
    numpo    : int  (= len(template) = len(signal))
    taperlen : int  (= round(0.05 * numpo))

    Returns
    -------
    out : ndarray, shape (len(loopvals), numpo − 2·taperlen + 1)
    """
    # MATLAB slice taperlen:numpo-taperlen (1-based inclusive)
    # → Python slice [taperlen-1 : numpo-taperlen] (0-based, exclusive end)
    trim_lo = taperlen - 1
    trim_hi = numpo - taperlen
    n_samp  = trim_hi - trim_lo                 # = numpo − 2·taperlen + 1

    out = np.zeros((len(loopvals), n_samp), dtype=np.float64)

    for k, s in enumerate(loopvals):
        # Position i in output receives template[i − s].
        # Valid when both i ∈ [0, numpo) and i−s ∈ [0, numpo).
        i_lo = max(0, s)
        i_hi = min(numpo - 1, numpo - 1 + s) + 1   # exclusive
        if i_lo < i_hi:
            tmp       = np.zeros(numpo, dtype=np.float64)
            tmp[i_lo:i_hi] = template[i_lo - s:i_hi - s]
            out[k]    = tmp[trim_lo:trim_hi]

    return out


def _vectorised_2d_search(D1, D2, d):
    """
    Analytically solve the 2-parameter LS system for every (shift₁, shift₂)
    pair without any Python-level loop.

    For pair (i, j):
        GG = [D1[i], D2[j]],  shape (m, 2)
        solve  GG · [c1, c2]ᵀ ≈ d   in the LS sense.

    The normal equations are:
        ⎡ A11[i]    A12[i,j] ⎤  ⎡c1⎤   ⎡b1[i]⎤
        ⎣ A12[i,j]  A22[j]   ⎦  ⎣c2⎦ = ⎣b2[j]⎦

    with:
        A11 = D1·D1ᵀ (row dot-products), shape (n1,)
        A22 = D2·D2ᵀ,                    shape (n2,)
        A12 = D1·D2ᵀ  (cross dot-product matrix), shape (n1, n2)  ← BLAS
        b1  = D1·d,                       shape (n1,)
        b2  = D2·d,                       shape (n2,)

    Cramer's rule gives c1, c2 analytically as (n1, n2) arrays.

    Misfit = ‖GG·cof − d‖ / ‖d‖ is computed from the same dot products,
    avoiding re-synthesis of the residual.

    Parameters
    ----------
    D1 : (n1, m) array — shifted Mouse I templates
    D2 : (n2, m) array — shifted Mouse II templates
    d  : (m,) array — trimmed signal (integrated displacement)

    Returns
    -------
    c1, c2, misfit : each (n1, n2) array
    """
    d_norm2 = float(d @ d)

    # Pre-compute all necessary dot products in one pass.
    A11 = (D1 * D1).sum(axis=1)   # (n1,)
    A22 = (D2 * D2).sum(axis=1)   # (n2,)
    A12 = D1 @ D2.T                # (n1, n2) — heavy but done once in BLAS
    b1  = D1 @ d                   # (n1,)
    b2  = D2 @ d                   # (n2,)

    # Determinant of the 2×2 normal-equation matrix.
    det  = A11[:, None] * A22[None, :] - A12 ** 2
    safe = np.where(np.abs(det) > 1e-30, det, 1e-30)   # avoid /0

    # Cramer's rule — all operations broadcast to (n1, n2).
    c1 = (A22[None, :] * b1[:, None] - A12 * b2[None, :]) / safe
    c2 = (A11[:, None] * b2[None, :] - A12 * b1[:, None]) / safe

    # Residual energy ‖d − c1·d1 − c2·d2‖²  via the quadratic form.
    # (Expanding the squared norm and substituting the dot products.)
    res2 = (d_norm2
            + c1 ** 2 * A11[:, None]
            + c2 ** 2 * A22[None, :]
            + 2.0 * c1 * c2 * A12
            - 2.0 * c1 * b1[:, None]
            - 2.0 * c2 * b2[None, :])

    misfit = np.sqrt(np.maximum(res2, 0.0) / max(d_norm2, 1e-30))
    return c1, c2, misfit

# ══════════════════════════════════════════════════════════════════════════════
# PER-COMPONENT INVERSION
# ══════════════════════════════════════════════════════════════════════════════

def _invert_component(comp_data, mouse1, mouse2, dt,
                       pwavetime, endtime, timlim, perctaper=0.05,
                       _grid_density=50, _dtype=np.float64, decimate=1, refine=False):
    """
    Fit Mouse I and Mouse II to a single integrated displacement component.

    Steps (mirrors MATLAB my_realmouse_v02.m exactly):
      1. Demean using the pre-P noise window  [0, 0.9*pwavetime).
      2. Integrate: counts -> raw displacement (cumulative sum x dt).
      3. Normalise to unit peak absolute value; save valmax scaling factor.
      4. Trim 5 % taper from each end of the normalised signal.
      5. Build shifted matrices for both mice (same trim).
      6. Vectorised 2-D LS search over all (shift1, shift2) combinations.
      7. Report best solution (minimum misfit).

    Parameters
    ----------
    _grid_density : int, default 50
        Shift grid is built with step = floor(isetlim / _grid_density), giving
        approximately 2*_grid_density+1 candidate shifts per axis.
        50 reproduces the MATLAB algorithm exactly (101 shifts, ~0.4 s spacing).
        25 halves the grid to 51 shifts, giving ~4× speedup with negligible
        loss of detection accuracy — used by the pipeline check().
    decimate : int, default 1
        The record is demeaned, integrated and normalised at its own sampling rate and then every
        decimate-th sample of the integrated record is kept (the integral is smooth, so nothing is
        aliased). mouse1 and mouse2 must have been built for the interval dt*decimate; the peak (and so the
        size) is that of the full-rate integrated record.
    refine : bool, default False
        After the coarse grid, search every sample around the best pair of shifts (+- one grid step):
        a finer onset (0.1 s at 10 Hz); the misfit can only decrease.
    _dtype : numpy dtype, default np.float64
        Floating-point type for shift matrices and the BLAS multiply.
        check() also uses np.float64: with np.float32 the cancellation in the
        determinant of the 2x2 normal equations gave NaN for a few percent of
        the traces (a NaN misfit means "no mouse"), and the saving is only
        about a millisecond per trace.

    Returns dict: shift1, shift2, coef1, coef2, misfit, iter_no, peak
    """
    # 1. Demean using 90% of P-wave window (pre-noise)
    L_noise = round((pwavetime - 0.1 * pwavetime) / dt)
    y = comp_data.astype(float) - comp_data[:L_noise].mean()

    # 2. Integrate counts to raw displacement
    y_int = np.cumsum(y) * dt

    # 3. Normalise to peak absolute value
    peak = np.abs(y_int).max()
    if peak < 1e-30:
        return {'shift1': 0, 'shift2': 0, 'coef1': 0.0, 'coef2': 0.0,
                'misfit': 1.0, 'iter_no': 1, 'peak': peak}
    y_int /= peak
    if decimate > 1:
        y_int = y_int[::decimate]
        dt = dt * decimate

    # 4. Trim taper ends
    # MATLAB: d = dataobs(taperlen : numpo-taperlen)  [1-based, inclusive]
    # Python:  d = y_int[taperlen-1 : numpo-taperlen]
    numpo    = len(y_int)
    taperlen = round(perctaper * numpo)
    d        = y_int[taperlen - 1:numpo - taperlen]

    # 5. Build shift grid: -isetlim to +isetlim with step floor(isetlim/_grid_density)
    isetlim  = int(np.ceil(timlim / dt))
    loopstep = max(1, int(np.floor(isetlim / _grid_density)))
    loopvals = np.arange(-isetlim, isetlim + 1, loopstep, dtype=int)

    # 6. Build shifted-template matrices (cast to requested dtype for BLAS)
    D1 = _build_shift_matrix(mouse1, loopvals, numpo, taperlen).astype(_dtype)
    D2 = _build_shift_matrix(mouse2, loopvals, numpo, taperlen).astype(_dtype)
    d  = d.astype(_dtype)

    # 7. Vectorised 2-D search: find (shift1, shift2) that minimises misfit
    c1_grid, c2_grid, misfit_grid = _vectorised_2d_search(D1, D2, d)

    flat_idx   = int(np.argmin(misfit_grid))
    idx1, idx2 = np.unravel_index(flat_idx, misfit_grid.shape)
    if refine and loopstep > 1:
        s1, s2 = int(loopvals[idx1]), int(loopvals[idx2])
        loc1 = np.arange(max(-isetlim, s1 - loopstep), min(isetlim, s1 + loopstep) + 1, dtype=int)
        loc2 = np.arange(max(-isetlim, s2 - loopstep), min(isetlim, s2 + loopstep) + 1, dtype=int)
        F1 = _build_shift_matrix(mouse1, loc1, numpo, taperlen).astype(_dtype)
        F2 = _build_shift_matrix(mouse2, loc2, numpo, taperlen).astype(_dtype)
        fc1, fc2, fmis = _vectorised_2d_search(F1, F2, d)
        k1, k2 = np.unravel_index(int(np.argmin(fmis)), fmis.shape)
        if fmis[k1, k2] < misfit_grid[idx1, idx2]:
            return {
                'shift1':   int(loc1[k1]),
                'shift2':   int(loc2[k2]),
                'coef1':    float(fc1[k1, k2]),
                'coef2':    float(fc2[k1, k2]),
                'misfit':   float(fmis[k1, k2]),
                'iter_no':  int(idx1 * len(loopvals) + idx2 + 1),
                'peak':     peak,
            }

    # iter_no: 1-based counter matching MATLAB's variable j (outer-loop-major)
    n2      = len(loopvals)
    iter_no = int(idx1 * n2 + idx2 + 1)

    return {
        'shift1':   int(loopvals[idx1]),
        'shift2':   int(loopvals[idx2]),
        'coef1':    float(c1_grid[idx1, idx2]),
        'coef2':    float(c2_grid[idx1, idx2]),
        'misfit':   float(misfit_grid[idx1, idx2]),
        'iter_no':  iter_no,
        'peak':     peak,
    }


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC: LOW-LEVEL CHARACTERISATION
# ══════════════════════════════════════════════════════════════════════════════

def characterize(y, zeros, poles, gain, count2ground, instTcorner,
                 dt, endtime, pwavetime, swavetime, timlim=20.0,
                 _grid_density=50, _dtype=np.float64):
    """
    Fit Mouse I and Mouse II to a single component array.

    Mirrors MATLAB my_realmouse_v02.m for one component.

    Parameters
    ----------
    y            : 1-D array, raw count record (velocity seismogram)
    zeros, poles : array-like of complex, seismometer transfer function
    gain         : float, A0 normalisation constant
    count2ground : float, physical unit per count (e.g. 1e-9 m/s per count)
    instTcorner  : float, long-period instrument corner in seconds
    dt           : float, sample interval (s)
    endtime      : float, record length (s); len(y) should be round(endtime/dt)+1
    pwavetime    : float, P-wave arrival time (s from trace start)
    swavetime    : float, S-wave arrival time (s); synthetic mice start here
    timlim       : float, half-width of shift search window (s); default 20

    Returns
    -------
    dict with keys: shift1, shift2, coef1, coef2, truemax1, truemax2,
                    misfit, iter_no, messages
    """
    zeros  = np.asarray(zeros, dtype=complex)
    poles  = np.asarray(poles, dtype=complex)

    mouse1, mouse2 = _build_synthetic_mice(zeros, poles, gain, dt, endtime, swavetime)

    n_sig  = round(endtime / dt) + 1
    y_seg  = y[:n_sig]

    res = _invert_component(y_seg, mouse1, mouse2, dt, pwavetime, endtime, timlim,
                            _grid_density=_grid_density, _dtype=_dtype)

    # Physical unit conversion:
    # peak x count2ground x 4*pi^2 / instTcorner^2  ->  m/s^2 (acceleration)
    valmax = res['peak'] * count2ground * 4.0 * np.pi**2 * (1.0 / instTcorner)**2
    true1  = res['coef1'] * valmax
    true2  = res['coef2'] * valmax

    isetlim  = int(np.ceil(timlim / dt))
    messages = []

    if abs(res['coef1']) >= 3.0 * abs(res['coef2']):
        messages.append('Mouse I is dominating (> 3-times) over Mouse II')
    elif abs(res['coef2']) >= 3.0 * abs(res['coef1']):
        messages.append('Mouse II is dominating (> 3-times) over Mouse I')

    if abs(res['shift1']) >= isetlim:
        messages.append(
            'WARNING: shift of Mouse I reached limit, check timlim or swavetime')
    if abs(res['shift2']) >= isetlim:
        messages.append(
            'WARNING: shift of Mouse II reached limit, check timlim or swavetime')

    if abs(res['coef1']) <= 0.2 and abs(res['coef2']) <= 0.2:
        messages.append(
            'No large mice found on this component; amplitude < 0.2 -- inversion may be wrong')
    if res['misfit'] > 0.5:
        messages.append(
            'WARNING: Misfit > 0.5; the fit is poor and results may be unreliable')

    return {
        'shift1':   res['shift1'],
        'shift2':   res['shift2'],
        'coef1':    res['coef1'],
        'coef2':    res['coef2'],
        'truemax1': true1,
        'truemax2': true2,
        'misfit':   res['misfit'],
        'iter_no':  res['iter_no'],
        'messages': messages,
    }


# ══════════════════════════════════════════════════════════════════════════════
# INSTRUMENT PARAMETER EXTRACTION (from ObsPy response)
# ══════════════════════════════════════════════════════════════════════════════

def _paz_from_response(response):
    """
    Extract (zeros, poles, gain, count2ground, instTcorner) from an ObsPy
    instrument response object.
    """
    paz          = response.get_paz()
    sensitivity  = response.instrument_sensitivity.value   # counts per m/s

    zeros        = np.asarray(paz.zeros, dtype=complex)
    poles        = np.asarray(paz.poles, dtype=complex)
    gain         = paz.normalization_factor * paz.stage_gain
    count2ground = 1.0 / sensitivity

    # Long-period corner: period of the slowest (smallest magnitude) pole
    abs_p = np.abs(poles)
    abs_p = abs_p[abs_p > 1e-6]
    instTcorner  = (2.0 * np.pi / abs_p.min()) if len(abs_p) else 120.0

    return zeros, poles, gain, count2ground, instTcorner


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC: PIPELINE-COMPATIBLE CHECK FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def _s_arrival(tr, vs=3.5):
    """
    Estimated S arrival of a trace, in seconds from the start of the trace:
    (origin time - trace start) + hypocentral distance / vs.

    The event origin comes from config.org and the station coordinates from
    config.inv (both exist in the pipeline workers). Returns None if anything is
    missing, and check() then uses the middle of the analysis window as before.
    """
    try:
        from obspy.geodetics import gps2dist_azimuth
        org = config.org
        c = config.inv.get_coordinates(tr.id, tr.stats.starttime)
        dist = gps2dist_azimuth(org.latitude, org.longitude,
                                c['latitude'], c['longitude'])[0] / 1000.0
        depth = (org.depth or 0.0) / 1000.0
        hypo = float(np.sqrt(dist ** 2 + depth ** 2))
        return float(org.time - tr.stats.starttime) + hypo / vs
    except Exception:
        return None


# When is a fitted mouse removed? misfit says how well the mouse shape explains the record (lower = better);
# size is the step in input acceleration of the fitted mouse in m/s^2 (the "valmax" of the MATLAB code: peak
# of the integrated record x count2ground x 4 pi^2 / Tcorner^2). A trace is removed when its largest
# coefficient is above 0.2 and ONE of the rules of its magnitude class holds: misfit below the first number
# and size at least the second. Large earthquakes need stricter rules, because their own slow ground motion
# looks like a mouse. The values were chosen by eye on Greek events (2012-2025) and checked on 50 further
# random events of 2014-2024.
LARGE_MAGNITUDE = 5.45                    # events of M 5.5 and above (catalogue magnitude)
MOUSE_RULES = ((0.55, 2.0e-6),            # a mouse
               (0.75, 3.0e-4))            # a very big disturbance may fit less well
MOUSE_RULES_LARGE = ((0.10, 1.5e-5),
                     (0.30, 6.0e-5))


def _magnitude():
    """Catalogue magnitude of the event of the pipeline, or None."""
    try:
        import event
        return float(event.getMagnitude(config.evt, config.org).mag)
    except Exception:
        return None


def _rules(magnitude=None, min_size=None):
    """
    The (misfit limit, minimum size) pairs for an event of this magnitude (None: the magnitude of the
    pipeline event; if there is none, the rules of the smaller events). min_size, used for tests only,
    replaces the size of the first rule; 0 = no size limit.
    """
    if magnitude is None:
        magnitude = _magnitude()
    rules = MOUSE_RULES_LARGE if magnitude is not None and magnitude >= LARGE_MAGNITUDE else MOUSE_RULES
    if min_size is not None:
        rules = ((rules[0][0], float(min_size)),) + rules[1:]
    return rules


def _lf_hf(data, dt, count2ground, pwavetime, s_time):
    """
    Slow-to-fast ratio of the record: RMS of the ground velocity at 0.01-0.1 Hz over its RMS at
    0.5-8 Hz (zero-phase 4th-order band-pass), from 5 s before the S arrival to the end of the
    analysed record. data: counts, the same samples as the fit. None if it cannot be computed.
    """
    try:
        data = np.asarray(data, dtype=np.float64)
        fs = 1.0 / dt
        hi = min(8.0, 0.45 * fs)
        if hi <= 0.6:
            return None
        n_noise = max(int(round((pwavetime - 0.1 * pwavetime) / dt)), 1)
        v = (data - data[:n_noise].mean()) * count2ground
        post = np.arange(v.size) * dt >= s_time - 5.0
        if post.sum() < 10:
            return None
        lf = _sosfiltfilt(_butter(4, [0.01, 0.1], 'bandpass', fs=fs, output='sos'), v)
        hf = _sosfiltfilt(_butter(4, [0.5, hi], 'bandpass', fs=fs, output='sos'), v)
        r_hf = float(np.sqrt(np.mean(hf[post] ** 2)))
        if r_hf <= 0.0:
            return None
        return float(np.sqrt(np.mean(lf[post] ** 2))) / r_hf
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# GARBAGE: slow records without an earthquake (a category of its own, not a mouse)
# ══════════════════════════════════════════════════════════════════════════════
# Records that hold slow motion (0.01-0.1 Hz) but hardly any earthquake in the high band: mostly far or noisy
# stations. They fit the mouse templates only by chance and, in the inversion, the slow noise is read as signal.
# A trace is garbage when all three hold:
#       hf_snr < GARBAGE_HF_SNR          the earthquake hardly stands out of the noise
#       lf_hf  > GARBAGE_LF_HF           much slow motion compared with the shaking (see _lf_hf)
#       peak velocity < GARBAGE_PGV      a weak record
# hf_snr = RMS of the 0.5-8 Hz velocity from 5 s before S to the end of the window, over the RMS of the same band in the
# pre-event noise (the first 0.9 * t_start_origin seconds).
GARBAGE_CHECK = True            # check() also flags the garbage traces; check(garbage=False) flags the mice only
GARBAGE_HF_SNR = 15.0
GARBAGE_LF_HF = 0.25
GARBAGE_PGV = 3.0e-4            # peak velocity, m/s (counts / sensitivity)


def _garbage_features(data, dt, count2ground, pwavetime, s_time, endtime):
    """hf_snr, peak velocity (m/s) and lf_hf of one trace (counts), or None if they cannot be computed."""
    if _butter is None:
        return None
    data = np.asarray(data, dtype=np.float64)
    fs = 1.0 / dt
    hi = min(8.0, 0.45 * fs)
    if hi <= 0.6:
        return None
    n_noise = max(int(round((pwavetime - 0.1 * pwavetime) / dt)), 1)
    v = (data - data[:n_noise].mean()) * count2ground
    t = np.arange(v.size) * dt
    hf = _sosfiltfilt(_butter(4, [0.5, hi], 'bandpass', fs=fs, output='sos'), v)
    post = (t >= s_time - 5.0) & (t <= endtime)
    noise = t < 0.9 * pwavetime
    if post.sum() < 10 or noise.sum() < 10:
        return None
    r_noise = float(np.sqrt(np.mean(hf[noise] ** 2)))
    r_post = float(np.sqrt(np.mean(hf[post] ** 2)))
    n_sig = int(round(endtime / dt)) + 1
    return {'hf_snr': r_post / r_noise if r_noise > 0 else float('nan'),
            'pgv': float(np.abs(v[t <= endtime]).max()),
            'lf_hf': _lf_hf(data[:n_sig], dt, count2ground, pwavetime, s_time)}


def _is_garbage(f):
    """The garbage rule on the features of _garbage_features()."""
    if f is None or f['lf_hf'] is None or not np.isfinite(f['lf_hf']):
        return False
    return bool(np.isfinite(f['hf_snr']) and f['hf_snr'] < GARBAGE_HF_SNR and
                f['lf_hf'] > GARBAGE_LF_HF and f['pgv'] < GARBAGE_PGV)


def garbage_check(stream, t_start_origin=10, t_min=0, t_max=120, inventory=None, vs=3.5):
    """
    Trace IDs of the stream that the garbage rule flags (see GARBAGE_*), whether or not the mouse check flags them.
    A trace for which the features cannot be computed is not flagged (logged); nothing here raises.
    """
    out = []
    try:
        st = stream.copy()
        if inventory:
            st.attach_response(inventory)
        for tr in st:
            try:
                zeros, poles, gain, c2g, tc = _paz_from_response(tr.stats.response)
                dt = tr.stats.delta
                endtime = min(t_start_origin + t_max, (tr.stats.npts - 1) * dt)
                s = _s_arrival(tr, vs)
                if s is None:
                    swavetime = t_start_origin + 0.5 * (t_max - t_start_origin)
                else:
                    swavetime = min(max(s, t_start_origin + 1.0), endtime - 20.0)
                f = _garbage_features(tr.data, dt, c2g, t_start_origin, swavetime, endtime)
                if _is_garbage(f):
                    out.append(tr.get_id())
                    if _HAS_CONFIG:
                        config.logger.info('Garbage check DETECTED for %s: hf_snr=%.1f lf_hf=%.2f peak velocity=%.1e m/s',
                                           tr.get_id(), f['hf_snr'], f['lf_hf'], f['pgv'])
            except Exception as exc:
                if _HAS_CONFIG:
                    config.logger.warning('Garbage check failed for %s: %s -- not flagged', tr.get_id(), exc)
    except Exception as exc:
        if _HAS_CONFIG:
            config.logger.warning('garbage_check() failed: %s -- nothing flagged', exc)
        return []
    return out


def check(stream, t_start_origin=10, t_min=0, t_max=120, inventory=None,
          amplitude_threshold=0.20, vs=3.5, min_size=None, garbage=None, magnitude=None):
    """
    Pipeline entry point -- same call as mouse2.check().

    A trace is flagged as a mouse when max(|coef1|, |coef2|) > amplitude_threshold and one of the rules
    for the magnitude of the event holds (MOUSE_RULES, MOUSE_RULES_LARGE):
        M < 5.5 :  misfit < 0.55 and size >= 2e-6 m/s^2,   or  misfit < 0.75 and size >= 3e-4
        M >= 5.5:  misfit < 0.10 and size >= 1.5e-5,       or  misfit < 0.30 and size >= 6e-5
    It is also flagged when the garbage rule holds (garbage_check()).

    Parameters
    ----------
    stream              : obspy.core.stream.Stream
    t_start_origin      : float, seconds of pre-event record (~P-arrival time)
    t_min, t_max        : float, analysis window (s from trace start)
    inventory           : obspy.core.inventory.Inventory, optional
    amplitude_threshold : float (default 0.2)
    vs                  : float, S velocity (km/s) used to estimate the S arrival of
                          each station (default 3.5). The search for the mouse is
                          centred on this time (+- 20 s), as in the MATLAB code.
    min_size            : float, m/s^2, for tests: replaces the size of the first rule (0 = no size limit)
    garbage             : bool (default GARBAGE_CHECK) -- also flag the slow records without earthquake
                          (garbage_check(), a category of its own); False flags the mice only
    magnitude           : float, default the magnitude of the pipeline event

    Returns
    -------
    list of str -- trace IDs flagged as mouse-contaminated (and, if garbage, the garbage traces)
    """
    try:
        rules = _rules(magnitude, min_size)
        st = stream.copy()
        if inventory:
            st.attach_response(inventory)
        # The search is a small matrix product per trace. check() runs in the
        # workers of a process pool, and with many BLAS threads in every worker
        # the product is hundreds of times slower (oversubscription). One BLAS
        # thread, only inside this call; the previous limit is restored afterwards.
        if _threadpool_limits is not None:
            with _threadpool_limits(limits=1):
                flagged = _run_check(st, t_start_origin, t_min, t_max,
                                     rules, amplitude_threshold, vs)
        else:
            flagged = _run_check(st, t_start_origin, t_min, t_max,
                                 rules, amplitude_threshold, vs)
        if GARBAGE_CHECK if garbage is None else garbage:
            flagged = flagged + [i for i in garbage_check(stream, t_start_origin, t_min, t_max, inventory, vs)
                                 if i not in flagged]
        return flagged
    except Exception as exc:
        if _HAS_CONFIG:
            config.logger.warning('mouse.check() failed globally: %s', exc)
        return [tr.get_id() for tr in stream]


# The fit works on the integrated record at about DECIMATE_TO_HZ (the integral is smooth, so keeping every
# q-th sample loses nothing that matters: the size does not depend on the sampling rate) and refines the
# onsets around the best pair of the coarse grid to one decimated sample (0.1 s). DECIMATE_TO_HZ = 0 or None: full rate.
DECIMATE_TO_HZ = 10.0
REFINE_ONSETS = True

# Optional band-pass of the raw record before the integration, as the old detector does (mouse2.prepR: the mean of the pre-event noise, then a
# causal 4-corner band-pass 0.005-8 Hz, then the integration). None = no filter (the default). mouse_compare.py --prefilter sets it to (0.005, 8.0) to
# compare the two detectors with the same pre-processing. With the filter the new detector misses most real mice (the filter distorts their slow shape).
PREFILTER = None


def _prefiltered(data, dt, pwavetime):
    """data (counts) as the fit takes it: unchanged, or with the mean of the pre-event noise removed and the PREFILTER band-pass applied."""
    if not PREFILTER:
        return data
    from obspy.signal.filter import bandpass as _obspy_bandpass
    x = np.asarray(data, dtype=np.float64)
    x = x - x[:max(1, int(round(0.9 * pwavetime / dt)))].mean()
    return _obspy_bandpass(x, PREFILTER[0], PREFILTER[1], 1.0 / dt, corners=4, zerophase=False)


def _fit_trace(tr, t_start_origin, t_max, vs=3.5, cache=None):
    """
    Fit of one trace as in the pipeline check: returns a dict with the fit result `res`, the S time used, the
    size in m/s^2, max |coefficient|, count2ground and the number of samples used. `cache` is a dict that is
    reused between the components of a station (the synthetic mice).
    """
    if cache is None:
        cache = {}
    zeros, poles, gain, count2ground, instTcorner = _paz_from_response(tr.stats.response)
    dt = tr.stats.delta

    # Only analyse up to the end of the requested window, not the full trace (a trace may be much longer
    # than t_max, e.g. 500 s): the mouse only needs to be detected within [0, t_start_origin + t_max].
    full_endtime = (tr.stats.npts - 1) * dt
    endtime      = min(t_start_origin + t_max, full_endtime)
    n_sig        = round(endtime / dt) + 1

    pwavetime = t_start_origin
    timlim    = 20.0  # fixed at MATLAB default; sufficient for detection
    # The search window is centred on the S arrival of this station (a mouse starts with the strong shaking).
    # Without coordinates or event, the middle of the window is used, as before.
    _s = _s_arrival(tr, vs)
    if _s is None:
        swavetime = t_start_origin + 0.5 * (t_max - t_start_origin)
    else:
        swavetime = min(max(_s, pwavetime + 1.0), endtime - timlim)

    # decimation of the integrated record (see DECIMATE_TO_HZ)
    q = 1
    if DECIMATE_TO_HZ and 1.0 / dt >= 2.0 * DECIMATE_TO_HZ:
        q = max(1, int(round(1.0 / dt / DECIMATE_TO_HZ)))
    dt_fit      = dt * q
    n_fit       = (n_sig - 1) // q + 1
    endtime_fit = (n_fit - 1) * dt_fit

    # Build synthetic mice once per unique response (all components of the same station share the same PAZ).
    key = (tuple(np.round(np.concatenate([poles.real, poles.imag]), 6)),
           round(gain, 2), round(endtime_fit, 4), round(swavetime, 3), round(dt_fit, 6))
    if key not in cache:
        cache[key] = _build_synthetic_mice(zeros, poles, gain, dt_fit, endtime_fit, swavetime)
    mouse1, mouse2 = cache[key]

    res = _invert_component(_prefiltered(tr.data[:n_sig], dt, pwavetime), mouse1, mouse2, dt, pwavetime, endtime_fit, timlim,
                            _grid_density=25, _dtype=np.float64, decimate=q, refine=REFINE_ONSETS)
    max_amp = max(abs(res['coef1']), abs(res['coef2']))
    # size of the fitted mouse in m/s^2 (as "valmax" in the MATLAB code)
    size = max_amp * res['peak'] * count2ground * 4.0 * np.pi ** 2 / instTcorner ** 2
    return {'res': res, 'S': swavetime, 'size': size, 'max_amp': max_amp, 'count2ground': count2ground,
            'n_sig': n_sig, 'dt': dt, 'pwavetime': pwavetime}


def _run_check(st, t_start_origin, t_min, t_max,
               rules, amplitude_threshold, vs=3.5):
    """Internal: run per-trace mouse detection on a prepared stream."""
    flagged    = []
    _mice_cache = {}   # reuse synthetic mice across components of the same station

    for tr in st:
        try:
            fit = _fit_trace(tr, t_start_origin, t_max, vs, _mice_cache)
            res, size, max_amp, swavetime = fit['res'], fit['size'], fit['max_amp'], fit['S']

            detected = max_amp > amplitude_threshold and \
                any(res['misfit'] < misfit and size >= min_size for misfit, min_size in rules)

            if _HAS_CONFIG:
                config.logger.info(
                    'Mouse check %s for %s: misfit=%.3f amp=%.3f size=%.1e m/s2 (S at %.0f s)',
                    'DETECTED' if detected else 'OK',
                    tr.get_id(), res['misfit'], max_amp, size, swavetime)

            if detected:
                flagged.append(tr.get_id())

        except Exception as exc:
            if _HAS_CONFIG:
                config.logger.warning(
                    'Mouse check failed for %s: %s -- treating as contaminated',
                    tr.get_id(), exc)
            flagged.append(tr.get_id())

    return flagged


# ══════════════════════════════════════════════════════════════════════════════
# SELF-TEST  (python mouse.py  [/path/to/test/data])
# ══════════════════════════════════════════════════════════════════════════════

def _self_test(datadir):
    """
    Verify against Zahradnik's MATLAB expected output (Mice_Fit_DROunc.dat).

    All 18 quantities (shift1, shift2, mouse1, mouse2, misfit, iter for each
    of 3 components) must match to within 0.01% of the MATLAB reference values.
    """
    import time

    C   = np.loadtxt(os.path.join(datadir, 'Invert.dat'), comments='%')
    endtime, pwavetime, swavetime, timlim = C[0], C[1], C[2], C[3]

    zeros        = np.array([0+0j, 0+0j])
    poles        = np.array([-0.037014+0.037008j, -0.037014-0.037008j,
                               -197.92  +207.35j,   -197.92  -207.35j,
                               -911.06  +0j])
    gain         = 74911164.0
    count2ground = 1e-9
    instTcorner  = 120.0

    A  = np.loadtxt(os.path.join(datadir, 'DROunc.dat'))
    dt = A[1, 0] - A[0, 0]

    # Reference values from MATLAB Mice_Fit_DROunc.dat
    expected = {
        'N': {'shift1': -1040, 'shift2':  240,
              'mouse1': -8.306063e-07, 'mouse2':  3.643758e-05,
              'misfit': 0.023502, 'iter': 2481},
        'E': {'shift1':  -840, 'shift2':  200,
              'mouse1':  6.460848e-07, 'mouse2': -4.710079e-06,
              'misfit': 0.220187, 'iter': 2985},
        'Z': {'shift1': -2000, 'shift2':  200,
              'mouse1':  1.358798e-08, 'mouse2': -4.491238e-05,
              'misfit': 0.017098, 'iter':   56},
    }

    t0     = time.time()
    m1, m2 = _build_synthetic_mice(zeros, poles, gain, dt, endtime, swavetime)
    t_mice = time.time() - t0

    ilft  = 0
    irgh  = round(endtime / dt) + 1   # 50001 samples (0..500 s)

    hdr = ('Comp   shift1   shift2          mouse1          mouse2    misfit   iter')
    print('\n' + hdr)
    print('-' * len(hdr))

    all_ok = True
    for col_idx, cname in enumerate(['N', 'E', 'Z']):
        y   = A[ilft:irgh, col_idx + 1].copy()
        res = _invert_component(y, m1, m2, dt, pwavetime, endtime, timlim)

        valmax = res['peak'] * count2ground * 4.0 * np.pi**2 * (1.0 / instTcorner)**2
        mo1    = res['coef1'] * valmax
        mo2    = res['coef2'] * valmax
        ex     = expected[cname]

        ok = [
            res['shift1']  == ex['shift1'],
            res['shift2']  == ex['shift2'],
            abs((mo1 - ex['mouse1']) / (abs(ex['mouse1']) + 1e-40)) < 1e-4,
            abs((mo2 - ex['mouse2']) / (abs(ex['mouse2']) + 1e-40)) < 1e-4,
            abs(res['misfit'] - ex['misfit']) < 1e-4,
            res['iter_no'] == ex['iter'],
        ]
        mark   = 'OK' if all(ok) else 'FAIL'
        all_ok &= all(ok)

        print(f'{mark} {cname}  {res["shift1"]:>7}  {res["shift2"]:>7}'
              f'  {mo1:>15.6e}  {mo2:>15.6e}  {res["misfit"]:.6f}  {res["iter_no"]}')

        if not all(ok):
            labels = ['shift1', 'shift2', 'mouse1', 'mouse2', 'misfit', 'iter']
            print(f'   EXP {ex["shift1"]:>7}  {ex["shift2"]:>7}'
                  f'  {ex["mouse1"]:>15.6e}  {ex["mouse2"]:>15.6e}'
                  f'  {ex["misfit"]:.6f}  {ex["iter"]}')
            print('   FAILED:', [l for l, o in zip(labels, ok) if not o])

    elapsed = time.time() - t0
    print()
    print(f'Mice construction : {t_mice*1000:.1f} ms')
    print(f'Total (3 comps)   : {elapsed*1000:.0f} ms')
    if all_ok:
        print('ALL CHECKS PASSED -- matches MATLAB output exactly.')
    else:
        print('SOME CHECKS FAILED -- see details above.')
    return all_ok


if __name__ == '__main__':
    _datadir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/for_efthimios_2'
    _ok = _self_test(_datadir)
    sys.exit(0 if _ok else 1)
