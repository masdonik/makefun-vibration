"""Vibration trend classifier and onset estimator (Python 3.13, standard library only).

For each case /input/<id>.in (a JSON line with timestamps and values) it writes /output/<id>.out with a label and
an onset time. Steps: find the inactive floor, apply the insufficient-data rules A, B and C, remove glitches and
restart transients, then fit a one-change model (step, ramp, hinge) to the cleaned baseline in log amplitude and
tell no_change, spike_recovery, step_stable and sustained_rise apart by what the baseline does after the change.
"""
import glob
import json
import math
import os

MIN_ACTIVE = 15
MIN_SPAN = 14.0
BINS = 100
RISE_RATIO = 0.95
SPIKE_RUN = 3
SPIKE_DUR = 1.0
SPIKE_THR = 0.12


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def rolling_median(y, w):
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        out.append(median(y[max(0, i - h):min(n, i + h + 1)]))
    return out


def find_active(v):
    """Indices of active readings: everything above the inactive floor, when the series has one."""
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    # a floor is far below the operating level: a gap of at least 3.5x between neighbours and 8x between medians
    best = None
    for k in range(max(3, int(0.04 * n)), n - 4):
        if sv[k] >= 3.5 * sv[k - 1] and median(sv[k:]) >= 8.0 * median(sv[:k]):
            if best is None or sv[k] / sv[k - 1] > best[0]:
                best = (sv[k] / sv[k - 1], k)
    if best is not None:
        cut = sv[best[1]]
        return [i for i in range(n) if v[i] >= cut]
    k = max(3, int(0.08 * n))
    f0 = median(sv[:k])
    lows = [x for x in v if x <= 1.7 * f0]
    zone = [x for x in v if 1.7 * f0 < x <= 2.2 * f0]
    high = [x for x in v if x > 2.2 * f0]
    first_high = next((i for i in range(n) if v[i] > 2.2 * f0), n)
    revisits = sum(1 for i in range(first_high, n) if v[i] <= 1.7 * f0)
    if len(lows) >= k and len(high) >= 5 and len(zone) <= 0.05 * n and median(high) >= 3.0 * f0 and revisits >= 3:
        return [i for i in range(n) if v[i] > 1.7 * f0]
    return list(range(n))


def glitch_flags(y):
    """True where a reading sits far from its neighbours (an isolated sensor glitch)."""
    n = len(y)
    if n < 7:
        return [False] * n
    med = rolling_median(y, 7)
    res = [a - b for a, b in zip(y, med)]
    sigma = max(0.02, 1.4826 * median([abs(r) for r in res]))
    lim = max(0.5, 5.0 * sigma)
    return [abs(r) > lim for r in res]


def bin_series(t, y, nb):
    """Equal-count bins: (time, level, count) per bin, level the median of the bin."""
    n = len(t)
    if n <= nb:
        return [(t[i], y[i], 1) for i in range(n)]
    out = []
    for b in range(nb):
        lo = b * n // nb
        hi = (b + 1) * n // nb
        out.append((median(t[lo:hi]), median(y[lo:hi]), hi - lo))
    return out


def sse_const(vals, ws):
    sw = sum(ws)
    if sw == 0:
        return 0.0, 0.0
    m = sum(v * w for v, w in zip(vals, ws)) / sw
    return sum(w * (v - m) ** 2 for v, w in zip(vals, ws)), m


def classify(times, values):
    n = len(times)
    act = find_active(values)
    ta = [times[i] for i in act]
    # rule A and B use the active timestamps with glitches kept
    if len(act) < MIN_ACTIVE:
        return "insufficient_data", None
    if ta[-1] - ta[0] < MIN_SPAN:
        return "insufficient_data", None
    ya = [math.log(values[i]) for i in act]
    gl = glitch_flags(ya)
    keep = [i for i in range(len(act)) if not gl[i]]
    t = [ta[i] for i in keep]
    y = [ya[i] for i in keep]
    # restart transients: the first readings after an inactive stretch or a gap that sit above what follows
    inactive_before = set()
    pos = {idx: p for p, idx in enumerate(act)}
    prev_orig = None
    drop = set()
    for j in range(len(t)):
        orig = act[keep[j]]
        gap = (j > 0 and t[j] - t[j - 1] >= 3.0)
        restart = j > 0 and (orig - act[keep[j - 1]] > 1 or gap)
        if restart:
            ref = median(y[j + 4:j + 10]) if len(y) > j + 6 else None
            if ref is not None:
                m = 0
                jj = j
                while jj < len(t) and m < 4 and t[jj] - t[j] < 4.0 and y[jj] - ref > 0.06:
                    drop.add(jj)
                    jj += 1
                    m += 1
    t2 = [t[j] for j in range(len(t)) if j not in drop]
    y2 = [y[j] for j in range(len(t)) if j not in drop]
    if len(y2) < 12:
        return "no_change", None
    return decide(ta, t2, y2)


def decide(ta, t, y):
    n = len(t)
    nb = min(BINS, n)
    sm9 = rolling_median(y, 9)
    sigma = max(0.02, 1.4826 * median([abs(p - q) for p, q in zip(y, sm9)]))
    base0 = median(y[:max(8, n // 4)])
    end = median(y[-max(8, n // 10):])
    thr = max(0.15, 3.0 * sigma / math.sqrt(max(1.0, n / 12.0)) + 0.08)
    shift = end - base0
    # rule C: a departure only at the very end, 2 to 5 elevated readings
    if tail_departure(ta, t, y, sigma):
        return "insufficient_data", None
    sp = find_spike(t, y, base0, max(SPIKE_THR, 3.5 * sigma))
    if sp is not None:
        return "spike_recovery", sp
    if abs(shift) < thr:
        return "no_change", None
    B = bin_series(t, y, nb)
    bt = [x[0] for x in B]
    by = [x[1] for x in B]
    bw = [float(x[2]) for x in B]
    onset_step = fit_step(bt, by, bw)
    raw = [math.exp(x) for x in by]
    hinge_sse, onset_rise, step_sse = fit_rise(bt, raw, bw)
    if onset_step is None or onset_rise is None:
        return "no_change", None
    if hinge_sse < RISE_RATIO * step_sse:
        return "sustained_rise", onset_rise
    return "step_stable", onset_step


def find_spike(t, y, base0, thr):
    """A run of at least 3 readings (over 1.2 days) above the baseline, after which the level mostly returns."""
    n = len(y)
    sm = rolling_median(y, 5)
    el = [sm[i] - base0 > thr for i in range(n)]
    runs = []
    i = 0
    while i < n:
        if el[i]:
            j = i
            while j + 1 < n and (el[j + 1] or (j + 2 < n and el[j + 2])):
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    best = None
    for s, e in runs:
        if e - s + 1 < SPIKE_RUN or t[e] - t[s] < SPIKE_DUR or e >= n - 5 or s < 6:
            continue
        peak = max(sm[s:e + 1]) - base0
        post = median(y[e + 1:e + 1 + max(6, (n - e) // 2)]) - base0
        if post < 0.5 * peak:
            if best is None or peak > best[0]:
                best = (peak, s)
    if best is None:
        return None
    s = best[1]
    return 0.5 * (t[s - 1] + t[s])


def tail_departure(ta, t, y, sigma):
    n = len(t)
    if n < 20:
        return False
    for k in range(2, 6):
        pre = y[:n - k]
        base = median(pre[-max(8, len(pre) // 2):])
        spread = max(0.05, 1.4826 * median([abs(a - base) for a in pre[-max(8, len(pre) // 2):]]))
        if all(v - base > max(0.2, 4 * spread) for v in y[n - k:]) and (n - k) >= 8:
            if (len(y) > k and y[n - k - 1] - base < max(0.2, 4 * spread)):
                mid = 0.5 * (t[n - k - 1] + t[n - k])
                if ta[-1] - mid < 7.0:
                    return True
    return False


def spike_onset(t, y, smooth, base, peak, peak_i):
    half = base + 0.35 * (peak - base)
    j = peak_i
    while j > 0 and smooth[j - 1] > half:
        j -= 1
    lo = max(0, j - 1)
    return 0.5 * (t[lo] + t[j]) if j > 0 else t[0]


def fit_step(bt, by, bw):
    """Onset of the best single change in log amplitude: a step or a ramp of several widths (its start)."""
    m = len(bt)
    best = None
    for ci in range(4, m - 4):
        tc = bt[ci]
        for w in (0.0, 3.0, 7.0, 14.0, 28.0, 56.0):
            pre = [i for i in range(m) if bt[i] < tc]
            post = [i for i in range(m) if bt[i] >= tc + w]
            if len(pre) < 4 or len(post) < 4:
                continue
            a = sse_const([by[i] for i in pre], [bw[i] for i in pre])[1]
            b = sse_const([by[i] for i in post], [bw[i] for i in post])[1]
            sse = sum(bw[i] * (by[i] - a) ** 2 for i in pre) + sum(bw[i] * (by[i] - b) ** 2 for i in post)
            for i in range(m):
                if tc <= bt[i] < tc + w:
                    sse += bw[i] * (by[i] - (a + (b - a) * (bt[i] - tc) / w)) ** 2
            if best is None or sse < best[0]:
                best = (sse, tc, w)
    if best is None:
        return None
    # onset of an abrupt change is the middle of the gap between the last old and the first new reading
    sse, tc, w = best
    if w == 0.0:
        prev = [x for x in bt if x < tc]
        return 0.5 * (prev[-1] + tc) if prev else tc
    return tc


def fit_rise(bt, raw, bw):
    """Flat then a straight rise to the end, in amplitude with relative weights; also the best plateau fit for comparison."""
    m = len(bt)
    wt = [bw[i] / (raw[i] * raw[i]) for i in range(m)]
    hinge = None
    step = None
    for ci in range(4, m - 4):
        tc = bt[ci]
        pre = [i for i in range(m) if bt[i] < tc]
        post = [i for i in range(m) if bt[i] >= tc]
        sw = sum(wt[i] for i in pre)
        a = sum(wt[i] * raw[i] for i in pre) / sw
        sp = sum(wt[i] * (raw[i] - a) ** 2 for i in pre)
        sxx = sum(wt[i] * (bt[i] - tc) ** 2 for i in post)
        if sxx > 0:
            s = sum(wt[i] * (bt[i] - tc) * (raw[i] - a) for i in post) / sxx
            h = sp + sum(wt[i] * (raw[i] - a - s * (bt[i] - tc)) ** 2 for i in post)
            if hinge is None or h < hinge[0]:
                hinge = (h, tc)
        swp = sum(wt[i] for i in post)
        b = sum(wt[i] * raw[i] for i in post) / swp
        st = sp + sum(wt[i] * (raw[i] - b) ** 2 for i in post)
        if step is None or st < step:
            step = st
    if hinge is None or step is None:
        return 0.0, None, 1.0
    return hinge[0], hinge[1], step


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(dst, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(src, "*.in"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.loads(fh.readline())
            label, onset = classify(d["timestamps"], d["values"])
        except Exception:
            label, onset = "no_change", None
        if label in ("no_change", "insufficient_data"):
            onset = None
        else:
            lo, hi = d["timestamps"][0], d["timestamps"][-1]
            onset = float(min(max(onset if onset is not None else lo, lo), hi))
        with open(os.path.join(dst, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
