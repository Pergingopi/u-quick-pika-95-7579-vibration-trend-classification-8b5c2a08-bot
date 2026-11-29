#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun).

Each .in file in MAKEFUN_INPUT_DIR (default /input) holds one JSON
object with "timestamps" and "values" arrays; for every input a .out
file is written to MAKEFUN_OUTPUT_DIR (default /output) containing
{"label": ..., "onset_time": ...}. Python 3.13, standard library
only, no network access, no reads outside the input file.

How a series is judged (all statistics are taken in log10 amplitude
space, and medians are used wherever a centre is needed):

  * Floor separation. The readings are sorted and the widest gap
    between neighbours is found; when that gap is at least 0.30 and
    the cluster below it is tight, small, and far below the rest, the
    midpoint of the gap becomes the floor threshold. If no gap is
    that wide, an Otsu split is tried instead and accepted only when
    the two classes are well separated, the low class is tight, and
    a real multiplicative gap separates them, so a slow rise is
    never cut in half. Sustained low runs (three or more readings,
    or spanning three or more days) mark the sensor inactive; lone
    low readings inside active stretches are treated as glitches:
    their timestamps still count, their values do not.
  * Glitch pruning. A reading that sits far from the medians of its
    neighbours on both sides (or far from a one-sided neighbourhood
    of at least three) is dropped from the values, kept as a
    timestamp.
  * Coverage rules. Fewer than 15 active timestamps, or an active
    span under 14 days, means insufficient_data. Fewer than 13
    usable values after pruning means no_change.
  * Change hunt. A rolling window keeps the median of the previous
    20 readings; at each split it is compared with the median of the
    next 5 (fewer at the tail). The biggest upward jump that clears
    a noise-derived gate (at least 0.06, and at least 0.15 near the
    tail) is the leading candidate; weaker splits stay as backups.
  * Verdict. A candidate whose end level has fallen back to the
    earliest regime, or whose excursion was only a brief transient,
    is no_change. A multi-reading, multi-day peak that settles back
    toward baseline is spike_recovery. Otherwise the shape after the
    onset decides between sustained_rise (still climbing) and
    step_stable (levelled off). Confirmation windows around the
    onset must hold at least 6 pre readings spanning 10 days and
    at least 7 post readings spanning 14 days; a 2-5 reading tail
    inside 7 days, exactly 6 post readings, or a 7-14 day post span
    means insufficient_data. When the strongest candidate lands in
    that ambiguous band, an earlier candidate that fully confirms
    still wins.
  * Onset. For a gradual rise, a line is fitted to the early-rise
    band (raw values between 10% and 40% of the way from baseline
    to peak) and extrapolated back to the baseline level. Otherwise
    the onset is found by walking back from the split while the
    5-point smoothed median stays above the baseline plus a
    noise-aware margin.
"""
import bisect
import json
import math
import os


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def median_of(values):
    """Median of a sequence; 0.0 when the sequence is empty."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _ninetieth_over_first(linear_sorted):
    """90th-percentile element of a sorted linear list over its first."""
    size = len(linear_sorted)
    pick = max(1, int(size * 0.9)) - 1
    return linear_sorted[pick] / linear_sorted[0]


# ---------------------------------------------------------------------------
# Floor / inactive detection
# ---------------------------------------------------------------------------

def _widest_gap(sorted_logs):
    """(index, size) of the widest gap between adjacent sorted values."""
    best_size = 0.0
    best_index = -1
    for j in range(len(sorted_logs) - 1):
        gap = sorted_logs[j + 1] - sorted_logs[j]
        if gap > best_size:
            best_size = gap
            best_index = j
    return best_index, best_size


def _otsu_split(sorted_logs):
    """Best Otsu split as (index, low mean, high mean), or None."""
    total = sum(sorted_logs)
    n = len(sorted_logs)
    running = 0.0
    best = None
    for k in range(1, n):
        running += sorted_logs[k - 1]
        n1 = k
        n2 = n - k
        if n1 < 2 or n2 < 2:
            continue
        mean_low = running / n1
        mean_high = (total - running) / n2
        between = n1 * n2 / n * (mean_low - mean_high) ** 2
        if best is None or between > best[0]:
            best = (between, k, mean_low, mean_high)
    if best is None:
        return None
    return best[1], best[2], best[3]


def detect_floor_level(log_values):
    """Log10 threshold below which readings are floor/inactive, or None.

    Tries the widest-gap rule first, then the Otsu fallback; both
    demand a tight low cluster so a genuine step or rise is never
    mistaken for an inactive floor.
    """
    ordered = sorted(log_values)
    n = len(ordered)
    if n < 4:
        return None
    split, gap = _widest_gap(ordered)
    if split >= 1 and gap >= 0.30:
        low_linear = sorted(10.0 ** x for x in ordered[:split + 1])
        low_med = median_of(ordered[:split + 1])
        high_med = median_of(ordered[split + 1:])
        # A genuine step/rise also leaves a value gap; only call it a
        # floor when the low cluster sits far below the rest (median
        # ratio >= 5x), as inactive floor readings do.
        if (_ninetieth_over_first(low_linear) <= 3.5
                and (split + 1) / n <= 0.65
                and high_med - low_med >= 0.70):
            return 0.5 * (ordered[split] + ordered[split + 1])
    otsu = _otsu_split(ordered)
    if otsu is not None:
        k, mean_low, mean_high = otsu
        low_linear = sorted(10.0 ** x for x in ordered[:k])
        high_part = ordered[k:]
        gap_ratio = (10.0 ** min(high_part)) / low_linear[-1]
        if (mean_high - mean_low >= 0.50
                and 0.05 <= k / n <= 0.60
                and _ninetieth_over_first(low_linear) <= 3.5
                and gap_ratio >= 1.4):
            return 0.5 * (max(ordered[:k]) + min(high_part))
    return None


# ---------------------------------------------------------------------------
# Inactive runs and glitch pruning
# ---------------------------------------------------------------------------

def _low_runs(low_flags):
    """Yield (start, stop) spans of consecutive True flags."""
    n = len(low_flags)
    start = 0
    while start < n:
        if not low_flags[start]:
            start += 1
            continue
        stop = start
        while stop < n and low_flags[stop]:
            stop += 1
        yield start, stop
        start = stop


def _mark_inactive(timestamps, low_flags):
    """Return (active_timestamps, active_values) boolean masks.

    A low run of >= 3 readings or >= 3 days makes the sensor inactive
    (timestamps and values both dropped); a shorter run is a glitch
    (timestamps kept, values dropped).
    """
    n = len(low_flags)
    active_ts = [True] * n
    active_val = [True] * n
    for start, stop in _low_runs(low_flags):
        length = stop - start
        span = (timestamps[stop - 1] - timestamps[start]
                if length > 1 else 0.0)
        if length >= 3 or span >= 3.0:
            for q in range(start, stop):
                active_ts[q] = False
                active_val[q] = False
        else:
            for q in range(start, stop):
                active_val[q] = False
    return active_ts, active_val


def _find_glitches(log_values, usable):
    """Indices of isolated readings far from both neighbouring medians.

    A reading counts as a glitch when it sits more than 0.45 above
    (or below) the medians of its four predecessors and its four
    successors, or more than 0.7 away from a one-sided neighbourhood
    of at least three readings.
    """
    usable_idx = [i for i in range(len(log_values)) if usable[i]]
    dropped = set()
    for pos, i in enumerate(usable_idx):
        before = [log_values[q]
                  for q in usable_idx[max(0, pos - 4):pos]]
        after = [log_values[q]
                 for q in usable_idx[pos + 1:pos + 5]]
        if before and after:
            if (log_values[i] - median_of(before) > 0.45
                    and log_values[i] - median_of(after) > 0.45):
                dropped.add(i)
            elif (median_of(before) - log_values[i] > 0.45
                    and median_of(after) - log_values[i] > 0.45):
                dropped.add(i)
        elif before and len(before) >= 3 \
                and abs(log_values[i] - median_of(before)) > 0.7:
            dropped.add(i)
        elif after and len(after) >= 3 \
                and abs(log_values[i] - median_of(after)) > 0.7:
            dropped.add(i)
    return dropped


# ---------------------------------------------------------------------------
# Change scan
# ---------------------------------------------------------------------------

def _noise_sigma(active_logs):
    """Robust noise scale from successive differences of active logs."""
    diffs = [abs(active_logs[j + 1] - active_logs[j])
             for j in range(len(active_logs) - 1)]
    if not diffs:
        return 0.0
    return 1.4826 * median_of(diffs) / math.sqrt(2)


def _scan_change_points(active_logs, gate):
    """Candidate splits as [{"jump": d, "index": k}], in scan order.

    At each split the median of the previous 20 readings (kept in a
    sorted rolling window) is compared with the median of the next 5
    readings. The scan runs to count-2 so a tail-only departure is
    still seen; tail candidates need a clearly larger jump to count.
    """
    count = len(active_logs)
    post5 = [median_of(active_logs[j:j + 5])
             for j in range(max(0, count - 4))]
    window = sorted(active_logs[:6])
    found = []
    for k in range(6, count - 1):
        pre = median_of(window)
        if k <= count - 5:
            post = post5[k]
        else:
            post = median_of(active_logs[k:])
        jump = post - pre
        limit = gate if k <= count - 7 else max(gate, 0.15)
        if jump > limit:
            found.append({"jump": jump, "index": k})
        if k + 1 <= count - 2:
            if k >= 20:
                old = active_logs[k - 20]
                del window[bisect.bisect_left(window, old)]
            bisect.insort(window, active_logs[k])
    return found


# ---------------------------------------------------------------------------
# Onset estimation
# ---------------------------------------------------------------------------

def _line_fit_onset(times, logs, smoothed, base_log, peak_log, start):
    """Extrapolate the early-rise line back to baseline; None if unusable.

    The fit uses raw values whose 3-point smoothed medians fall in the
    band 10-40% of the way from baseline to peak, and is accepted
    only when at least 4 band readings span 3 days and the
    extrapolated crossing lies between the series start and the
    start of the rise.
    """
    count = len(times)
    base_lin = 10.0 ** base_log
    peak_lin = 10.0 ** peak_log
    band_lo = base_lin + 0.10 * (peak_lin - base_lin)
    band_hi = base_lin + 0.40 * (peak_lin - base_lin)
    j = start
    while j > 0 and 10.0 ** smoothed[j - 1] >= band_lo:
        j -= 1
    first = j
    last = count - 1
    for j in range(first, count):
        if 10.0 ** smoothed[j] > band_hi:
            last = j
            break
    band_idx = [j for j in range(first, last + 1)
                if band_lo <= 10.0 ** smoothed[j] <= band_hi]
    if len(band_idx) >= 4 \
            and times[band_idx[-1]] - times[band_idx[0]] >= 3:
        xs = [times[j] for j in band_idx]
        ys = [10.0 ** logs[j] for j in band_idx]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        sxx = sum((x - mean_x) ** 2 for x in xs)
        if sxx > 0 and sxy > 0:
            slope = sxy / sxx
            intercept = mean_y - slope * mean_x
            est = (base_lin - intercept) / slope
            if times[0] <= est <= times[first]:
                return est
    return None


def estimate_onset(times, logs, sigma, peak_log, split_index):
    """Onset estimate for a change whose scan split is split_index."""
    count = len(times)
    base_log = median_of(logs[:min(8, count)])
    smoothed3 = [median_of(logs[max(0, j - 1):min(count, j + 2)])
                 for j in range(count)]
    fitted = _line_fit_onset(times, logs, smoothed3, base_log, peak_log,
                             split_index)
    if fitted is not None:
        return fitted
    # Fallback: walk back from the split while the 5-point smoothed
    # median stays above baseline + a noise-aware margin.
    smoothed5 = [median_of(logs[max(0, j - 2):min(count, j + 3)])
                 for j in range(count)]
    cross = base_log + max(0.05, 0.08 * (peak_log - base_log), 2.5 * sigma)
    j = split_index
    while j > 0:
        if smoothed5[j - 1] > cross:
            j -= 1
        elif j >= 2 and smoothed5[j - 2] > cross:
            j -= 2
        else:
            break
    return times[j]


# ---------------------------------------------------------------------------
# Candidate confirmation
# ---------------------------------------------------------------------------

class _ChangeContext:
    """Everything needed to judge one candidate split, in one place.

    The pre level is the scan's median of the previous 20 readings,
    so a scan landing days after a step does not let post-step
    readings into the baseline; the confirmation windows are then
    checked around the estimated onset instead of around the scan
    index.
    """

    def __init__(self, times, logs, sigma, gate):
        self.times = times
        self.logs = logs
        self.count = len(times)
        self.sigma = sigma
        self.gate = gate
        self.early = median_of(logs[:min(10, self.count)])
        self.smooth = [median_of(logs[max(0, j - 1):min(self.count, j + 2)])
                       for j in range(self.count)]

    def _shape(self, split, pre, peak, end):
        """Decide the label and onset for a split, or no_change."""
        times, logs = self.times, self.logs
        count = self.count
        if abs(end - self.early) < self.gate \
                and abs(pre - self.early) > self.gate:
            return ("no_change", None)  # return to an earlier regime
        if peak - pre > self.gate \
                and end - pre < 0.5 * (peak - pre):
            elevated = [j for j in range(split, count)
                        if logs[j] > pre + 0.5 * (peak - pre)]
            if len(elevated) >= 4 \
                    and times[elevated[-1]] - times[elevated[0]] >= 3.0:
                peak_j = max(range(split, count),
                             key=lambda j: self.smooth[j])
                if peak_j > split:  # peak not on the first elevated reading
                    onset = estimate_onset(times, logs, self.sigma, peak,
                                           split)
                    return ("spike_recovery", onset)
            return ("no_change", None)  # brief transient
        if end - pre > self.gate:
            onset = estimate_onset(times, logs, self.sigma, peak, split)
            # Shape from the onset, not from the scan peak: a two-stage
            # rise whose scan lands on the second stage is still a rise.
            first = bisect.bisect_left(times, onset)
            tail = logs[first:]
            third = max(1, len(tail) // 3)
            first_third = median_of(tail[:third])
            last_third = median_of(tail[-third:])
            label = ("sustained_rise" if last_third - first_third > 0.08
                     else "step_stable")
            return (label, onset)
        return ("no_change", None)

    def confirm(self, split):
        """Return (label, onset) for a split, honouring the windows.

        Confirmation needs >= 6 pre readings spanning >= 10 days and
        >= 7 post readings spanning >= 14 days around the onset.
        Rule C (2-5 elevated tail readings within 7 days) and the
        ambiguous band (6 post readings, or post span 7-14 days)
        give insufficient_data.
        """
        times = self.times
        count = self.count
        pre = median_of(self.logs[max(0, split - 20):split])
        peak = max(self.smooth[split:]) if split < count else pre
        end = median_of(self.logs[max(split, count - 8):])
        label, onset = self._shape(split, pre, peak, end)
        if label == "no_change":
            return (label, onset)
        first = bisect.bisect_left(times, onset)
        post_n = count - first
        post_span = times[-1] - times[first] if first < count else 0.0
        if 2 <= post_n <= 5:
            mid = (0.5 * (times[first - 1] + times[first])
                   if first > 0 else times[first])
            if times[-1] - mid < 7:
                return ("insufficient_data", None)
        if post_n == 6 or (7 <= post_span < 14):
            return ("insufficient_data", None)
        if post_n < 7 or post_span < 14:
            return ("insufficient_data", None)
        if first < 6:
            return ("insufficient_data", None)
        s = first - 1
        while s > 0 and times[first - 1] - times[s] < 10:
            s -= 1
        if times[first - 1] - times[s] < 10:
            return ("insufficient_data", None)
        return (label, onset)


# ---------------------------------------------------------------------------
# Series classification
# ---------------------------------------------------------------------------

def classify_series(timestamps, values):
    """Return (label, onset_time) for one timestamp/value series."""
    n = len(timestamps)
    if n < 4 or len(values) != n:
        return "insufficient_data", None
    logs = [math.log10(x) if x > 0 else -12.0 for x in values]
    threshold = detect_floor_level(logs)
    low = [(x < threshold) if threshold is not None else False
           for x in logs]
    active_ts, active_val = _mark_inactive(timestamps, low)
    for i in _find_glitches(logs, active_val):
        active_val[i] = False
    # Rules A / B (glitch timestamps count; values do not).
    active_times = [timestamps[i] for i in range(n) if active_ts[i]]
    if len(active_times) < 15 or active_times[-1] - active_times[0] < 14:
        return "insufficient_data", None
    ta = [timestamps[i] for i in range(n) if active_val[i]]
    ya = [logs[i] for i in range(n) if active_val[i]]
    if len(ta) < 13:
        return "no_change", None
    sigma = _noise_sigma(ya)
    gate = max(0.06, 3.5 * sigma)
    candidates = _scan_change_points(ya, gate)
    if not candidates:
        return "no_change", None
    context = _ChangeContext(ta, ya, sigma, gate)
    # The strongest candidate decides; if it lands in the ambiguous
    # band, an earlier candidate that fully confirms still counts.
    ranked = sorted(candidates, key=lambda c: -c["jump"])
    order = [ranked[0]] + sorted(ranked[1:], key=lambda c: c["index"])
    tried = set()
    for cand in order:
        k = cand["index"]
        if k in tried:
            continue
        tried.add(k)
        result = context.confirm(k)
        if result[0] == "insufficient_data":
            # Only accept this if no earlier candidate confirms.
            earlier = [c["index"] for c in candidates if c["index"] < k]
            for kk in sorted(earlier):
                retry = context.confirm(kk)
                if retry[0] in ("sustained_rise", "step_stable",
                                "spike_recovery"):
                    return retry
            return result
        return result
    return "no_change", None


# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------

def _classify_file(in_path):
    """(label, onset, timestamps) for one .in file; never raises."""
    label, onset, stamps = "insufficient_data", None, None
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        stamps = data["timestamps"]
        label, onset = classify_series(stamps, data["values"])
    except Exception:
        label, onset = "insufficient_data", None
    return label, onset, stamps


def _clamp_onset(label, onset, stamps):
    """Clamp onset into the series range; bad results become no_change."""
    if onset is None:
        return label, None
    try:
        onset = min(max(onset, min(stamps)), max(stamps))
    except Exception:
        return "no_change", None
    if label not in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        label, onset, stamps = _classify_file(
            os.path.join(in_dir, name))
        label, onset = _clamp_onset(label, onset, stamps)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset})
                     + "\n")
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
