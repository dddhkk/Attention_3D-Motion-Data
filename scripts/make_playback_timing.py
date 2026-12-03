"""Display-only time remapping; coordinates and source timestamps stay unchanged."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build_timing(points, provenance, time_s):
    dt = np.diff(time_s)
    # RMS joint displacement is one scalar for the whole pose, so all joints
    # share a clock. Never independently retime limbs or change measured frames.
    step = np.sqrt(np.mean(np.sum(np.diff(points, axis=0)**2, axis=2), axis=1))
    velocity = step / dt
    accepted = (provenance[:-1] == 0) & (provenance[1:] == 0)
    rate = np.ones(len(dt), np.float64)
    internal = (provenance == 1) | (provenance == 2)
    bounds = np.diff(np.r_[False, internal, False].astype(int))
    records = []
    radius = max(1, round(1 / np.median(dt)))
    for lo, hi in zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1)):
        left, right = max(0, lo-1), min(len(dt), hi)
        indices = np.r_[np.arange(max(0, left-radius), left),
                        np.arange(right, min(len(dt), right+radius))]
        nearby = velocity[indices[accepted[indices]]]
        nearby = nearby[np.isfinite(nearby)]
        if not len(nearby):
            continue
        target = float(np.median(nearby))
        before = float(np.sum(step[left:right]) / np.sum(dt[left:right]))
        # 24x cap avoids an arbitrarily large multiplier on almost static gaps.
        # A static pose cannot acquire real motion just by advancing its clock.
        # Match interval speeds rather than multiplying the entire gap uniformly:
        # smoothing at the ends may already move quickly and must not be sped up.
        interval_rate = np.clip(target / np.maximum(velocity[left:right], 1e-6), 1, 24)
        rate[left:right] = interval_rate
        duration=float(np.sum(dt[left:right]/interval_rate))
        multiplier=float(np.sum(dt[left:right])/duration)
        records.append(dict(start_frame=int(lo), stop_frame_exclusive=int(hi),
                            source_seconds=float(np.sum(dt[left:right])),
                            display_seconds=duration,
                            local_target_speed=target, original_speed=before,
                            display_speed=before*multiplier, multiplier=multiplier,
                            peak_source_rate=float(interval_rate.max())))
    display = np.r_[0., np.cumsum(dt/rate)]
    return display, np.r_[rate, 1.], records


def main():
    out = ROOT/'results'
    d = dict(np.load(out/'motion_continuous.npz'))
    timeline, rate, gaps = build_timing(d['points'], d['provenance'], d['time_s'])
    assert np.all(np.diff(timeline) > 0)
    with (out/'playback_timing.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'source_time_s', 'display_time_s', 'source_rate'])
        w.writerows(zip(range(len(timeline)), d['time_s'], timeline, rate))
    np.savez_compressed(out/'playback_timing.npz', display_time_s=timeline,
                        source_time_s=d['time_s'], source_rate=rate)
    info = dict(display_only=True, source_last_time_s=float(d['time_s'][-1]),
                display_last_time_s=float(timeline[-1]), max_rate=24,
                method='Each slow interval inside an internal gap traverses its existing pose path at the neighboring accepted RMS joint speed, capped at 24x source rate. Already-fast intervals, accepted-to-accepted intervals and outro remain 1x. No new choreography is inferred.',
                gaps=gaps)
    (out/'playback_timing_validation.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in info.items() if k!='gaps'}, indent=2))


if __name__ == '__main__':
    main()
