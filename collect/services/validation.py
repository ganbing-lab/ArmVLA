"""Episode-wide checks on a shared monotonic timeline."""
from ..timestamps import coverage


def inspect_streams(joints, streams, elapsed, fps, policy, cameras=None):
    failures = []
    report = {'duration_sec': elapsed, 'streams': {}}
    limit = policy.get('max_gap_sec', 0.25)
    ratio = policy.get('min_overlap_ratio', 0.85)
    all_streams = {'joints': joints, **streams}
    for name, times in all_streams.items():
        report['streams'][name] = {'count': len(times)}
        if len(times) < 2:
            failures.append(f'{name} 样本不足')
            continue
        span = times[-1] - times[0]
        gaps = [b - a for a, b in zip(times, times[1:])]
        rate = (len(times) - 1) / span if span > 0 else 0
        tail = elapsed - times[-1]
        stats = report['streams'][name] = dict(
            count=len(times), start_sec=times[0], span_sec=span,
            max_gap_sec=max(gaps), end_lag_sec=tail, mean_hz=rate)
        if min(gaps) <= 0 or times[0] < 0 or max(times[0], max(gaps), abs(tail)) > limit:
            failures.append(f'{name} 时间戳中断或过期')
        if name != 'joints':
            nominal = (cameras or {}).get(name, {}).get('fps', fps)
            stats['nominal_hz'] = nominal
            if rate < nominal * policy.get('min_fps_ratio', 0.8):
                failures.append(f'{name} 平均帧率不足')
            matched, total, fraction = coverage(times, joints, tolerance=1.5 / nominal)
            stats['coverage'] = fraction
            if fraction < 0.95:
                failures.append(f'{name} {matched}/{total} 帧（{fraction:.1%}）')
    if all(all_streams.values()):
        start = max(t[0] for t in all_streams.values())
        end = min(t[-1] for t in all_streams.values())
        report['common_range_sec'] = [start, end]
        report['common_span_sec'] = max(0, end - start)
        if end <= start or end - start + 1 / fps < ratio * elapsed:
            failures.append('共同有效时长不足')
    report['errors'] = failures
    return report
