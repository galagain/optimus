"""Check that the viewer accounts for every scan it receives.

    python3 tools/validate_stream.py [seconds, default 30] [url, default http://localhost:8090]

Polls /api/state once a second and, for the first robot, verifies that the
scans received equal those processed, still pending, set aside as too late, or
counted as errors.
"""
import json
import sys
import time
import urllib.request

duration = int(sys.argv[1]) if len(sys.argv) > 1 else 30
url = sys.argv[2] if len(sys.argv) > 2 else 'http://localhost:8090'
COUNTERS = ('received_scans', 'processed_scans', 'received_points', 'processed_points', 'tf_errors',
            'processing_errors', 'reset_scans', 'held_scans', 'late_scans', 'invalid_points')
samples = []
for second in range(duration+1):
    start = time.monotonic()
    robot = json.load(urllib.request.urlopen(url+'/api/state', timeout=5))['robots'][0]
    samples.append(dict(t=start, **robot['detection']))
    if second % 5 == 0:
        print(second, {key: robot['detection'].get(key) for key in COUNTERS+('pending_scans', 'input_hz', 'latency_ms')},
              robot['error'], flush=True)
    time.sleep(max(0, 1-(time.monotonic()-start)))
first, last = samples[0], samples[-1]
summary = dict(duration_s=last['t']-first['t'])
for key in COUNTERS:
    summary[key] = last[key]-first[key]
summary['received_hz'] = summary['received_scans']/summary['duration_s']
summary['processed_hz'] = summary['processed_scans']/summary['duration_s']
summary['accounting_ok'] = (summary['received_scans']+first['pending_scans'] == summary['processed_scans']
                            + last['pending_scans']+summary['tf_errors']+summary['processing_errors']
                            + summary['reset_scans']+summary['held_scans']+summary['late_scans'])
print('SUMMARY', json.dumps(summary), flush=True)
