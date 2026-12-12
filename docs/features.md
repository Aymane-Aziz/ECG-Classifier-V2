# ECG features

| Feature | Group | Formula | Which beats it reads | Why it might help |
| --- | --- | --- | --- | --- |
| `rr_pre` | RR timing | `(current annotation sample index − previous annotation sample index) / sampling_rate_hz` in seconds | Current beat and immediately previous beat in the same recording | A short interval can help identify a beat that arrived early. |

The MIT-BIH recordings used here are sampled at 360 Hz. The first beat in each recording has no previous beat, so its `rr_pre` is `NaN`.
