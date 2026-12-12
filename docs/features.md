# ECG features

| Feature | Group | Formula | Which beats it reads | Why it might help |
| --- | --- | --- | --- | --- |
| `rr_pre` | RR timing | `(current annotation sample index − previous annotation sample index) / sampling_rate_hz` in seconds | Current beat and immediately previous beat in the same recording | A short interval can help identify a beat that arrived early. |
| `rr_post` | RR timing | `(next annotation sample index − current annotation sample index) / sampling_rate_hz` in seconds | Current beat and next beat in the same recording (one-beat lookahead) | The interval after the beat can help describe how the rhythm changes. |
| `rr_pre_over_post` | RR timing | `rr_pre / rr_post` | Previous, current, and next beats in the same recording (one-beat lookahead) | Compares the timing before and after the beat relative to each other. |
| `local_avg_rr` | RR timing | Mean of up to 10 intervals that ended before the current beat, in seconds | Earlier beats in the same recording (past only) | Estimates the recent rhythm for comparison with the current beat. |
| `rr_pre_over_local_avg` | RR timing | `rr_pre / local_avg_rr` | Current beat and earlier beats in the same recording (past only) | Shows how early or late the current beat arrived relative to recent rhythm. |
| `rr_post_over_local_avg` | RR timing | `rr_post / local_avg_rr` | Earlier beats, the current beat, and the next beat in the same recording (one-beat lookahead) | Shows how the following gap compares with recent rhythm. |

The MIT-BIH recordings used here are sampled at 360 Hz. We checked the archived indices against the raw beat annotations for all 44 included recordings. Segmentation dropped 28 beats at recording edges and zero between retained beats. The first retained beat in each recording has `NaN` for `rr_pre`, the last has `NaN` for `rr_post`, and the ratio is `NaN` at both edges.

The local average starts at the third retained beat, when the gap between the first two beats is available. Each ratio is `NaN` if either input is missing. The rolling average uses only past beats, so it is available without calculating statistics across the whole recording.
