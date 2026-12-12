# ECG features

| Feature | Group | Formula | Which beats it reads | Why it might help |
| --- | --- | --- | --- | --- |
| `rr_pre` | RR timing | `(current annotation sample index − previous annotation sample index) / sampling_rate_hz` in seconds | Current beat and immediately previous beat in the same recording | A short interval can help identify a beat that arrived early. |
| `rr_post` | RR timing | `(next annotation sample index − current annotation sample index) / sampling_rate_hz` in seconds | Current beat and next beat in the same recording (one-beat lookahead) | The interval after the beat can help describe how the rhythm changes. |
| `rr_pre_over_post` | RR timing | `rr_pre / rr_post` | Previous, current, and next beats in the same recording (one-beat lookahead) | Compares the timing before and after the beat relative to each other. |

The MIT-BIH recordings used here are sampled at 360 Hz. We checked the archived indices against the raw beat annotations for all 44 included recordings. Segmentation dropped 28 beats at recording edges and zero between retained beats. The first retained beat in each recording has `NaN` for `rr_pre`, the last has `NaN` for `rr_post`, and the ratio is `NaN` at both edges.
