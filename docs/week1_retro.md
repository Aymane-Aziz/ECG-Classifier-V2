# Week 1 retro

- Most of this week was data engineering. I built a loader for the raw MIT-BIH ECG recordings and their beat annotations.
- I built an inventory to check what was in each recording. Two records lacked the MLII lead, so I learned to check the channel name before extracting a signal.
- I used the published MIT-BIH split to reserve DS2 for testing and held out four whole records from DS1 for validation.
- The most important part for me was the leakage experiment. The same Random Forest scored 0.684 macro-F1 when I split beats at random and 0.302 when I held out whole patients.
- That result showed me how a model can benefit from seeing similar beats from the same patient during training. Even with 90.09% accuracy on held-out patients, it missed every F beat.
