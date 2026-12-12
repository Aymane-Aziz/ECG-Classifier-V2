# Week 2 retro

- I built three scikit-learn baselines using RR intervals, beat shape, and wavelet features.
- I learned that the pipeline fits preprocessing on each fold's training data and that grouping prevents the same patient from appearing in both training and validation.
- Adding RR features to morphology and wavelets raised S recall from 5.75% to 20.55% in the grouped feature comparison. That showed me how much beat timing can add.
- I was surprised that Random Forest had the highest DS2 accuracy, while logistic regression had the best macro-F1 and caught far more S beats.
- I want more practice reading reliability diagrams so I can explain when a model's confidence is higher than its observed accuracy.
