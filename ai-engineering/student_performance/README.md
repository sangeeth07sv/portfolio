# 01 Student Performance Predictor

Run from ai-engineering with `python -m uvicorn main:app` after installing requirements. Open /student-performance. Training data is seeded synthetic data, not student records. The API compares linear regression, random forest and gradient boosting on an unseen 20% split. The displayed error band is a descriptive holdout statistic, not a calibrated prediction interval.

Exercise: Remove attendance from the feature matrix, rebuild the app and compare holdout MAE. Stretch: Generate a second population with a different attendance relationship and quantify the performance change.
