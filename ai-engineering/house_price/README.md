# 02 House Price Prediction

Run from ai-engineering with `python -m uvicorn main:app` after installing requirements. Open /house-price. Data is a seeded synthetic housing market with area, rooms, age and three neighborhoods. A fit-on-training pipeline handles missing ages and encodes neighborhood. Three models are compared on an unseen 20% split. Never use these synthetic estimates as market valuations.

Exercise: Compare holdout MAE and R² for the three models. Change neighborhood with the other form fields fixed and explain the effect. Stretch: Replace the synthetic data with Ames Housing and compare the impact of skew and outliers.
