import numpy as np

from regression_lab import build_lab

rng = np.random.default_rng(29)
area = rng.uniform(500, 3600, 700)
rooms = rng.integers(1, 7, 700)
age = rng.integers(0, 101, 700)
neighborhoods = ('Central', 'Suburban', 'Outer')
zone = rng.integers(0, 3, 700)
prices = 75000 + 117 * area + 10500 * rooms - 900 * age + np.array([72000, 31000, 0])[zone] + rng.normal(0, 23000, 700)
data = np.empty((700, 4), dtype=object)
data[:, 0], data[:, 1], data[:, 2], data[:, 3] = area, rooms, age, np.array(neighborhoods)[zone]
data[rng.choice(700, 24, replace=False), 2] = np.nan
router = build_lab(
    'house-price', 'House Price Prediction',
    ['Floor area (sq ft)', 'Rooms', 'Property age (years)', 'Neighborhood'],
    [(500, 3600), (1, 6), (0, 100)], data, prices, [1600, 3, 20], 'synthetic USD', neighborhoods,
)
