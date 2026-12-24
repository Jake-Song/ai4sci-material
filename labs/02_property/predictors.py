"""Supervised regression baselines for the energy pilot."""
import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


def supervised(train: list[dict], labels: list[float], queries: list[dict], seed: int) -> dict:
    if len(train) < 2 or len(labels) != len(train):
        raise ValueError("RF and GP need at least two labeled training structures")
    encoder = DictVectorizer(sparse=False)
    x = encoder.fit_transform(train)
    test = encoder.transform(queries)
    forest = RandomForestRegressor(n_estimators=512, random_state=seed, n_jobs=1)
    rf = forest.fit(x, labels).predict(test)

    # Use train-only normalization and a fixed kernel to avoid tuning on validation labels.
    scale = StandardScaler().fit(x)
    length = math.sqrt(max(1, np.count_nonzero(scale.var_)))
    kernel = Matern(length_scale=length, nu=2.5) + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None)
    mean = gp.fit(scale.transform(x), labels).predict(scale.transform(test))
    return {"rf": rf.tolist(), "gp": mean.tolist()}
