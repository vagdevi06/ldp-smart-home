"""
Data Preprocessor
==================
Handles normalization and feature extraction
for the LDP Smart Home framework.
"""

import numpy as np
import pandas as pd


class Preprocessor:

    def __init__(self):
        self.fit_params = {}

    def fit_normalize(self, values, name):
        """Fit min-max normalization to [-1, 1] and transform."""
        values = np.asarray(values, dtype=float)
        vmin, vmax = values.min(), values.max()
        self.fit_params[name] = (vmin, vmax)
        normalized = self._scale(values, vmin, vmax)
        return normalized, vmin, vmax

    def denormalize(self, values, name):
        """Invert normalization back to original scale."""
        vmin, vmax = self.fit_params[name]
        return (np.asarray(values) + 1) / 2 * (vmax - vmin) + vmin

    @staticmethod
    def _scale(values, vmin, vmax):
        if vmax == vmin:
            return np.zeros_like(values)
        return 2 * (values - vmin) / (vmax - vmin) - 1

    def extract_binary(self, binary_df, sensor):
        """Extract binary values for a specific sensor."""
        return binary_df[binary_df["sensor"] == sensor]["value"].values.astype(int)

    def extract_continuous(self, continuous_df, sensor):
        """Extract continuous readings for a specific sensor."""
        return continuous_df[continuous_df["sensor"] == sensor]["value"].values.astype(float)

    def extract_activities(self, events_df):
        """Extract activity label sequence."""
        return events_df["activity"].values
