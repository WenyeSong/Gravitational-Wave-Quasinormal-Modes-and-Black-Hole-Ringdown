import numpy as np


def estimate_sigma(h_off):
    """
    Estimate white-noise standard deviation from off-source strain data.

    Under the white-noise assumption the samples are i.i.d. Gaussian with
    zero mean and variance sigma^2, so the sample standard deviation is an
    unbiased estimator of sigma.
    """
    return np.std(h_off, ddof=1)
