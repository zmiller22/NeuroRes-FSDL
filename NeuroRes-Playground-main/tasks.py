"""Task definitions and evaluation metrics for reservoir computing experiments."""

import numpy as np



def narma_func(us,
               y_init,
               alpha=0.3,
               beta=0.05,
               gamma=1.5,
               delta=0.1,
               mu=0.25,
               kappa=0.25,
               rnd=np.random.default_rng(42)):
    """Generate NARMA10 target sequence from input sequence *us*.

    Parameters
    ----------
    us : numpy.ndarray
        Input sequence, shape ``(T, 1)``.
    y_init : numpy.ndarray
        Initial 10 outputs, shape ``(10, ...)``.
    alpha, beta, gamma, delta, mu, kappa : float
        NARMA10 coefficients.

    Returns
    -------
    ys : numpy.ndarray
        Target sequence, same shape as *us*.

    TODO: Add usage example
    """
    assert us.shape[0] > 10
    assert y_init.shape[0] == 10
    assert y_init.shape[1:] == us.shape[1:]

    vs = mu * us + kappa
    ys = np.zeros_like(vs)

    ys[:10] = y_init
    for idx in range(10, ys.shape[0]):
        ys[idx] += alpha * ys[idx - 1]
        ys[idx] += beta * ys[idx - 1] * np.sum(ys[idx - 10 : idx], axis=0)
        ys[idx] += gamma * vs[idx - 10] * vs[idx - 1]
        ys[idx] += delta

    return ys


def calc_nrmse(y, yhat):
    """Normalized Root Mean Square Error per output dimension.

    Parameters
    ----------
    y : numpy.ndarray
        Ground truth, shape ``(T, D)``.
    yhat : numpy.ndarray
        Predictions, shape ``(T, D)``.

    Returns
    -------
    nrmse : numpy.ndarray
        NRMSE per output, shape ``(D,)``.
    """
    mse = y - yhat
    mse = (mse * mse).mean(axis=0)
    var = y.var(axis=0)
    return (mse / var) ** 0.5
