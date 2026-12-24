"""Keep every order consistent with the grating equation."""
import numpy as np

C_KMS = 299792.458

#: order numbers an echelle can reach; the OES runs m = 40-93
M_MIN, M_MAX = 10.0, 300.0

#: how close K/lambda must land to an integer to place an order
M_TOLERANCE = 0.25

#: fewest orders the invariant can be measured from
MIN_FOR_INVARIANT = 4


def invariant(centre_wavelengths):
    """The echelle invariant `K = m*lambda`, from the order spacing alone."""
    lam = np.sort(np.asarray(centre_wavelengths, float))
    if lam.size < MIN_FOR_INVARIANT:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        m_local = lam[1:] / np.diff(lam)
    good = np.isfinite(m_local) & (m_local > M_MIN) & (m_local < M_MAX)
    if good.sum() < 3:
        return np.nan
    return float(np.median(m_local[good] * lam[:-1][good]))


def order_numbers(centre_wavelengths, valid=None, tol=M_TOLERANCE):
    """Physical order numbers, from the assignment that makes m*lambda flat."""
    wc = np.asarray(centre_wavelengths, float)
    out = np.full(wc.shape, np.nan)

    usable = np.isfinite(wc) & (wc > 0)
    sets_scale = usable
    if valid is not None:
        sets_scale = usable & np.asarray(valid, bool)
        if sets_scale.sum() < MIN_FOR_INVARIANT:
            sets_scale = usable

    K = invariant(wc[sets_scale])
    if not np.isfinite(K):
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        m = K / np.where(usable, wc, np.nan)
    placed = np.isfinite(m) & (np.abs(m - np.round(m)) <= tol) \
        & (np.round(m) >= 1)
    out[placed] = np.round(m[placed])
    return out


