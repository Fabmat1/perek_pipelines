"""Worker pool and small numerical helpers."""
import atexit
import os
from multiprocessing import Pool, cpu_count

import numpy as np
from astropy.stats import mad_std

#: speed of light, km/s
C_KMS = 299792.458

_NCPU = max(1, int(os.environ.get("PEREK_NCPU") or cpu_count()))
_POOL = None


def set_ncpu(n):
    """Set the number of worker processes."""
    global _NCPU
    if max(1, int(n)) != _NCPU:
        close_pool()
    _NCPU = max(1, int(n))
    return _NCPU


def get_ncpu():
    return _NCPU


@atexit.register
def close_pool():
    global _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL.join()
    _POOL = None


def parallel_map(func, tasks):
    """`[func(t) for t in tasks]` on all workers. The pool is kept, since
    starting it takes longer than most of the work."""
    global _POOL
    if _NCPU == 1:
        return [func(t) for t in tasks]
    if _POOL is None:
        _POOL = Pool(_NCPU)
    return _POOL.map(func, tasks, chunksize=1)


def polyfit_reject(x, y, deg=1, thres=2, nit=3):
    x = np.array(x)
    y = np.array(y)

    for i in range(nit+1):
        if i == 0:
            xfit = x
            yfit = y
        else:
            if np.sum(mask) >= deg + 1:
                xfit = x[mask]
                yfit = y[mask]
            else:
                return coef
        coef = np.polyfit(xfit, yfit, deg)

        poly1d_fn = np.poly1d(coef)
        ydiff = np.abs(poly1d_fn(x) - y)
        ystd = mad_std(ydiff)
        mask = ydiff < ystd * thres

    return coef
