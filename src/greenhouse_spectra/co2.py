import numpy as np
import pandas as pd


def load_hitran(path):
    """Load HITRAN lines: nu (cm^-1), sw (cm/molecule), gamma_air (cm^-1/atm)."""
    df = pd.read_csv(path)
    if {'nu', 'sw', 'gamma_air'}.issubset(df.columns):
        df = df[['nu', 'sw', 'gamma_air']]
    else:
        df = df.iloc[:, :3]
        df.columns = ['nu', 'sw', 'gamma_air']
    return df.sort_values('nu').reset_index(drop=True)


def lorentzian_cross_section(wn, nu_i, S_i, gamma_i, cutoff=None, chunk=200):
    """Sum of Lorentzians, eqn (15.4). wn in cm^-1, returns sigma in cm^2.

    cutoff: if given (cm^-1), each line is set to zero further than this from its
    centre. Real far wings are sub-Lorentzian; 25 cm^-1 is the usual line-by-line choice.
    """
    wn = np.asarray(wn, dtype=float)
    sig = np.zeros_like(wn)
    for j in range(0, len(nu_i), chunk):
        n = nu_i[j:j + chunk, None]
        S = S_i[j:j + chunk, None]
        g = gamma_i[j:j + chunk, None]
        d = wn[None, :] - n
        prof = S / np.pi * g / (g**2 + d**2)
        if cutoff is not None:
            prof = np.where(np.abs(d) <= cutoff, prof, 0.0)
        sig += prof.sum(axis=0)
    return sig


def fit_effective_cross_section(wn, sig, fit_range=(600.0, 735.0), bin_width=5.0):
    """Fit ln(sigma) = ln(sigma0) - |wn - nu0| / delta to bin-averaged sigma.

    Following Wilson & Gea-Banacloche: sigma is averaged in bins of bin_width (cm^-1)
    between fit_range, then fitted by least squares in ln(sigma) with sigma0, delta and
    the centre nu0 all free. Returns a dict with the parameters, their 1-sigma errors,
    the bin centres/means and the rms scatter of the bins about the fit (in dex).
    """
    from scipy.optimize import curve_fit

    edges = np.arange(fit_range[0], fit_range[1] + bin_width, bin_width)
    centres = 0.5 * (edges[1:] + edges[:-1])
    means = np.array([sig[(wn >= lo) & (wn < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])

    model = lambda x, ln_s0, r, x0: ln_s0 - r * np.abs(x - x0)
    p, cov = curve_fit(model, centres, np.log(means), p0=[np.log(means.max()), 0.08, 667.5])
    err = np.sqrt(np.diag(cov))
    resid = np.log(means) - model(centres, *p)
    return dict(sigma0=np.exp(p[0]), sigma0_err=np.exp(p[0]) * err[0],
                r=p[1], r_err=err[1], delta=1 / p[1], nu0=p[2], nu0_err=err[2],
                centres=centres, means=means, rms_dex=np.sqrt(np.mean(resid**2)) / np.log(10))


def effective_cross_section(wn, sigma0, delta, nu0=667.5):
    """Single effective cross-section (yellow line in Fig. 15.1), cm^2."""
    return sigma0 * np.exp(-np.abs(wn - nu0) / delta)