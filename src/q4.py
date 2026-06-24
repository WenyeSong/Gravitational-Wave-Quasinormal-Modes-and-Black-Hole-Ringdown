import numpy as np
import emcee
import corner
import matplotlib.pyplot as plt


# --- Model ---

def qnm_model(t, t0, A1, phi1, f1, tau1, A2, phi2, f2, tau2):
    """
    Two-mode QNM ringdown model, valid for t > t0.
    h(t) = sum_alpha A_alpha * cos(2*pi*f_alpha*(t-t0) + phi_alpha) * exp(-(t-t0)/tau_alpha)
    """
    dt = t - t0
    h1 = A1 * np.cos(2 * np.pi * f1 * dt + phi1) * np.exp(-dt / tau1)
    h2 = A2 * np.cos(2 * np.pi * f2 * dt + phi2) * np.exp(-dt / tau2)
    return h1 + h2


# --- Priors ---
# theta = (A1, phi1, f1, tau1, A2, phi2, f2, tau2)

PRIOR_BOUNDS = {
    'A':   (0,       5e-21),   # strain amplitude
    'phi': (0,       2*np.pi), # phase
    'f':   (20,      400),     # Hz, within bandpass filter range
    'tau': (0.001,   0.1),     # damping time in seconds; 0.1 s covers BHs up to ~1000 Msun
}

def log_prior(theta):
    A1, phi1, f1, tau1, A2, phi2, f2, tau2 = theta
    if not (PRIOR_BOUNDS['A'][0]   < A1   < PRIOR_BOUNDS['A'][1]):   return -np.inf
    if not (PRIOR_BOUNDS['phi'][0] < phi1 < PRIOR_BOUNDS['phi'][1]): return -np.inf
    if not (PRIOR_BOUNDS['f'][0]   < f1   < PRIOR_BOUNDS['f'][1]):   return -np.inf
    if not (PRIOR_BOUNDS['tau'][0] < tau1 < PRIOR_BOUNDS['tau'][1]): return -np.inf
    if not (PRIOR_BOUNDS['A'][0]   < A2   < PRIOR_BOUNDS['A'][1]):   return -np.inf
    if not (PRIOR_BOUNDS['phi'][0] < phi2 < PRIOR_BOUNDS['phi'][1]): return -np.inf
    if not (PRIOR_BOUNDS['f'][0]   < f2   < PRIOR_BOUNDS['f'][1]):   return -np.inf
    if not (PRIOR_BOUNDS['tau'][0] < tau2 < PRIOR_BOUNDS['tau'][1]): return -np.inf
    if f1 >= f2:                                                       return -np.inf
    # f*tau must lie within the physically realisable QNM range for a Kerr BH
    # (2,2,0): ratio in [0.67, 7.8] over chi in [0.01, 0.99]
    # (3,3,0): ratio in [1.03, 12.7] over chi in [0.01, 0.99]
    if not (0.5 < f1 * tau1 < 10.0):                                  return -np.inf
    if not (0.8 < f2 * tau2 < 15.0):                                  return -np.inf
    return 0.0


# --- Likelihood (white noise) ---

def log_likelihood(theta, t, d, t0, sigma):
    A1, phi1, f1, tau1, A2, phi2, f2, tau2 = theta
    h = qnm_model(t, t0, A1, phi1, f1, tau1, A2, phi2, f2, tau2)
    return -0.5 * np.sum(((d - h) / sigma) ** 2)


# --- Likelihood (coloured noise) ---

def log_likelihood_colored(theta, t, d, t0, freqs_psd, psd):
    """
    Frequency-domain log-likelihood using the estimated noise PSD.

    Implements the inner product:
      logL = -2/(N fs) * sum_{k>0} |r̃_k|^2 / S_n(f_k)

    where r = d - h is the residual and r̃ = rfft(r).
    This down-weights frequency bands where the noise is loud, giving a
    more reliable parameter estimate than the flat white-noise likelihood.
    """
    A1, phi1, f1, tau1, A2, phi2, f2, tau2 = theta          # unpack the 8 model parameters
    h = qnm_model(t, t0, A1, phi1, f1, tau1, A2, phi2, f2, tau2)  # evaluate the two-mode QNM waveform

    r = d - h                                                # residual: data minus model
    N = len(r)                                               # number of time samples
    fs = 1.0 / (t[1] - t[0])                                # sampling frequency in Hz

    r_fft = np.fft.rfft(r)                                  # one-sided FFT of the residual
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)                  # frequency axis corresponding to each FFT bin

    Sn = np.interp(freqs, freqs_psd, psd, left=np.inf, right=np.inf)  # interpolate Welch PSD onto FFT grid; inf outside band → zero weight

    mask = (freqs > 0) & np.isfinite(Sn) & (Sn > 0)        # keep only positive frequencies with valid PSD values
    logL = -2.0 / (N * fs) * np.sum(np.abs(r_fft[mask]) ** 2 / Sn[mask])  # weighted sum: each bin divided by noise power at that frequency
    return logL


# --- Posteriors ---

def log_posterior(theta, t, d, t0, sigma):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, t, d, t0, sigma)


def log_posterior_colored(theta, t, d, t0, freqs_psd, psd):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_colored(theta, t, d, t0, freqs_psd, psd)


# --- MCMC (white noise) ---

def run_mcmc(t_on, h_on, t0, sigma, nwalkers=32, nsteps=3000, seed=42):
    """Run emcee with white-noise likelihood."""
    mask = t_on > t0
    t_rd, d_rd = t_on[mask], h_on[mask]

    ndim = 8
    rng = np.random.default_rng(seed)

    p0_centre = np.array([
        1e-21, np.pi, 100.0, 0.008,
        5e-22, np.pi, 250.0, 0.004,
    ])
    p0_scale = np.array([
        1e-22, 0.3, 10.0, 0.001,
        1e-22, 0.3, 10.0, 0.001,
    ])
    p0 = p0_centre + p0_scale * rng.standard_normal((nwalkers, ndim))

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_posterior,
        args=(t_rd, d_rd, t0, sigma)
    )
    sampler.run_mcmc(p0, nsteps, progress=True)
    return sampler


# --- MCMC (coloured noise) ---

def run_mcmc_colored(t_on, h_on, t0, freqs_psd, psd, nwalkers=32, nsteps=3000, seed=42):
    """
    Run emcee with frequency-domain coloured-noise likelihood.

    freqs_psd, psd: output of q5.estimate_psd (Welch periodogram).
    Everything else is identical to run_mcmc.
    """
    mask = t_on > t0
    t_rd, d_rd = t_on[mask], h_on[mask]

    ndim = 8
    rng = np.random.default_rng(seed)

    p0_centre = np.array([
        1e-21, np.pi, 100.0, 0.008,
        5e-22, np.pi, 250.0, 0.004,
    ])
    p0_scale = np.array([
        1e-22, 0.3, 10.0, 0.001,
        1e-22, 0.3, 10.0, 0.001,
    ])
    p0 = p0_centre + p0_scale * rng.standard_normal((nwalkers, ndim))

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_posterior_colored,
        args=(t_rd, d_rd, t0, freqs_psd, psd)
    )
    sampler.run_mcmc(p0, nsteps, progress=True)
    return sampler


# --- Checkpoint ---

def save_samples(flat_samples, path='q4_samples.npy'):
    np.save(path, flat_samples)
    print(f'Saved {len(flat_samples)} samples to {path}')

def load_samples(path='q4_samples.npy'):
    samples = np.load(path)
    print(f'Loaded {len(samples)} samples from {path}')
    return samples


# --- Plotting ---

PARAM_LABELS = [
    r'$A_1$', r'$\phi_1$', r'$f_1$ (Hz)', r'$\tau_1$ (s)',
    r'$A_2$', r'$\phi_2$', r'$f_2$ (Hz)', r'$\tau_2$ (s)',
]

def plot_posteriors(sampler, burnin=500, thin=10, save_path=None):
    """Corner plot for frequency and damping time parameters only."""
    flat = sampler.get_chain(discard=burnin, thin=thin, flat=True)

    # indices: f1=2, tau1=3, f2=6, tau2=7
    subset = flat[:, [2, 3, 6, 7]]
    labels = [r'$f_1$ (Hz)', r'$\tau_1$ (s)', r'$f_2$ (Hz)', r'$\tau_2$ (s)']

    fig = corner.corner(subset, labels=labels, show_titles=True, title_fmt='.4f')
    if save_path:
        plt.savefig(save_path)
    plt.show()
    return flat
