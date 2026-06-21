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
    'tau': (0.001,   1.0),     # damping time in seconds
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
    return 0.0


# --- Likelihood ---

def log_likelihood(theta, t, d, t0, sigma):
    A1, phi1, f1, tau1, A2, phi2, f2, tau2 = theta
    h = qnm_model(t, t0, A1, phi1, f1, tau1, A2, phi2, f2, tau2)
    return -0.5 * np.sum(((d - h) / sigma) ** 2)


# --- Posterior ---

def log_posterior(theta, t, d, t0, sigma):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, t, d, t0, sigma)


# --- MCMC ---

def run_mcmc(t_on, h_on, t0, sigma, nwalkers=32, nsteps=3000, seed=42):
    """
    Run emcee on on-source data with t > t0.
    Returns the sampler after the run.
    """
    # Only use data after ringdown start
    mask = t_on > t0
    t_rd = t_on[mask]
    d_rd = h_on[mask]

    ndim = 8
    rng = np.random.default_rng(seed)

    # Initial positions: mode 1 (low freq) < mode 2 (high freq)
    p0_centre = np.array([
        1e-21, np.pi, 100.0, 0.03,   # mode 1: lower frequency
        5e-22, np.pi, 250.0, 0.01,   # mode 2: higher frequency
    ])
    p0_scale = np.array([
        1e-22, 0.3, 10.0, 0.005,
        1e-22, 0.3, 10.0, 0.005,
    ])
    p0 = p0_centre + p0_scale * rng.standard_normal((nwalkers, ndim))

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_posterior,
        args=(t_rd, d_rd, t0, sigma)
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
