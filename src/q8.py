import numpy as np
import matplotlib.pyplot as plt
import qnm

# 1 solar mass in seconds (G=c=1 natural units)
M_SUN_S = 4.9257e-6


def build_qnm_interpolators(chi_grid):
    """
    Pre-compute Re(omega_hat) and the ratio f*tau = Re/(-2pi*Im)
    on a fine chi grid for both modes.
    Returns dicts with arrays for (2,2,0) and (3,3,0).
    """
    mode_220 = qnm.modes_cache(s=-2, l=2, m=2, n=0)
    mode_330 = qnm.modes_cache(s=-2, l=3, m=3, n=0)

    omega_220 = np.array([mode_220(a=c)[0] for c in chi_grid])
    omega_330 = np.array([mode_330(a=c)[0] for c in chi_grid])

    # f*tau = Re(omega_hat) / (2*pi * |Im(omega_hat)|)
    ratio_220 = omega_220.real / (2 * np.pi * np.abs(omega_220.imag))
    ratio_330 = omega_330.real / (2 * np.pi * np.abs(omega_330.imag))

    return {
        '220': {'re': omega_220.real, 'ratio': ratio_220},
        '330': {'re': omega_330.real, 'ratio': ratio_330},
    }


def invert_to_M_chi(f_samples, tau_samples, mode_key, interp, chi_grid):
    """
    Convert posterior (f, tau) samples to (M, chi) in solar masses.

    For each sample:
      1. chi is found by inverting f*tau = Re(omega_hat) / (2pi * |Im(omega_hat)|)
      2. M = Re(omega_hat(chi)) / (2*pi*f)  [seconds], then converted to solar masses

    Samples outside the valid f*tau range are discarded (they correspond to
    unphysical regions where np.interp would silently clip to the boundary).
    """
    ratio_grid = interp[mode_key]['ratio']
    re_grid    = interp[mode_key]['re']

    ftu = f_samples * tau_samples
    r_min, r_max = ratio_grid[0], ratio_grid[-1]

    valid = (ftu >= r_min) & (ftu <= r_max)
    print(f'[{mode_key}] f·τ in posterior: [{ftu.min():.3f}, {ftu.max():.3f}]')
    print(f'[{mode_key}] valid QNM range:   [{r_min:.3f}, {r_max:.3f}]')
    print(f'[{mode_key}] valid samples: {valid.sum()}/{len(valid)} ({100*valid.mean():.1f}%)')

    f_v   = f_samples[valid]
    ftu_v = ftu[valid]

    chi_out   = np.interp(ftu_v, ratio_grid, chi_grid)
    re_at_chi = np.interp(chi_out, chi_grid, re_grid)
    M_s       = re_at_chi / (2 * np.pi * f_v)
    M_out     = M_s / M_SUN_S

    return M_out, chi_out


def _consistency_sigma(v1, v2):
    """Return |median1 - median2| / sqrt(std1^2 + std2^2)."""
    return abs(np.median(v1) - np.median(v2)) / np.hypot(np.std(v1), np.std(v2))


def _add_bands(ax, values, color, label):
    """Plot histogram with median line and ±1σ shaded band."""
    mu, sig = np.median(values), np.std(values)
    ax.hist(values, bins=50, alpha=0.5, density=True, color=color, label=label)
    ax.axvline(mu, color=color, lw=1.8, linestyle='--')
    ax.axvspan(mu - sig, mu + sig, alpha=0.12, color=color)


def plot_consistency(M1, chi1, M2, chi2, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    _add_bands(axes[0], M1, 'steelblue', 'Mode 1 (2,2,0)')
    _add_bands(axes[0], M2, 'darkorange', 'Mode 2 (3,3,0)')
    n_M = _consistency_sigma(M1, M2)
    axes[0].set_xlabel(r'Mass $M\ (M_\odot)$')
    axes[0].set_ylabel('Probability density')
    axes[0].set_title(f'Remnant mass  —  consistent at {n_M:.2f}$\sigma$')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    _add_bands(axes[1], chi1, 'steelblue', 'Mode 1 (2,2,0)')
    _add_bands(axes[1], chi2, 'darkorange', 'Mode 2 (3,3,0)')
    n_chi = _consistency_sigma(chi1, chi2)
    axes[1].set_xlabel(r'Spin $\chi$')
    axes[1].set_ylabel('Probability density')
    axes[1].set_title(f'Remnant spin  —  consistent at {n_chi:.2f}$\sigma$')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

    print(f'Mode 1 (2,2,0):  M = {np.median(M1):.1f} +/- {np.std(M1):.1f} Msun,  chi = {np.median(chi1):.3f} +/- {np.std(chi1):.3f}')
    print(f'Mode 2 (3,3,0):  M = {np.median(M2):.1f} +/- {np.std(M2):.1f} Msun,  chi = {np.median(chi2):.3f} +/- {np.std(chi2):.3f}')
    print(f'Consistency:  mass {n_M:.2f}σ,  spin {n_chi:.2f}σ')
