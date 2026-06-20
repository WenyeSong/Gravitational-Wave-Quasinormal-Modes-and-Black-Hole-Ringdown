import numpy as np
import matplotlib.pyplot as plt
import qnm


def compute_qnm_frequencies(chi):
    """
    Compute dimensionless QNM frequencies for (2,2,0) and (3,3,0) modes.

    Returns omega_220, omega_330 as complex arrays over chi.
    """
    mode_220 = qnm.modes_cache(s=-2, l=2, m=2, n=0)  # s= -2 means gravitational field
    mode_330 = qnm.modes_cache(s=-2, l=3, m=3, n=0)

    omega_220 = np.array([mode_220(a=c)[0] for c in chi])
    omega_330 = np.array([mode_330(a=c)[0] for c in chi])

    return omega_220, omega_330


def plot_qnm_frequencies(chi, omega_220, omega_330, save_path=None):
    """
    Plot real and imaginary parts of dimensionless QNM frequencies vs spin chi.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(chi, omega_220.real, label=r'$(2,2,0)$')
    axes[0].plot(chi, omega_330.real, label=r'$(3,3,0)$')
    axes[0].set_xlabel(r'Spin $\chi$')
    axes[0].set_ylabel(r'$\mathrm{Re}(\hat{\omega})$')
    axes[0].set_title('Oscillation frequency (dimensionless)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(chi, omega_220.imag, label=r'$(2,2,0)$')
    axes[1].plot(chi, omega_330.imag, label=r'$(3,3,0)$')
    axes[1].set_xlabel(r'Spin $\chi$')
    axes[1].set_ylabel(r'$\mathrm{Im}(\hat{\omega})$')
    axes[1].set_title('Decay rate (dimensionless)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
