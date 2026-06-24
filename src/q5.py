import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch


def estimate_psd(t_off, h_off, nperseg=4096): 
    """
    Estimate the PSD from off-source data using a Welch periodogram.

    nperseg: number of samples per segment (4096 = 1 s segments at 4096 Hz).
    Returns frequencies (Hz) and PSD (Hz^-1).
    """
    fs = 1.0 / (t_off[1] - t_off[0])  # sampling freq, delta t = t_off[1] - t_off[0]
    freqs, psd = welch(h_off, fs=fs, nperseg=nperseg, window='hann', noverlap=nperseg//2)
    return freqs, psd


def load_reference_psd(path='psd.dat'):
    f_ref, psd_ref = np.loadtxt(path, unpack=True)
    return f_ref, psd_ref


def plot_psd(freqs, psd, f_ref, psd_ref, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.loglog(freqs[1:], psd[1:], label='Welch estimate (off-source)', alpha=0.8)
    ax.loglog(f_ref, psd_ref, label='Reference PSD (psd.dat)', alpha=0.8)

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel(r'$S_n(f)$ (Hz$^{-1}$)')
    ax.set_title('Power Spectral Density')
    ax.set_xlim(20, 400)
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
