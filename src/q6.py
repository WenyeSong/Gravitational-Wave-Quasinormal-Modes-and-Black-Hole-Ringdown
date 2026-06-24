import numpy as np
import matplotlib.pyplot as plt


def compute_acf(psd, fs):
    """
    Compute the noise autocorrelation function from a one-sided PSD.

    Uses the Wiener-Khinchin theorem: C(tau) = IFFT(S_n(f)).
    irfft converts the one-sided PSD back to a real time-domain sequence.
    Multiplying by fs gives correct units: C(0) = sigma^2.

    Returns tau (s) and C(tau).
    """
    C = np.fft.irfft(psd) * fs / 2
    tau = np.arange(len(C)) / fs
    return tau, C


def plot_acf(tau, C, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(tau * 1000, C)   # convert tau to milliseconds
    ax.axhline(0, color='k', lw=0.8, linestyle='--')
    ax.set_xlabel(r'Time lag $\tau$ (ms)')
    ax.set_ylabel(r'$C(\tau)$')
    ax.set_title('Noise autocorrelation function')
    ax.set_xlim(0, 200)      # show first 200 ms to capture full oscillatory structure
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

    print(f'C(0) = {C[0]:.4e}')
