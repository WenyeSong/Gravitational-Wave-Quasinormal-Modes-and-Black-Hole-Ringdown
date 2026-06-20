import numpy as np
import matplotlib.pyplot as plt


def load_data(path='data.dat'):
    t, h = np.loadtxt(path, unpack=True)
    return t, h


def find_peak_time(t, h):
    """Return the time of maximum |strain| across the full dataset."""
    return t[np.argmax(np.abs(h))]


def split_data(t, h, t_peak, off_margin=6.0, on_half_width=10.0):
    """
    Split data into off-source and on-source segments relative to the peak.

    off-source: t < t_peak - off_margin        (pure noise, far from signal)
    on-source:  t_peak - on_half_width <= t    (contains inspiral tail + ringdown)

    off_margin:      how far before the peak the off-source segment ends (s)
    on_half_width:   how far before the peak the on-source segment starts (s)
    """
    t_off_end = t_peak - off_margin
    t_on_start = t_peak - on_half_width

    mask_off = t < t_off_end
    mask_on = t >= t_on_start

    return t[mask_off], h[mask_off], t[mask_on], h[mask_on], t_off_end, t_on_start


def ringdown_start(t_peak, dt_after=0.0):
    """Ringdown start time: peak time plus an optional offset."""
    return t_peak + dt_after


def plot_data(t, h, t_off_end, t_on_start, t0, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(t, h, color='steelblue', lw=0.5, label='Strain')
    ax.axvspan(t[0], t_off_end, alpha=0.15, color='green', label='Off-source')
    ax.axvspan(t_on_start, t[-1], alpha=0.10, color='orange', label='On-source')
    ax.axvline(t0, color='red', lw=1.5, linestyle='--', label=f'$t_0 = {t0:.4f}$ s')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Strain')
    ax.set_title('GW strain data — segment boundaries and ringdown start time')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
