# GW Minor Module — Coursework: Quasinormal Modes and Black Hole Ringdown

Gravitational wave data analysis coursework. Fits a two-mode quasinormal mode (QNM) ringdown model to simulated LIGO data and performs a Kerr consistency (no-hair theorem) test.

---

## Project structure

```
a5cw/
├── coursework.ipynb        # Main notebook (Q1–Q9), run this
├── data.dat                # Data of time and strain from a single interferometer
├── psd.dat                 # Noise PSD
├── src/
│   ├── q1.py               # QNM frequency interpolators
│   ├── q2.py               # Data loading and segmentation
│   ├── q3.py               # White-noise sigma estimation
│   ├── q4.py               # QNM model, MCMC likelihoods, emcee runner
│   ├── q5.py               # Welch PSD estimation
│   ├── q6.py               # Autocorrelation function (ACF)
│   └── q8.py               # Kerr consistency test, M/chi inversion
├── figures/                # All saved plots (PDF)
└── checkpoints/
    ├── q4_samples.npy          # White-noise MCMC posterior (saved)
    └── q4_colored_samples.npy  # Coloured-noise MCMC posterior (saved)
├── requirements.txt        # all required packaged and corresponding versions
├── report/                 # report pdf
```

---

## Python environment setup

```bash
# Clone the repository
git clone https://gitlab.developers.cam.ac.uk/phy/data-intensive-science-mphil/assessments/a5_coursework/ws452.git
cd ws452

# Create the virtual environment (requires Python 3.12+)
python3 -m venv ~/venvs/a5cw

# Activate it
source ~/venvs/a5cw/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

Tested versions (as installed in the working environment):

| Package    | Version |
|------------|---------|
| Python     | 3.14.6  |
| numpy      | 2.4.6   |
| scipy      | 1.17.1  |
| matplotlib | 3.11.0  |
| emcee      | 3.1.6   |
| corner     | 2.2.3   |
| qnm        | 0.4.4   |
| jupyter    | (any recent) |

---

## Running the notebook

```bash
# Activate the environment
source ~/venvs/a5cw/bin/activate

# Launch Jupyter
jupyter notebook coursework.ipynb
```

Then use **Run All** (`Kernel → Restart & Run All`).

**Note on MCMC runtime.** Q4 runs `emcee` with 32 walkers × 3000 steps. This takes roughly 5–10 minutes per run. Posterior samples are saved automatically to `checkpoints/` so subsequent runs load from disk instead of re-running MCMC. Delete the `.npy` files to force a fresh run.

---

### AI statement

In this project, all experimental design and analytical implementation were completed by Wenye Song. AI tool (Claude) was used solely for learning physics concepts and specific coding grammars, debugging assistance, and refining report language and grammar.

