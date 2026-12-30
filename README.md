# Dual-decoder VAE for LIBS denoising and background removal

Code and results for the paper:

> Onyekachi Williams. *A Dual-Decoder Variational Autoencoder for Joint Denoising and
> Continuum Background Removal in Laser-Induced Breakdown Spectroscopy: A
> Physics-Informed Simulation Study.* Manuscript in preparation.

## What is here

| Folder / file | Content |
|---|---|
| `code/` | Simulator, model, baselines, training, evaluation, figures and tables |
| `results/results.json` | Every metric reported in the paper |
| `results/baseline_params.json` | Tuned settings of the classical pipelines |
| `results/numbers.tex` | LaTeX macros for each number quoted in the manuscript |
| `results/models/` | Trained weights (`.pt`) and training histories for the three VAEs (beta = 0.1, 1, 10) and the DAE (beta = 0) |
| `figures/`, `tables/` | Figures (PDF) and tables (LaTeX) as they appear in the paper |

## The method in brief

A 1-D convolutional VAE maps a LIBS spectrum (2048 pixels, 240 to 800 nm) to a Gaussian
latent array of 16 channels at 128 positions. Two decoders share the latent code: one
returns the emission-line spectrum at full resolution, and the other returns 64
background knots that are linearly interpolated, so the continuum estimate is smooth by
construction. Training uses a variational information bottleneck objective. The model
reported in the paper uses beta = 0.1, chosen on validation data.

Because measured spectra have no noise-free reference, all experiments use a
physics-informed simulator (`code/libs_sim.py`): Voigt-broadened lines of 19 elements at
NIST wavelengths, a Planck-shaped continuum with a random spectrometer response, and
Poisson-Gaussian detector noise with occasional spikes. Baselines are Savitzky-Golay or
wavelet denoising combined with ALS or airPLS background estimation, tuned on the same
validation data as the network.

## Files in `code/`

| File | Purpose |
|---|---|
| `libs_sim.py` | LIBS spectrum simulator |
| `make_data.py` | Generates every dataset from fixed seeds |
| `models.py` | Dual-decoder VAE (beta = 0 gives the DAE ablation) |
| `train.py` | Training loop (fresh noise each epoch, KL warm-up, cosine learning rate) |
| `baselines.py` | Savitzky-Golay, wavelet shrinkage, ALS, airPLS |
| `tune_baselines.py`, `tune_refine.py` | Grid search and refinement of baseline settings |
| `metrics.py` | Relative errors, SNR, peak-area errors, detection F1 |
| `evaluate.py` | All experiments: test set, out-of-distribution lines, SNR and background sweeps, uncertainty calibration, Cu calibration curve, timing |
| `make_figures.py` | Figures, tables and `numbers.tex` |
| `run_all.sh` | Runs the whole pipeline in order |

## Reproducing the paper

```bash
cd code
pip install -r requirements.txt
bash run_all.sh
```

A full run takes about 4 hours on a 2-core CPU, most of it training, and much less on a
GPU. The datasets (about 0.5 GB) are not stored here; `make_data.py` regenerates them
exactly from the seeds in the script. To skip training, keep the weights in
`results/models/` and run only `make_data.py`, `evaluate.py` and `make_figures.py`.

Results in the paper were produced with Python 3, PyTorch 2.15 (CPU), NumPy 2.5,
SciPy 1.18, PyWavelets 1.10 and Matplotlib 3.11.

## License

MIT, see `LICENSE`.
