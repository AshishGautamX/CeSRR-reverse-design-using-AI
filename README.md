# CeSRR Machine Learning & Analytical Modeling

Welcome to the Complementary Electric Split-Ring Resonator (CeSRR) modeling project! This repository contains both analytical physics-based models and machine learning pipelines for predicting the resonant frequencies and properties of CeSRR unit cells.

## 🧠 What does this code do?

The main goal of this project is to quickly and accurately predict the resonant frequency and dispersion behavior of different CeSRR geometries. 

It achieves this through two main approaches:
1. **Analytical Models (`analytical/`)**: Pure physics-based equations using equivalent circuit models (LC tanks) and Bloch-Floquet dispersion relations. These run very fast but provide a "low-fidelity" approximation.
2. **Machine Learning & AI**: We train advanced AI models (like Gaussian Processes, Multi-Fidelity GPs, and Physics-Informed Conditional Variational Autoencoders) that learn from data. The ML models combine high-fidelity data with our fast analytical models (acting as a "Low-Fidelity Oracle") to give highly accurate predictions. 

### Key Folders
- **`analytical/`**: Contains the physics engine.
  - `cesrr_lc_model.py`: Calculates effective inductance and capacitance to estimate resonant frequency.
  - `dispersion_relation.py`: Computes the phase advance and slow-wave factor for a CeSRR-loaded waveguide.
  - `lf_oracle.py`: Wraps the analytical models into an oracle used to provide cheap, low-fidelity labels during Active Learning.
- **`results-202/results/`**: Stores the outputs of our machine learning experiments.
  - **Trained AI Models**: Includes `mf_gp.pkl` (Multi-Fidelity GP), `cvae_pi.pt` (Physics-Informed CVAE), and `tandem_network.pkl`.
  - **Metrics & Analysis**: Contains performance scores, SHAP feature importance analysis (`shap_importance_table.csv`), and ablation study results.

## 🚀 Running Guide (Google Colab)

This project includes a convenient dispatcher script (`utils/colab_setup.py`) that makes it super easy to run end-to-end experiments, especially within Google Colab. 

To run an experiment, open your Colab notebook and use the following command:

```bash
!python code/utils/colab_setup.py --run=<experiment_name>
```

### Available Experiments
Replace `<experiment_name>` with one of the following options:

*   **`data_prep`**: Runs the data pipeline (parsing, cleaning, validating, and augmenting physics data).
*   **`baselines`**: Trains baseline models (Standard GP, MLP, MDN, Tandem Networks).
*   **`mf_gp`**: Trains the Multi-Fidelity Gaussian Process model.
*   **`pi_cvae`**: Trains the Physics-Informed Conditional VAE variants.
*   **`active_learning`**: Executes the full Active Learning loop to smartly sample new data.
*   **`shap`**: Runs SHAP analysis for global feature importance and rotation comparisons.
*   **`ablation`**: Runs the ablation study across different configurations.
*   **`full_pipeline`**: Runs absolutely everything end-to-end!

### Running Locally?
If you are running this on your local machine instead of Google Colab, just append the `--skip-drive` flag so the script doesn't attempt to mount Google Drive:
```bash
python code/utils/colab_setup.py --run=data_prep --skip-drive
```
