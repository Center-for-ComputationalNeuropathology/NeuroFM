# NeuroFM downstream evaluation

This example trains and validates a gated attention multiple-instance learning (MIL) classifier for **TCGA IDH prediction** using frozen **NeuroFM** patch embeddings. Each slide is one bag of patches. The classifier pools the patch embeddings and produces two slide-level class probabilities.

Encoder model on Hugging Face: [NeuroFM](https://huggingface.co/MountSinaiCompPath/neuroFM_HE20x).

## Install

From this directory, create an environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Input files

The toy example uses fictional slide IDs, labels, and tile coordinates to show how the two CSVs fit together for one TCGA IDH split. To run the evaluation, use your own manifests and precomputed NeuroFM embeddings.

- [`slide_data.csv`](examples/tcga_idh_prediction/slide_data.csv) has one row per slide. The evaluator reads `slide`, `target`, `tensor_root`, `tensor_name`, and `mccv1`. The example also includes patient and sample IDs and the source slide path.
- [`tile_data.csv`](examples/tcga_idh_prediction/tile_data.csv) has one row per tile with `slide,x,y,level,mult`, as used by the upstream feature extraction workflow. The `slide` values match the slide manifest exactly. During evaluation the MIL classifier reads the saved embeddings listed in `slide_data.csv`.

## Run on TCGA IDH data

- Encode targets as `0` and `1`, where `1` is the positive class for AUROC. Include both classes in each split and keep all slides from the same patient together.
- Use `mccv1` for the first Monte Carlo cross-validation split. Its values are `train` and `val`. To select another split, supply the corresponding `mccvN` column and change `--mccv` in the launcher.
- Save one PyTorch tensor per slide at `tensor_root/neuroFM/tensor_name` with shape `[number_of_patches, 1024]`. Patch counts may vary by slide. Relative tensor roots resolve from the slide manifest directory.

```bash
bash run_idh_neurofm.sh /path/to/slide_data.csv results/idh_neurofm_mccv1
```

The launcher uses the settings from the experiment job generator for a single run (split 1, 50 epochs, 5 warmup epochs, and learning rate 0.0001). The trainer uses CUDA when available and otherwise runs on CPU.

The output directory contains three files.

- `convergence.csv` records training loss, validation AUROC, and validation accuracy. Epoch 0 reports the untrained classifier baseline.
- `best_model.pth` stores the checkpoint with the highest validation AUROC.
- `final_model.pth` stores the checkpoint from the last configured epoch. With the example launcher, its weights and validation metrics correspond to epoch 50 in `convergence.csv`, regardless of which epoch had the highest AUROC.

Use a new output directory for each run because each run writes the same output filenames.
