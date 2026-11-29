# ElasticLoCo Playground

A small, reproducible playground for exploring distributed training with local updates (DiLoCo-style) and learned optimizers, on a tiny GPT trained on Tiny Shakespeare.

All experiments use the same model, data split, starting weights (fixed seed, checked by SHA-256) and token budget, so their results can be compared directly.

## Notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_baseline.ipynb` | One model trained with AdamW. The reference run. |
| `notebooks/02_diloco.ipynb` | Pilot: four simulated workers with DiLoCo (AdamW inside each worker, Nesterov SGD to combine them), syncing every H = 1, 10 or 50 steps. |
| `notebooks/03_diloco_controls.ipynb` | DiLoCo with controls: a second baseline at the same total batch size (256), simple averaging as an alternative outer optimizer, a momentum control at H = 1, and built-in numerical checks. Version 2 (the learning rate follows each worker's local step). |
| `notebooks/04_pylo_check.ipynb` | Compatibility check for the PyLO learned optimizer (ELO-CELO2, pinned commit): installation, weight loading, optimizer state surviving weight copies, and a short timing run. Not a comparison. |
| `notebooks/05_learned_optimizer.ipynb` | The ELO-CELO2 learned optimizer replaces AdamW as the inner optimizer, in a batch-256 single model and in DiLoCo H = 10. |
| `notebooks/archive/03_diloco_controls_v1.ipynb` | Version 1 of notebook 03, kept for the record. Its learning rate depended on the order workers ran in, which changed the schedule between workers. |

## Results

Raw metrics from each run are stored in `results/metrics/` as JSON, and plots in `results/figures/`.

## Running

The notebooks are self-contained. Each one downloads the dataset and defines its own model, so it can run on a Google Colab GPU runtime without any local files.

## Limits

Workers are simulated one after another on a single GPU. Recorded times are single-GPU simulation times and do not measure real distributed speed. Communication volumes are calculated from model size (FP32, workers to server only), not measured. Workers sample independently from one shared pool of training text. Results come from one seed, with outer optimizer settings fixed rather than tuned.
