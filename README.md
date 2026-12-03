## 🌟 Introduction

This project is the code implementation for the paper *A Source-Adaptive Generative Framework for Interstellar Molecular Candidate Prioritization*.

* Conventional candidate-molecule discovery relies on database lookup: it can only surface structures already in the catalog, and moving to a different observational source usually means rebuilding the whole pipeline;
* This project reframes candidate discovery as a generation problem — a single autoregressive molecular generator progressively narrows the chemical space from general chemistry to astrochemistry and then to a specific observational source. Once trained, candidates are drawn by sampling, and the final molecule set is selected by generation frequency.



## 📋 Method Overview

### Overview
```mermaid
flowchart LR
    S1["Stage-1 General pretraining<br/>general chemical space"] --> S2["Stage-2 Domain adaptation<br/>astro molecules (leave-one-out)"]
    S2 --> S3["Stage-3 Target-source fine-tuning<br/>IRC+10216 / TMC-1 / L483"]
    S3 --> G["Molecule generation<br/>1.2M sampling events per source"]
    G --> P["Molecule selection<br/>covering 80% of generation events"]
```
> Stage-1 provides the general model backbone for all three sources; Stage-2 / Stage-3 are run per source and are each initialized from the previous stage's weights.

### Steps
| # | Step | Purpose | Example command |
| --- | --- | --- | --- |
| 0 | Data preparation | Build training data from the detected-molecule catalogs | `python src/preprocessing/build_training_data.py` |
| 1 | General pretraining | Learn general molecular representations and a generation prior | `OUT=output/stage1_pretrain bash scripts/01_train_stage1.sh` |
| 2 | Domain adaptation | Pull the generation distribution toward the astrochemical space | `SOURCE=irc bash scripts/02_finetune.sh --stage 2` |
| 3 | Target-source fine-tuning | Align with a specific source's structural preferences | `SOURCE=irc bash scripts/02_finetune.sh --stage 3` |
| 4 | Molecule generation | 1,200,000 independent samples per source, without deduplication (analysis uses the first 1,000,000; see Notes) | `SOURCE=irc bash scripts/03_generate.sh` |
| 5 | Molecule selection | Accumulate by frequency until 80% of events are covered | `bash scripts/04_select_molecules.sh` |
> Note that step 1 must use the "OUT" variable to specify the output directory; steps 2, 3 and 4 must use the "SOURCE" variable to specify the source, one of ["irc", "tmc1", "l483"].

### Notes
- **Leave-one-out (Stage-2)**: the target source's catalog does not participate in that source's Stage-2 training, which prevents information leakage; Stage-3 therefore starts from a model that has never seen the source.
- **Generation semantics**: each sampling event produces one SELFIES string, and no deduplication is applied during generation; the number of occurrences is that structure's generation frequency, which reflects the model's sampling preference rather than astrophysical abundance.
- **Generation count versus analysis window**: each source is sampled 1,200,000 times, written as 12 shards of 100,000 events. Molecule selection and all catalogues and statistics reported in this package use the first 1,000,000 events in generation order (shards 0001--0010). The remaining 200,000 events (shards 0011--0012) are generated as a reserve for further analyses and are not included in the catalogues or statistics reported here.
- **Selection semantics**: accumulate in descending frequency order and take the minimal molecule set that covers 80% of the generation events.
- **Scope of conclusions**: the candidates are hypotheses awaiting validation; they still require laboratory spectroscopy, DFT calculations and observational confirmation.



## 📁 Repository Layout
```
.
├── input/                        read-only inputs
│   ├── all_detected_master.txt           master catalog of all detected molecules
│   ├── IRC_Detected.txt                  molecules detected in IRC+10216
│   ├── L483.txt                          molecules detected in L483
│   ├── TMC_1.txt                         molecules detected in TMC-1
│   └── README.md
│
├── output/                       generated results (see output/README.md)
│
├── scripts/                      entry points
│   ├── 01_train_stage1.sh                Stage-1 general pretraining (optional; weights are provided)
│   ├── 02_finetune.sh                    full retraining for Stage-2 / Stage-3 (frozen hyperparameters)
│   ├── 03_generate.sh                    generate 1,200,000 sampling events (first 1,000,000 analysed)
│   ├── 04_select_molecules.sh            select the molecules covering 80% of generation events
│   ├── install_env.sh                    environment setup script
│   ├── run_all.sh                        one-shot full pipeline (three sources in parallel when PARALLEL=1)
│   └── run_generate_only.sh              load Stage-3 weights and run "generate → select" only (no training)
│
├── src/
│   ├── postprocessing/           result post-processing
│   │   ├── evaluate_novelty.py           novelty and duplication-rate assessment
│   │   ├── generate_molecules.py         molecule generation (counts sampling events, no deduplication)
│   │   └── select_molecules.py           molecule selection: the set covering 80% of generation events
│   ├── preprocessing/            data preprocessing
│   │   ├── build_training_data.py        build training data from input/
│   │   ├── data_processor.py             data loading and augmentation
│   │   └── smiles_normalizer.py          SMILES normalization
│   └── train/                    training
│       ├── model.py                      model, tokenizer and samplers
│       ├── run_stage.py                  training entry point: --stage 1|2|3
│       ├── sources.py                    file names and stage naming for the three sources
│       ├── structure_tokens.py           structural token splitting
│       └── trainer.py                    parameterized trainer shared by all three stages
│
├── training_data/                training data (derived from input/)
│   ├── stage1_qm9/                       Stage-1 general pretraining set
│   ├── stage2_astro/                     Stage-2 leave-one-out datasets (master − target source)
│   ├── stage3_targets/                   Stage-3 target-source catalogs
│   └── README.md                         description of each data folder
│
├── environment.yml
├── requirements.txt
├── README.md
└── README_zh.md
```



## 🚀 Quick Start

#### Hardware
> ⚠️ **Note: hardware differences may affect results**
>
> This project was developed entirely on an **NVIDIA RTX 4090**. Because GPU architectures and CUDA core counts differ, training on other GPU models may lead to differences in the final results:
>
> **Recommendation:**
> - **Reproducing the baseline results**: an RTX 4090 GPU is recommended.
> - **Users of other GPUs**: results should be taken as those measured on your own hardware; hyperparameters may need to be retuned if necessary.

#### Environment
> ⚠️ The generation and selection results are sensitive to dependency versions. Use the environment file provided in the repository rather than installing packages by hand into an existing environment.
```bash
bash scripts/install_env.sh
```

#### Prepare the data
```bash
python src/preprocessing/build_training_data.py
```

#### Option 1 (generate only, no training)
> Prerequisite: the Stage-3 weights for all three sources must already exist (they are provided in the repository). If any source is missing, the script exits with an error and does not fall back to training.
```bash
PARALLEL=1 bash scripts/run_generate_only.sh
```
Loads `output/stage3_<src>/best_model.pt` directly and runs "generate → select", with no training at any point.

#### Option 2 (training + generation)
```bash
PARALLEL=1 bash scripts/run_all.sh
```
Runs the whole chain in one go: Stage-1 is not retrained (the weights provided in the repository are loaded directly) → full retraining of Stage-2 / Stage-3 for all three sources → 1,200,000 sampling events generated per source in parallel (the first 1,000,000 are used for selection and analysis; see Notes) → molecule selection.
Removing `PARALLEL=1` processes the sources one at a time, which uses less GPU memory at the cost of a longer runtime.



## 📜 License

This project is released under the **[CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/)**.
