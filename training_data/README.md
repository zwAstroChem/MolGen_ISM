# Data Description

## Stage-1 General Pretraining Set

| File | Description |
|---|---|
| `stage1_qm9/stage1_qm9_downsampled_v2_with_poolA_clean.txt` | Merged result of the downsampled QM9 set and the general set (used for Stage-1 training) |

## Stage-2 Domain Adaptation Sets (master table minus target source)

| File | MD5 | Molecules (canonical SMILES) |
|---|---|---:|
| `stage2_astro/all_detected_noIRC.txt` | `c16a093a8b3be37667530545f464da6a` | 226 |
| `stage2_astro/all_detected_noL483.txt` | `23bbe1feea73b4b588bf185a0cd94ecc` | 262 |
| `stage2_astro/all_detected_noTMC.txt` | `ddb7d46c15aebce0fb672b2e55010c79` | 195 |

## Stage-3 Target-Source Fine-Tuning Sets

| File | MD5 | Molecules (canonical SMILES) |
|---|---|---:|
| `stage3_targets/IRC_Detected.txt` | `0213c10820a9584a855488f700716b0c` | 106 |
| `stage3_targets/L483.txt` | `8bdfbbf185d0c3774d45aecfd5e5d733` | 68 |
| `stage3_targets/TMC_1.txt` | `677d7e34cceb715ccc7d7bc55cccd26a` | 137 |

---

### Notes

1. The Stage-2 and Stage-3 training sets are derived from `input/` by `src/preprocessing/build_training_data.py`.
2. The intersection between each Stage-2 training set and the corresponding Stage-3 target catalog is 0 (at the canonical SMILES level).
3. Each Stage-2 file contains 1 invalid SMILES (`C1=C=Si=C1`), which is removed automatically at load time.
4. The overlaps between target catalogs (IRC∩L483 = 28, IRC∩TMC = 37, L483∩TMC = 46) are species detected in multiple sources.
5. The training and generation scripts use the data paths in this directory; the default values are given by `scripts/*.sh` and `src/train/run_stage.py`.
6. After updating the data, re-run `build_training_data.py` and update this list.