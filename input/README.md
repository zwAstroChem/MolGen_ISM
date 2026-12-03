# Input Data

| File | Description | Purpose |
|---|---|---|
| `all_detected_master.txt` | Master list of all detected molecules (union of the three sources) | Reference for deriving the Stage-2 data |
| `IRC_Detected.txt` | Molecules detected in IRC+10216 | Target-source catalog; Stage-3 training set |
| `TMC_1.txt` | Molecules detected in TMC-1 | As above |
| `L483.txt` | Molecules detected in L483 | As above |

---

### Notes

1. This directory is read-only input; derived data are written to `training_data/` by `src/preprocessing/build_training_data.py`.
2. The three source catalog files are the original records of the molecules detected in each source; the files in `training_data/stage3_targets/` correspond to them.