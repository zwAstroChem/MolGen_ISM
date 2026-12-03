# Output Description

## Directory Structure

```
output/
├── stage1_pretrain/                     Stage-1 general pretraining (best weights, parameters and split records)
├── stage2_{irc,tmc1,l483}/              Stage-2 domain adaptation (fully retrained weights and parameters)
├── stage3_{irc,tmc1,l483}/              Stage-3 target-source fine-tuning (weights used for generation, with parameters)
├── generated_1200000_{irc,tmc1,l483}/   1,200,000 sampling events, split into shards
├── logs/                                One log per source when generating in parallel with PARALLEL=1 (gen_<src>.log)
└── selected_molecules/{irc,tmc1,l483}/  Molecules covering 80% of the generation events
```

### Generated Results

`generated_1200000_<src>/` contains the generated molecule data (15 CSV files per source):

* Each row corresponds to one sampling event and includes duplicates, 1,200,000 events in total, split into `..._part_0001.csv` through `..._part_0012.csv` at 100,000 events per shard.
* `part_0001`-`part_0010` hold the first 1,000,000 events, i.e. the window used for molecule selection and for Fig. 2.
* `generated_1200000_stage2_to_stage3.csv`: summary table of unique molecules, sorted by generation count in descending order.
* `..._top100_by_count.csv`, `..._top100_by_micro.csv`: the top 100 molecules under each of the two rankings.
* Shards `0011`-`0012` (events 1.0M-1.2M) lie beyond the 1M-event window used for molecule selection; they are generated as a reserve for further analyses and are not used here.

### Selected Molecules

`selected_molecules/<src>/` contains the selected molecules.

The first 1,000,000 sampling events in generation order (shards 0001-0010) are accumulated in descending order of molecule occurrence, and the prefix that reaches 80% of the events defines the selected molecule set:

| Source    | Unique molecules | Selected molecules | Top molecule (share of events) |
| --------- | ---------------: | -----------------: | ------------------------------ |
| IRC+10216 |           33,981 |                850 | N#CC#N (1.93%)                 |
| TMC-1     |           42,659 |              1,100 | C#CC#C (2.07%)                 |
| L483      |           16,179 |                400 | O=C=O (3.13%)                  |

- `catalog_1000000.csv`: all molecules with their generation counts (one row per molecule, descending by count).
- `molecules_smiles.txt`: all unique molecules (descending by count).
- `top80_molecules_smiles.txt`: the selected molecules.
- `summary.json`: the metrics reported in the table above.

The selection rule and the values above can be recomputed from the generation shards with `src/postprocessing/select_molecules.py`.

### Notes

1. The generation shards are large (about 400 MB per source) and are not included in this package. Regenerate them with `SOURCE=<src> bash scripts/03_generate.sh` when needed (about 40 min per source; the three sources can run in parallel). `--num_molecules` must keep its default of 1,200,000; changing the batch size alters the interleaving order of the random numbers, so the results no longer correspond to the 1M-event window.
2. `scripts/04_select_molecules.sh` operates on the data files in `generated_1200000_<src>/` and therefore requires generation to be run first. The shards are not included in this package; what the package contains is the selected result of this step itself.
3. `stage2_*/` and `stage3_*/` are full-data retraining runs. Their `train_config.json` records `features.full_data: true`, and `training_summary.csv` records the selection rule `full_data_last_epoch`; `scripts/02_finetune.sh` always passes `--full_data --patience 0`. In this mode the trainer uses all unique molecules for training and creates no validation split, which is why these directories contain no `val_split.csv`. The `val_ratio` field in their configs (0.20 for Stage 2, 0.15 for Stage 3) is the driver script's default, recorded verbatim in the run config but not used in full-data mode; the validation curve logged during these runs is in-sample monitoring only, not a held-out set. Only `stage1_pretrain/` used a held-out split (`val_ratio: 0.05`, `full_data: false`, with `train_split.csv` and `val_split.csv`). This matches the manuscript statement that Stages 2 and 3 were retrained on all available molecules.