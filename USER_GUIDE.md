# User guide

## Files and options

Run each entry point with `--help` to see its accepted arguments. All indices are zero-based. All paths are relative to the calling directory unless given as absolute paths.

| Command | Inputs and options | Output and behavior |
| --- | --- | --- |
| `assemble.py` | `--source-root` and `--output-root` are required. See [block shapes](PROTOCOL.txt). | Two full arrays and assembly_manifest.json. Reuses an existing complete assembly. Use `--force` only to rebuild your own output. |
| `run.py prepare` | `--volume` defaults to volume. `--work` defaults to work. | Writes split/split_manifest.json and separate sparse training and validation arrays under work. Verifies selected inlines. |
| `run.py train METHOD SEED` | Prepared split and volume. `--device cuda` by default, or `--device cpu`. | Saves best and resume states below work/METHOD/checkpoints/seed-SEED and histories below work/METHOD/outputs. Pretraining is automatic where needed. |
| `run.py evaluate METHOD SEED` | A locally generated, V-selected checkpoint and the benchmark arrays. | Writes integer counts and, for the illustrated runs, class maps to work/counts. Only evaluate after selection. |
| `run.py all` | Assembled arrays, device and work folder as above. | Prepares the partition, fits the three methods across three seeds and the seed-17 component configurations, then evaluates all selected networks. |
| `report.py` | `--counts` defaults to evidence. `--out` defaults to report. Optional `--split` supplies the manifest. `--volume` enables seismic sections. | CSV tables and images. Without a volume, plots only Figures 4 and 5. `--tables-only` skips all graphics. |
| `check.py` | No arguments for offline arithmetic. Optional `--model` and `--volume` may be combined. | Prints PASS messages or raises an exception for missing files, wrong checksums or inconsistent metrics. |

## Selecting a training job

Use `mpqc`, `conss` or `meanteacher` with seed 17, 29 or 43. Use `R0` through `R7` and `pretrained_control` with seed 17 only. Seed numbers label repetitions of one fixed data partition. Group IDs follow the manuscript. The pretrained supervised comparison is used only for the classwise discussion. See [Configuration details](PARAMETERS.txt).

## Interpreting outputs

Rows of each 6 by 6 CSV correspond to true classes and columns to predictions. Classes C0-C5 are Upper North Sea, Middle North Sea, Lower North Sea, Chalk/Rijnland, Scruff and Zechstein. The F3 arrays have axis order inline, crossline, time. Each saved predicted section is transposed into display order, with one row per time sample and an ASCII class:length encoding across the traces. Original maps in evidence are derived from the two selected examples. Text labels from the benchmark are not included.

## Troubleshooting

- If assembly fails, check the six filenames and array dimensions. A sample count other than 901 crosslines after assembly indicates a different volume. Check SHA-256 before interpreting mismatched scores.
- For a missing module, activate the environment used to install dependencies. PyTorch and torchvision must be compatible. The CPU interface test avoids CUDA.
- For a new run, provide an unused `--work` directory or reuse the matching run configuration. Do not load checkpoints supplied by an untrusted third party. Training retains optimizer state and dense pseudo-label arrays, so provision storage for all requested jobs.
- One trained model produces only a subset of the count files. Use the complete archive for arithmetic checks or complete all jobs before running a full regenerated report.
- No trained weights are included. Exact floating-point results can vary with software, device and execution environment. Offline arithmetic uses fixed integer counts.

