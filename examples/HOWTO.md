# Worked examples

Run from the repository root, not from this subdirectory.

## 1. Verify the reported numbers with no seismic files

```sh
python check.py
python report.py --tables-only --out tables
```

Expected output includes `PASS: Tables 1-5, 35 count matrices and six section maps.` Inspect [expected Table 2](expected/Table2.csv). U mIoU for MPQC-SSFA is 84.22 +/- 0.32 percent. Figure 5 can be computed directly from the seed-17 matrices by running `python report.py` with Matplotlib installed.

## 2. Test the implementation without a checkpoint

```sh
python check.py --model
```

This exercises the reconstruction head, view transformations, confidence schedule, six-class segmenter, joint loss and teacher update on the CPU. The dummy tensor serves as a software test only. It is generated in memory and never mixed with the F3 files.

## 3. Replot the selected sections from the original F3 arrays

Download the input blocks listed in [PROTOCOL.txt](../PROTOCOL.txt). Place them in data/train and data/test_once. Then run:

```sh
python assemble.py --source-root data --output-root volume
python check.py --volume volume
python run.py prepare
python report.py --volume volume --split work/split/split_manifest.json --out archived
```

Expected labeled inlines are 0, 2, 391, 551 and 600. Inspect archived/Figure6.csv. For inline 340, C5 recall within the marked B region is 75.12%, 9.56% and 13.89% in the order MPQC-SSFA, CONSS, Mean Teacher. The two inlines were chosen after model selection. Region-wide results use all of U.

## 4. Fit and evaluate one run

```sh
python run.py train mpqc 17
python run.py evaluate mpqc 17
```

The commands create the comparison model and its count files. Selection uses V. The evaluation command can then read U labels. To re-run all jobs in a separate folder, use:

```sh
python run.py all --work replication
python report.py --counts replication/counts --split replication/split/split_manifest.json --volume volume --out regenerated
```

Compare the CSVs in regenerated/ to the archived report. The complete procedure is intended for a GPU. It takes substantially longer than the checks above.

