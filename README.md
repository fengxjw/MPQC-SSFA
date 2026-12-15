# MPQC-SSFA

**Semi-supervised seismic facies analysis integrating masked pretraining and pseudo-label quality control**

The model learns from masked seismic amplitudes, adapts to the six interpreted F3 classes and then uses an exponential moving average teacher to select pseudo-labels. Confidence, agreement across views and support from labeled class prototypes determine which predictions are used. The training code limits newly admitted pixels and reassesses labels at each refresh.

## Start here

| Goal | Command | What it checks |
| --- | --- | --- |
| Verify archived counts offline | `python check.py` | Five tables, 35 confusion matrices and six predicted class maps |
| Exercise the network on a CPU | `python check.py --model` | Masked reconstruction interface, view alignment, class logits, objective, gradients and teacher update |
| Check the assembled benchmark | `python check.py --volume volume` | SHA-256 checksums, Figure 6 scores and local recall |
| Export tables and plots | `python report.py --volume volume` | Tables 1-5 and Figures 3-6 |
| Train a single model | `python run.py train mpqc 17` | Requires prepared data and a suitable GPU by default |

The first command needs only NumPy. Run the commands from this directory. The model check uses a small deterministic input solely to test the interface. It does not train a model or supply research results.

## Installation

Use Python 3.10 for the training environment. In an isolated environment run:

```sh
python -m pip install numpy
python check.py
python -m pip install -r requirements.txt
python check.py --model
```

For GPU training, use the PyTorch and torchvision builds appropriate to your platform. The study used PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1 with one 32 GB GPU. The program does not download model weights. For a minimal arithmetic check no GPU or external dataset is required.

## What the results represent

Five of 493 training inlines carry training labels. The other 488 contribute amplitudes during learning and define U. A separate 60 labeled inlines are used for checkpoint selection. Guard sections are excluded. The following values are percentages over U, averaged across seeds 17, 29 and 43, with population standard deviations.

| Method | mIoU | Pixel accuracy | Mean class accuracy |
| --- | ---: | ---: | ---: |
| MPQC-SSFA | 84.22 +/- 0.32 | 96.24 +/- 0.10 | 90.42 +/- 0.34 |
| Adapted CONSS | 77.48 +/- 1.95 | 94.87 +/- 0.48 | 83.28 +/- 2.08 |
| Adapted Mean Teacher | 74.17 +/- 3.67 | 94.32 +/- 0.73 | 81.50 +/- 4.30 |

The results describe within-volume recognition. The ablations have a separate full-model run at seed 17. Recomputing summaries from archived counts and retraining from seismic amplitudes are separate procedures.

## Reproduction guide

- [Worked examples](examples/HOWTO.md) give offline and full-volume commands.
- [User guide](USER_GUIDE.md) lists inputs, outputs, options and troubleshooting.
- [Protocol](PROTOCOL.txt) explains the block layout, split, methods, figure inputs and evidence format.
- [Parameter guide](PARAMETERS.txt) maps the algorithm to [settings.json](settings.json) and the implementation.
- [Reference tables](examples/expected/) contain expected CSVs for the offline tests. Neither the expected tables nor the archived predictions enter training.
- [Benchmark source](https://github.com/yalaudah/facies_classification_benchmark) and [Alaudah et al. (2019)](https://doi.org/10.1190/INT-2018-0249.1) describe the original F3 release. Users obtain the six input arrays from the data provider.

## Scope and reuse

The source tree contains the study implementation, numerical evidence and test fixtures. No benchmark volume, external library, pretrained weights or runtime environment is distributed. The original benchmark and third-party libraries retain their own terms. Any license for this project's code must be supplied in the repository root by the rights holder.

