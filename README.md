# DeepPinch

Code and data for **DeepPinch: Few-Shot Stratigraphic Pinch-Out Detection in Seismic Images via Synthetic Pre-training**, by Shimon Cohen, Amotz Agnon and Michael Werman (The Hebrew University of Jerusalem).

A pinch-out is the place where a rock layer thins sideways until it disappears. DeepPinch finds pinch-outs in 2D seismic images. An Attention U-Net is trained on synthetic images, whose pinch-outs are known exactly, and is then finetuned on a few labeled real slices.

![Detected pinch-outs on a section of the F3 block, by a model trained only on synthetic data](website/src/assets/f3-detections.jpg)

*Detections on a section of the Netherlands F3 block, by a model trained only on synthetic data.*

## Contents

| Folder | What is in it |
|---|---|
| [`deeppinch/`](deeppinch) | Python package: model, loss, training, finetuning, inference, evaluation and the synthetic generators |
| [`scripts/`](scripts) | Commands to train, finetune, predict and evaluate |
| [`data/`](data) | Folder for the weights and data, with a guide to their format |
| [`website/`](website) | Source of the project page |

## Weights and data

Download the weights and data from the [v1.0.0 release](https://github.com/shimon-cohen/DeepPinch/releases/tag/v1.0.0):

| File | Content |
|---|---|
| `model.zip` (1.9 GB) | Seven models trained on synthetic data |
| `synthetic.zip` (170 MB) | 300 labeled synthetic samples, with predictions |
| `real.zip` (328 MB) | 75 labeled crops from the Gabriela survey and a slice of the F3 block, with predictions |

[`data/README.md`](data/README.md) explains where to put the files, their format and how to load them.

## Installation

Requires Python 3.10 or later. From the root of the repository:

```bash
pip install -e .
```

For a GPU, first install the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA version.

The commands below also need the [weights and data](#weights-and-data).

## Detect pinch-outs

```bash
python scripts/predict.py data/real/f3/xline_450.npz --weights data/model/dataset_NIW.pt
```

The input is a `.npy`, `.npz` or `.hdf5` file with a 2D slice ordered `(x, depth)`, or a 3D volume ordered `(i-line, x-line, depth)`, which is processed slice by slice. Each side of a slice must be at least 128 pixels. The results are saved in `outputs/predict/`: the heatmap of each slice, and all the points in `detections.csv`.

- **Direction:** the model detects pinch-outs that open toward increasing `x`. For data that opens the other way, add `--flip`.
- **Threshold:** `--threshold` is 0.1 by default. Lower it to find more pinch-outs, at the cost of more false alarms.

Run `python scripts/predict.py --help` for all the options, such as converting the points to survey coordinates.

## Train on synthetic data

```bash
python scripts/train.py --datasets NIW --jitter
```

The samples are generated during training by three generators: Naive (`N`), Informed (`I`) and Waveform (`W`). The defaults are 15 epochs of 20,000 samples, with target smoothing (σ = 2) and a positive weight of 20. `--smooth`, `--sigma` and `--pos-weight` give the other loss variants of the paper.

To look at the generated samples, or use a generator on its own, see [`deeppinch/synth_generators/`](deeppinch/synth_generators).

## Finetune on real slices

```bash
python scripts/finetune.py --weights data/model/dataset_NIW.pt --train-dir my_data/train --eval-dir my_data/eval
```

Each folder holds `.npz` files with two arrays: `seismic`, a 2D slice ordered `(x, depth)`, and `label`, an `(N, 2)` integer array of `(x, depth)` pinch-out positions. Only the first and last convolution blocks and the attention gates are updated. Add `--synth-flags 7` to mix in synthetic samples from all three generators.

## Evaluate

```bash
python scripts/evaluate.py --weights data/model/dataset_NIW.pt --dataset hard_commit
```

This prints the maximum F1 and the average precision of the model. A prediction is correct if it is within 5 pixels of a label, and `--max-dist` changes this distance. `--dataset` is one of:

- **Synthetic samples:** `naive`, `informed`, `waveform`, or `synthetic` for all three (default)
- **Gabriela crops:** `hard_commit`, `partial_labels`, `three_way`, or `gabriela` for all three

To score saved predictions instead of a model, use `--predictions`:

```bash
python scripts/evaluate.py --predictions data/real/gabriela_crops/predictions.npz --dataset hard_commit --models procedure_synth_ft_real_W
```

## Data availability

The labeled crops from the Gabriela survey, offshore Israel, are part of the [download](#weights-and-data). The large slices that were used for finetuning, and the full volume, are not included. Access to them requires authorization from the Israeli Ministry of Energy, through its [Natural Resources Administration](https://www.gov.il/en/departments/Units/natural_resources_administration).

## Citation

```bibtex
@misc{cohen2026deeppinch,
  title  = {DeepPinch: Few-Shot Stratigraphic Pinch-Out Detection in Seismic Images via Synthetic Pre-training},
  author = {Cohen, Shimon and Agnon, Amotz and Werman, Michael},
  year   = {2026},
  note   = {Preprint}
}
```

## License

The code is for noncommercial use only, under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). The weights and data are also for noncommercial use only, see [`data/README.md`](data/README.md#license).

These parts are not covered by this license:

- [`deeppinch/model.py`](deeppinch/model.py) is based on [LeeJunHyun/Image_Segmentation](https://github.com/LeeJunHyun/Image_Segmentation), whose authors keep the rights to their code.
- The F3 slice comes from the [F3 Demo project](https://terranubis.com/datainfo/F3-Demo-2023), listed under a Creative Commons 3.0 license. The original seismic is by NAM, from NLOG. We thank dGB Earth Sciences for making the data available as an OpendTect project via their TerraNubis portal, [terranubis.com](https://terranubis.com).
- The project page in [`website/`](website) is adapted from a template under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), see [`website/README.md`](website/README.md).
