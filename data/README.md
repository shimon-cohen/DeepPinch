# Data and weights

Weights and data of [DeepPinch](https://github.com/shimon-cohen/DeepPinch), a model that detects stratigraphic pinch-outs in 2D seismic images.

Download `model.zip`, `synthetic.zip` and `real.zip` from the [v1.0.0 release](https://github.com/shimon-cohen/DeepPinch/releases/tag/v1.0.0), and unzip them in the `data/` folder of the code repository:

```
data/
├── model/                 trained weights
├── synthetic/             synthetic test samples and their predictions
└── real/
    ├── f3/                a slice of the F3 block and its predictions
    └── gabriela_crops/    labeled crops of the Gabriela survey and their predictions
```

All images are ordered `(x, depth)`, so transpose them for display. All files open with plain `np.load`, without `allow_pickle`.

## `model/`

Seven models, trained only on synthetic data (265 MB each).

| File | Trained on | SHA-256 |
|---|---|---|
| `dataset_N.pt` | Naive | `b22342746b578ad6462359b42c3f713f360e8f7369c299b5d2904ba5824764be` |
| `dataset_I.pt` | Informed | `8d191b01e1453596055bca1f20322a8f3e146ab674589f79d78347c56239a9b7` |
| `dataset_W.pt` | Waveform | `add7ce55d7d6635bb809a10cf00b1de48fc99493f39fa48c7acfe04811cdf34d` |
| `dataset_NI.pt` | Naive + Informed | `4b51e2bcaff003048f54856579d41f0c6290718391b33dd9d6905dde84f3fd29` |
| `dataset_NW.pt` | Naive + Waveform | `5f3fb52d7558c792de41c967c44b9aa7c553bc98a08b429b97c6f46e28a85621` |
| `dataset_IW.pt` | Informed + Waveform | `24c55fed15c7838e73c19de5fa1fec8f28a6c0f3d2439a48cab5362c448b31fc` |
| `dataset_NIW.pt` | Naive + Informed + Waveform | `99178a498df1754609f165fa172585570250d4cfb1b5685c3854bf19107d3bd7` |

```python
from deeppinch.model import load_model

model = load_model('data/model/dataset_NIW.pt')
```

## `synthetic/`

`naive.npz`, `informed.npz` and `waveform.npz` hold 100 samples each. These are the synthetic test samples of the paper.

| Array | Shape | Content |
|---|---|---|
| `seismic` | `(100, 128, 128)` | Seismic images |
| `label_mask` | `(100, 128, 128)` | 1 at each pinch-out, 0 elsewhere |
| `label_coords` | `(M, 3)` | The same labels as coordinates, one row per pinch-out: `(sample, x, depth)` |

The samples have different numbers of pinch-outs, so the coordinates of all the samples are in one list. To get those of one sample, select its rows:

```python
import numpy as np
import matplotlib.pyplot as plt

data = np.load('data/synthetic/waveform.npz')
i = 0
seismic = data['seismic'][i]
coords = data['label_coords']
points = coords[coords[:, 0] == i, 1:]  # (n, 2), ordered (x, depth)

plt.imshow(seismic.T, cmap='gray')
plt.scatter(points[:, 0], points[:, 1], facecolors='none', edgecolors='red')
plt.show()
```

`predictions.npz` holds the predictions of the loss ablation. Each array is `(100, 128, 128)`, and its name is `<samples>/<smoothing>_<trained on>`, for example `waveform/target_W`:

- samples: `naive`, `informed`, `waveform`
- smoothing in the loss: `both`, `pred`, `target`
- generator the model was trained on: `N`, `I`, `W`

## `real/gabriela_crops/`

Labeled 128 × 128 crops from the Gabriela survey, offshore Israel. Each benchmark of the paper has its own folder, because each was labeled in a different way:

| Folder | Crops | What is labeled |
|---|---|---|
| `hard_commit/` | 15 | All pinch-outs. Every other pixel is negative |
| `partial_labels/` | 50 | Only the regions the annotators were sure about, positive and negative. The rest is unknown |
| `three_way/` | 10 | All pinch-outs, and the regions where there may be one ("maybe"). Every other pixel is negative |

### Files

There is one `.npz` file per crop, named `<direction>_<slice>_r<x start>_c<depth start>.npz`.

| Array | Shape | Content |
|---|---|---|
| `seismic` | `(128, 128)` | Seismic amplitudes, `float32`, not normalized |
| `label_coords` | `(n, 2)` | `(x, depth)` of each of the `n` pinch-outs, relative to the crop |
| `label_mask` | `(128, 128)` | 0 = not labeled, 1 = pinch-out, 2 = maybe, 3 = negative |
| `direction`, `slice_index` | scalars | The slice that the crop was taken from |
| `x_start`, `depth_start` | scalars | Position of the crop in that slice |
| `flipped` | scalar | Whether the slice was mirrored along `x` before cropping. `x_start` refers to the mirrored slice |

Use `label_coords` for the positions of the pinch-outs, and `label_mask` for the maybe and negative regions.

`crops.csv` lists all the crops with the same metadata.

### Loading

One crop:

```python
import numpy as np
import matplotlib.pyplot as plt

crop = np.load('data/real/gabriela_crops/hard_commit/iline_160_r321_c65.npz')
points = crop['label_coords']

plt.imshow(crop['seismic'].T, cmap='gray')
plt.scatter(points[:, 0], points[:, 1], facecolors='none', edgecolors='red')
plt.show()
```

A whole benchmark:

```python
from deeppinch.evaluation.gabriela import load_benchmark

crops = load_benchmark('data/real/gabriela_crops', 'hard_commit')
crops.seismic       # (15, 128, 128)
crops.label_coords  # list of 15 arrays, each (n, 2)
crops.label_mask    # (15, 128, 128)
crops.files         # file names, in the same order
```

The models expect each crop to be divided by its standard deviation.

### Predictions

`predictions.npz` holds the heatmaps of the models of the paper. Each array is named `<benchmark>/<model>` and has one heatmap per crop, in the order of `crops.csv`:

```python
predictions = np.load('data/real/gabriela_crops/predictions.npz')
heatmaps = predictions['hard_commit/procedure_synth_ft_real_W']  # (15, 128, 128)
```

| Model names | Experiment |
|---|---|
| `loss_{both,prediction,target}_*` | Smoothing in the loss |
| `model_*` | Changes to the model |
| `procedure_*` | Training procedures. `ft` = finetuned |
| `cross_<slice>` | Leave-one-slice-out cross-validation. `cross_0` was trained on the semi-supervised slices and tested on the manually labeled ones |

The last letters are the synthetic datasets used in training: `N` = Naive, `I` = Informed, `W` = Waveform.

## `real/f3/`

X-line 450 of the Netherlands F3 block. The size is 651 × 463, i-line by time sample. This slice has no labels.

| File | Arrays | Content |
|---|---|---|
| `xline_450.npz` | `seismic`, `mask` | The slice, and where it has data |
| `xline_450_pred_synth.npz` | `pred` | Heatmap of a model trained only on synthetic data |
| `xline_450_pred_synth_ft_real.npz` | `pred` | The same, after finetuning on real slices |
| `xline_450_pred_synth_ft_mixed.npz` | `pred` | The same, after finetuning on real and synthetic data |

Each heatmap is scaled to a maximum of 1.

## License

The weights, synthetic samples, labels and predictions are for noncommercial use only, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The Gabriela seismic crops are also for noncommercial use only. They come from data provided by the Natural Resources Administration of the Israeli Ministry of Energy.

The F3 slice is not covered by these terms. It comes from the [F3 Demo project](https://terranubis.com/datainfo/F3-Demo-2023), listed under a Creative Commons 3.0 license.
