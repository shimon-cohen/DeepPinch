"""
Score a model, or saved predictions, on the synthetic samples or on the labeled Gabriela crops.

    python scripts/evaluate.py --weights data/model/dataset_NIW.pt
    python scripts/evaluate.py --weights data/model/dataset_NIW.pt --dataset hard_commit
    python scripts/evaluate.py --predictions data/real/gabriela_crops/predictions.npz --dataset gabriela

--dataset is one dataset, or a group: synthetic (naive, informed, waveform) or gabriela (hard_commit, partial_labels, three_way).
"""
import argparse

import numpy as np
import torch

from deeppinch.evaluation.gabriela import BENCHMARKS, load_benchmark, negative_masks
from deeppinch.evaluation.metrics import eval_over_variance
from deeppinch.evaluation.stats import FpMode
from deeppinch.model import load_model

GROUPS = {'synthetic': ['naive', 'informed', 'waveform'], 'gabriela': list(BENCHMARKS)}


def predict(model, seismic, device, batch_size=20):
    x = torch.from_numpy(seismic / seismic.std(axis=(1, 2), keepdims=True)).float().unsqueeze(1)
    with torch.no_grad():
        batches = [torch.sigmoid(model(b.to(device))).cpu() for b in x.split(batch_size)]
    return torch.cat(batches)[:, 0].numpy()


def load_dataset(name, data_dir):
    """Returns (seismic, pinch-out masks, false positive mode, negative masks)."""
    if name in BENCHMARKS:
        crops = load_benchmark(f'{data_dir}/real/gabriela_crops', name)
        fp_mode = BENCHMARKS[name]
        return crops.seismic, crops.pinchouts, fp_mode, negative_masks(crops.label_mask, fp_mode)
    with np.load(f'{data_dir}/synthetic/{name}.npz') as data:
        return data['seismic'], data['label_mask'], FpMode.DISTANCE_BASED, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights')
    source.add_argument('--predictions', help='.npz with one array per "<dataset>/<model name>"')
    parser.add_argument('--dataset', default='synthetic', choices=[*GROUPS, *GROUPS['synthetic'], *GROUPS['gabriela']])
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--models', nargs='+', help='with --predictions: only score these models')
    parser.add_argument('--max-dist', type=int, default=5, help='largest distance from a label, in pixels (default: 5)')
    args = parser.parse_args()

    if args.weights:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = load_model(args.weights, device).to(device).eval()
    else:
        saved = np.load(args.predictions)

    print(f'{"dataset":<15} {"model":<28} {"max F1":>7} {"AP":>7}')
    for dataset in GROUPS.get(args.dataset, [args.dataset]):
        seismic, pinchouts, fp_mode, neg_masks = load_dataset(dataset, args.data_dir)
        if args.weights:
            names = ['weights']
        else:
            names = [k.split('/')[1] for k in saved.files if k.startswith(f'{dataset}/')]
            names = [n for n in names if args.models is None or n in args.models]
        for name in names:
            predictions = predict(model, seismic, device) if args.weights else saved[f'{dataset}/{name}']
            stats = eval_over_variance(predictions, pinchouts, args.max_dist, fp_mode, neg_masks)
            print(f'{dataset:<15} {name:<28} {stats.max_f1[0]:>7.2f} {stats.ap:>7.2f}', flush=True)


if __name__ == '__main__':
    main()
