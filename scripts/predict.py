"""
Detect pinch-outs in a 2D slice or slice by slice in a 3D volume.

    python scripts/predict.py data/real/f3/xline_450.npz --weights data/model/dataset_NIW.pt

The input is a .npy, .npz or .hdf5 file, ordered (x, depth) for a slice or (i-line, x-line, depth) for a volume.
Saves one .npz per slice (heatmap and points) and detections.csv with all the points.
"""
import argparse
import os

import numpy as np
import torch
from tqdm import tqdm

from deeppinch.inference import create_2d_point_cloud_from_heatmap, pred_slice
from deeppinch.model import load_model
from deeppinch.volumes import AxisName, Converter, convert_2d_point_cloud_to_3d, convert_np_to_df, load_as_volume


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--out', default='outputs/predict')
    parser.add_argument('--key', default='seismic', help='name of the array inside a .npz or .hdf5 file')
    parser.add_argument('--axis', choices=['iline', 'xline'], default='xline', help='axis to take the 2D slices along')
    parser.add_argument('--flip', action='store_true',
                        help='mirror each slice laterally before the model. The model detects pinch-outs that open '
                             'toward increasing indexes, so use this when your data opens the other way')
    parser.add_argument('--threshold', type=float, default=0.1, help='lowest probability of a detection')
    parser.add_argument('--slide', type=int, default=50, help='step between the overlapping windows, in pixels')
    parser.add_argument('--min-iline', type=float, default=0, help='i-line number of index 0')
    parser.add_argument('--min-xline', type=float, default=0, help='x-line number of index 0')
    parser.add_argument('--depth-interval', type=float, default=1, help='depth or time between samples')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    axis = AxisName[args.axis.upper()]
    os.makedirs(args.out, exist_ok=True)

    model = load_model(weights_path=args.weights, device=device)

    all_points = []
    with load_as_volume(args.input, volume_key=args.key, axis=axis) as volume:
        for idx in tqdm(range(len(volume)), desc='slices'):
            heatmap = pred_slice(model, volume[idx], flip=args.flip, slide=args.slide, device=device)
            points = create_2d_point_cloud_from_heatmap(heatmap, threshold=args.threshold)
            np.savez_compressed(os.path.join(args.out, f'{args.axis}_{idx}.npz'), heatmap=heatmap, points=points)
            all_points.append(convert_2d_point_cloud_to_3d(points, slice_idx=idx, axis=axis))

    converter = Converter(min_iline=args.min_iline, min_xline=args.min_xline, depth_interval=args.depth_interval)
    detections = convert_np_to_df(converter.convert_points_to_coords(np.concatenate(all_points)))
    detections.to_csv(os.path.join(args.out, 'detections.csv'), index=False)
    print(f'{len(detections)} detections saved in {args.out}')


if __name__ == '__main__':
    main()
