"""
Finetune a pretrained model on a few labeled real slices, optionally mixed with synthetic data.

    python scripts/finetune.py --weights data/model/dataset_NIW.pt --train-dir my_data/train --eval-dir my_data/eval

Each directory holds .npz files with two arrays:
    seismic: (x, depth) 2D slice
    label:   (N, 2) integer array of (x, depth) pinch-out positions
"""
import argparse

import torch

from deeppinch.finetuning import (
    FineTuningDataLoader,
    freeze_model,
    unfreeze_attention_gates_attunet,
    unfreeze_first_encoder_block,
    unfreeze_last_conv_attunet,
    unfreeze_last_decoder_block,
)
from deeppinch.loss import GaussianBCELoss
from deeppinch.model import load_model
from deeppinch.synth_generators import DatasetFlags
from deeppinch.training import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', required=True, help='pretrained weights (.pt)')
    parser.add_argument('--train-dir', required=True)
    parser.add_argument('--eval-dir', required=True)
    parser.add_argument('--save-dir', default='outputs/finetune')
    parser.add_argument('--synth-flags', type=int, default=0, choices=range(8), metavar='0-7',
                        help='0 = real data only (default). Otherwise half of each epoch is synthetic: '
                             '1 = Naive, 2 = Informed, 4 = Waveform, combined by summing')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    # avoids "received 0 items of ancdata" crashes from the worker processes
    torch.multiprocessing.set_sharing_strategy('file_system')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = load_model(weights_path=args.weights, device=device)

    # Freeze everything, then unfreeze only the layers meant to adapt to real data
    freeze_model(model)
    unfreeze_last_conv_attunet(model)
    unfreeze_attention_gates_attunet(model)
    unfreeze_first_encoder_block(model)
    unfreeze_last_decoder_block(model)

    train_loader = FineTuningDataLoader(
        real_path=args.train_dir, synth_mode=DatasetFlags(args.synth_flags), batch_size=args.batch_size, train=True,
    )
    eval_loader = FineTuningDataLoader(
        real_path=args.eval_dir, synth_mode=DatasetFlags(0), batch_size=args.batch_size, train=False,
    )

    loss_func = GaussianBCELoss(
        pos_weight=torch.tensor([20.], device=device), radius=3, sigma=2,
        smooth_pred=False, smooth_target=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_model(model, train_loader, eval_loader, loss_func, optimizer, args.epochs, args.save_dir, device)


if __name__ == '__main__':
    main()
