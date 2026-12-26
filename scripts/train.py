"""
Train the model from scratch on synthetic data, which is generated on the fly.

    python scripts/train.py --datasets NIW --save-dir outputs/train
"""
import argparse

import torch

from deeppinch.loss import GaussianBCELoss
from deeppinch.model import AttU_Net
from deeppinch.synth_generators import CombinedDataLoader, DatasetFlags
from deeppinch.training import train_model

FLAGS = {'N': 1, 'I': 2, 'W': 4}


def parse_datasets(name: str) -> DatasetFlags:
    if not name or set(name) - set(FLAGS):
        raise argparse.ArgumentTypeError('use a combination of N (Naive), I (Informed) and W (Waveform), e.g. NIW')
    return DatasetFlags(sum(FLAGS[c] for c in set(name)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', type=parse_datasets, default=DatasetFlags(7), help='generators to use (default: NIW)')
    parser.add_argument('--save-dir', default='outputs/train')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--train-length', type=int, default=20_000, help='samples per epoch')
    parser.add_argument('--eval-length', type=int, default=2_000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--smooth', choices=['target', 'prediction', 'both'], default='target',
                        help='what the loss smooths (default: target)')
    parser.add_argument('--sigma', type=float, default=2, help='standard deviation of the smoothing')
    parser.add_argument('--pos-weight', type=float, default=20, help='weight of the positive pixels')
    parser.add_argument('--jitter', action='store_true', help='shift each training label by up to 3 pixels')
    parser.add_argument('--workers', type=int, help='processes that generate samples (default: all CPUs)')
    args = parser.parse_args()

    # avoids "received 0 items of ancdata" crashes from the worker processes
    torch.multiprocessing.set_sharing_strategy('file_system')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, datasets: {args.datasets.name}')

    model = AttU_Net(img_ch=1, output_ch=1, add_skip=False, dropout=True)

    train_loader = CombinedDataLoader(
        dataset_flags=args.datasets, length=args.train_length, batch_size=args.batch_size,
        add_jitter=args.jitter, chunk_size=10, n_workers=args.workers,
    )
    eval_loader = CombinedDataLoader(
        dataset_flags=args.datasets, length=args.eval_length, batch_size=args.batch_size,
        add_jitter=args.jitter, chunk_size=10, n_workers=args.workers,
    )

    loss_func = GaussianBCELoss(
        pos_weight=torch.tensor([args.pos_weight], device=device), radius=3, sigma=args.sigma,
        smooth_pred=args.smooth != 'target', smooth_target=args.smooth != 'prediction',
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_model(model, train_loader, eval_loader, loss_func, optimizer, args.epochs, args.save_dir, device)


if __name__ == '__main__':
    main()
