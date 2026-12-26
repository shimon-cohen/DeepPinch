from typing import Optional

import torch
from torch import nn

from .real_data import create_real_datasets, RandomRealSlices
from .synth_generators import CombinedDataLoader, DatasetFlags


# region: FreezeModel
def freeze_model(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = False
    print(f"Model {model.__class__.__name__} is now completely frozen.")


def unfreeze_model(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = True
    print(f"Model {model.__class__.__name__} is now completely unfrozen.")


def unfreeze_last_conv_attunet(model: nn.Module):
    """
    Unfreezes the final 1x1 convolution layer (h_conv_1x1).
    """
    if not hasattr(model, 'h_conv_1x1'):
        print(f"Error: h_conv_1x1 not found in {model.__class__.__name__}")
        return

    for param in model.h_conv_1x1.parameters():
        param.requires_grad = True
    print(f"Successfully unfroze the last 1x1 layer (h_conv_1x1) of {model.__class__.__name__}.")


def unfreeze_attention_gates_attunet(model: nn.Module):
    """
    Unfreezes all Attention_block modules (att2 through att5).
    """
    # Names of the attention gates in AttU_Net
    attention_attrs = ['att2', 'att3', 'att4', 'att5']
    unfrozen_count = 0

    for attr in attention_attrs:
        if hasattr(model, attr):
            block = getattr(model, attr)
            for param in block.parameters():
                param.requires_grad = True
                unfrozen_count += 1

    if unfrozen_count > 0:
        print(f"Unfrozen {unfrozen_count} params across attention gates in {model.__class__.__name__}.")
    else:
        print("No attention modules found.")


def unfreeze_encoder(model: nn.Module):
    """
    Unfreezes the entire encoding path (e_conv1 through e_conv5).
    """
    encoder_attrs = ['e_conv1', 'e_conv2', 'e_conv3', 'e_conv4', 'e_conv5']
    found = False
    for attr in encoder_attrs:
        if hasattr(model, attr):
            for param in getattr(model, attr).parameters():
                param.requires_grad = True
            found = True

    if found:
        print(f"Entire encoder for {model.__class__.__name__} has been unfrozen.")


def unfreeze_first_encoder_block(model: nn.Module):
    """
    Unfreezes only the very first block of the encoder (e_conv1).
    """
    if hasattr(model, 'e_conv1'):
        for param in model.e_conv1.parameters():
            param.requires_grad = True
        print("First encoder block (e_conv1) has been unfrozen.")
    else:
        print("e_conv1 not found.")


def unfreeze_last_decoder_block(model: nn.Module):
    """
    Unfreezes only the very last block of the decoder (d_conv2).
    """
    if hasattr(model, 'd_conv2'):
        for param in model.d_conv2.parameters():
            param.requires_grad = True
        print("Last decoder block (d_conv2) has been unfrozen.")
    else:
        print("d_conv2 not found.")


def unfreeze_first_layer_of_each_encoder_block_attunet(model: nn.Module):
    """
    Unfreezes ONLY the very first Conv2d layer within each encoder block.
    Structure: ConvBlock -> conv1 (ConvLayer) -> conv (Sequential) -> [0] (Conv2d)
    """
    encoder_attrs = ['e_conv1', 'e_conv2', 'e_conv3', 'e_conv4', 'e_conv5']

    for attr in encoder_attrs:
        if hasattr(model, attr):
            block = getattr(model, attr)
            # Navigation: ConvBlock.conv1.conv[0]
            # conv1 is a ConvLayer, which has a .conv Sequential attribute
            first_conv_layer = block.conv1.conv[0]

            for param in first_conv_layer.parameters():
                param.requires_grad = True
            print(f"Unfrozen the first Conv2d layer of {attr}.")


# endregion: FreezeModel


class FineTuningDataLoader:
    def __init__(self, real_path: str, synth_mode: Optional[DatasetFlags], batch_size: int, train: bool):

        # Create real dataloader
        if train:
            length = 20_000 if synth_mode is None or synth_mode.is_empty() else 10_000
            real_dataset = RandomRealSlices(data_path=real_path, length=length, n_augs=1_000, rng=None)
        else:
            real_dataset = torch.utils.data.ConcatDataset(create_real_datasets(real_path))
        self.real_loader = torch.utils.data.DataLoader(real_dataset, batch_size=batch_size, num_workers=1)

        if synth_mode is None or synth_mode.is_empty():
            self.synth_loader = None
        else:
            self.synth_loader = CombinedDataLoader(
                dataset_flags=synth_mode,
                length=len(real_dataset),
                batch_size=batch_size,
                add_jitter=True,
                chunk_size=10,
            )
        self.batch_size = batch_size


    def __iter__(self):
        if self.synth_loader is None:
            yield from self.real_loader
            return

        for real, synth in zip(self.real_loader, self.synth_loader):
            real_seismic, real_pinchouts, _ = real
            synth_seismic, synth_pinchouts, _ = synth

            # we don't need to take the minimum explicitly but it clearer this way.
            split_idx = min(self.batch_size, len(real_seismic) // 2)
            seismic = torch.cat([real_seismic[:split_idx], synth_seismic[:split_idx]], dim=0)
            pinchouts = torch.cat([real_pinchouts[:split_idx], synth_pinchouts[:split_idx]], dim=0)
            yield seismic, pinchouts, torch.zeros(len(seismic))

            if split_idx < len(real_seismic):
                seismic = torch.cat([real_seismic[split_idx:], synth_seismic[split_idx:]], dim=0)
                pinchouts = torch.cat([real_pinchouts[split_idx:], synth_pinchouts[split_idx:]], dim=0)
                yield seismic, pinchouts, torch.zeros(len(seismic))


    def __len__(self):
        length = len(self.real_loader)
        return length if self.synth_loader is None else (2 * length - 1)
