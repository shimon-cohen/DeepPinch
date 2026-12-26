import os
import torch
from tqdm import tqdm


def _run_epoch(model, data_loader, loss_func, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, n_samples = 0., 0
    with torch.set_grad_enabled(train):
        for seismic, pinchouts, _ in tqdm(data_loader, desc='train' if train else 'eval'):
            seismic, pinchouts = seismic.to(device), pinchouts.to(device)
            pred = model(seismic)
            loss = loss_func(pred, pinchouts)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(seismic)
            n_samples += len(seismic)

    return total_loss / n_samples


def train_model(model, train_loader, eval_loader, loss_func, optimizer, num_epochs, save_dir, device):
    """Runs train/eval for `num_epochs`, saving a checkpoint after every epoch."""
    os.makedirs(save_dir, exist_ok=True)
    model.to(device)

    for epoch in range(1, num_epochs + 1):
        train_loss = _run_epoch(model, train_loader, loss_func, device, optimizer)
        eval_loss = _run_epoch(model, eval_loader, loss_func, device)
        print(f'Epoch {epoch}: train loss {train_loss:.4f}\teval loss {eval_loss:.4f}')

        checkpoint_path = os.path.join(save_dir, f'checkpoint_after_{epoch}_epochs.pt')
        torch.save(model.state_dict(), checkpoint_path)
        print(f'Saved checkpoint to {checkpoint_path}')

    return model
