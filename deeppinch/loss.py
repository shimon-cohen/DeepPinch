import torch
import torch.nn.functional as F


class GaussianBCELoss(torch.nn.Module):
    """
    Binary cross entropy that tolerates small errors in the label position, by smoothing the
    prediction, the target, or both with a Gaussian kernel.

    Args:
        pos_weight: weight of the positive pixels.
        radius: radius of the Gaussian kernel, in pixels.
        sigma: standard deviation of the kernel. By default it is derived from the radius.
        smooth_pred: smooth the predicted probabilities.
        smooth_target: smooth the label mask.
    """

    def __init__(self, pos_weight, radius, sigma=None, smooth_pred=False, smooth_target=False):
        super().__init__()
        self.smooth_pred = smooth_pred
        self.smooth_target = smooth_target

        self.kernel_size = radius * 2 + 1
        if sigma is None:
            sigma = 0.3 * radius + 0.8

        # Create Gaussian kernel
        ax = torch.arange(-radius, radius + 1.)
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        kernel = kernel / kernel.sum()
        self.kernel = kernel.view(1, 1, self.kernel_size, self.kernel_size)

        # Create BCE
        self.bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, pred, target):
        self.kernel = self.kernel.to(device=pred.device)

        # 1. Apply sigmoid
        pred = torch.sigmoid(pred)

        # 2. Apply Gaussian kernel
        pred_smooth = F.conv2d(pred, self.kernel, padding=self.kernel_size//2) if self.smooth_pred else pred
        target_smooth = F.conv2d(target, self.kernel, padding=self.kernel_size//2) if self.smooth_target else target

        pred_smooth_logits = torch.logit(pred_smooth, eps=1e-6)

        # 3. Compute BCE
        bce = self.bce(pred_smooth_logits, target_smooth)

        return bce
