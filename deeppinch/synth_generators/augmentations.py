import numpy as np
from scipy.ndimage import affine_transform
import torchvision.transforms.v2 as torch_ts
from torchvision import tv_tensors
import torch

from numpy.typing import NDArray
from numpy.random import Generator as Gen


MODEL_SHAPE = np.array([128, 128])


class ResizeableRandomAffine():
    """
    The parameters are very different from pytorch RandomAffine parameters, i.e.
    Apply in this order: scale, shear, rotation
    Args:
        degrees (float): Range of degrees to select from i.e. (-degrees, degrees).
                Set to 0 to deactivate rotations.
        scale (tuple, optional): scaling factor interval, e.g. (a, b), then scale along new axes is
            randomly sampled from the range a <= scale <= b. Will keep original scale by default.
        shear (tuple, optional): Range of degrees to select from for each axes, e.g. (a, b):
            A shear parallel to the w-axis in the range (-a, a)
            A shear parallel to the h-axis in the range (-b, b)
    """

    def __init__(self, rng: Gen, degrees: float, scale: float = None, shear: float = None):
        self.rng = rng
        self.degrees = degrees
        self.scale = scale
        self.shear = shear


    def generate_params(self, img_size) -> tuple[NDArray, NDArray]:
        """Get parameters for affine transformation

        Returns:
            params to be passed to the affine transformation
        """
        # Create rotation angle
        deg_angle = self.rng.uniform(-float(self.degrees), float(self.degrees))
        rad_angle = np.deg2rad(deg_angle)
        c, s = np.cos(rad_angle), np.sin(rad_angle)
        rotation_mat = np.array([[c, -s], [s, c]])

        # Create scale
        if self.scale is not None:
            scale_factors = self.rng.uniform(self.scale[0], self.scale[1], size=2)
        else:
            scale_factors = np.ones(2, dtype=float)
        scale_mat = np.array([[scale_factors[0], 0], [0, scale_factors[1]]])

        # Create shear
        shear_w, shear_h = 0., 0.
        if self.shear is not None:
            shear_w = float(self.rng.uniform(-self.shear[0], self.shear[0]))
            shear_h = float(self.rng.uniform(-self.shear[1], self.shear[1]))
        shear_angle = np.tan(np.deg2rad([shear_w, shear_h]))
        shear_w_mat = np.array([[1, shear_angle[0]], [0, 1]])
        shear_h_mat = np.array([[1, 0], [shear_angle[1], 1]])
        shear_mat = shear_w_mat @ shear_h_mat

        # Create A mat
        A_mat = rotation_mat @ shear_mat @ scale_mat

        # Create the transformation matrix
        # Center of image
        w, h = img_size
        cw, ch = w / 2, h / 2

        # Composite forward matrix: translate to origin, scale, shear, rotate, translate back
        M_mat = np.array([
            [A_mat[0, 0], A_mat[0, 1], 0],
            [A_mat[1, 0], A_mat[1, 1], 0],
            [0, 0, 1],
        ], dtype=np.float32)

        # Translation component
        T_forward = np.array([
            [1, 0, -cw],
            [0, 1, -ch],
            [0, 0, 1]
        ], dtype=np.float32)

        T_back = np.array([
            [1, 0, cw],
            [0, 1, ch],
            [0, 0, 1]
        ], dtype=np.float32)

        # Full forward: T_back @ M @ T_forward
        forward_matrix = T_back @ M_mat @ T_forward
        return forward_matrix[:2]


    def transform(self, img: NDArray, points: NDArray):
        forward_matrix = self.generate_params(img.shape)  # (2, 3)

        # Fix offset - we need to convert the new image coordinates
        #       from (min_new_coords, max_new_coords) to (0, max_new_coords - min_new_coords)
        w, h = img.shape
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]])
        transformed_corners = forward_matrix @ corners.T  # (2, 4)

        min_wh = transformed_corners.min(axis=1)
        max_wh = transformed_corners.max(axis=1)
        new_wh = np.ceil(max_wh - min_wh).astype(int)

        forward_matrix[:, 2] -= min_wh  # equiv to += -min_wh

        full_forward_matrix = np.concatenate([forward_matrix, [[0, 0, 1]]], axis=0)
        backward_matrix = np.linalg.inv(full_forward_matrix)

        # Transform image
        transformed_img = affine_transform(
            img,
            backward_matrix,
            output_shape=new_wh,
            order=1, mode='constant', cval=0
        )

        # Transform Points
        homogeneous_points = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        transformed_points = homogeneous_points @ forward_matrix.T # - min_wh
        transformed_points = transformed_points.round().astype(int)

        return transformed_img, transformed_points



_erasing_transform = torch_ts.RandomApply(
    p=0.5, transforms=[
        torch_ts.RandomErasing(p=1, scale=(0.01, 0.1)),
        torch_ts.RandomErasing(p=1, scale=(0.01, 0.1)),
    ],
)
np2tensor_transform = torch_ts.Lambda(lambda x: tv_tensors.Image(x, dtype=torch.float32))

# We can apply seismic * (-1) and the pinchouts don't change.
neg_transform = torch_ts.RandomApply([torch_ts.Lambda(lambda s: -s)], p=0.5)

aug_transform = torch_ts.RandomApply(
    p=0.3, transforms=[
        torch_ts.RandomAffine(degrees=0, translate=(0.15, 0.15)),
        _erasing_transform,
    ],
)
