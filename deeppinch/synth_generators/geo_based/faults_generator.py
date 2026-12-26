import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.spatial.transform import Rotation

from .geo_utils import create_cube_indexes
from ..utils import GEN_SHAPE



# region: Params

@dataclass
class DisplacementParams:
    """
    Parameters for the d(x, y, z=0) displacement function.
    """
    lx: float
    ly: float
    d_max: float

    @staticmethod
    def generate(rng: np.random.Generator) -> 'DisplacementParams':
        """
        From: "Displacement gradients on fault surfaces, John et al. (1988)"
            p ∈ [5e4, 5e6]
            el ∈ [1.25, 3] with mean of 2.25
            lx ≅ sqrt(d_max * p) / 2
            ly ≅ lx / el
            We limited d_max to [1, 30] due to the small cubes.
        """
        p = rng.choice([5e4, 5e5, 5e6])
        p += rng.uniform(low=-p/2, high=p/2)
        el = rng.uniform(low=1.25, high=3)
        d_max = rng.uniform(low=1, high=30)
        lx = np.sqrt(d_max * p) / 2
        ly = lx / el
        return DisplacementParams(lx=lx, ly=ly, d_max=d_max)


@dataclass
class AlphaFactorParams:
    """
    Parameters for the λ · α(x, y, z) factor.
    """
    lam: float  # λ
    gamma: float

    @staticmethod
    def generate(rng: np.random.Generator) -> 'AlphaFactorParams':
        lam = rng.uniform(low=0, high=1)
        scale = rng.choice([10, 50, 100, 500, 1000])
        gamma = scale + rng.uniform(low=-scale/2, high=scale/2)
        return AlphaFactorParams(lam=lam, gamma=gamma)


@dataclass
class PerturbParams:
    """
    Parameters for generating the perturbation on the fault surface (z=0).
    Synonym for f(x,y) and used as z = f(x,y) instead of the flat surface at z = 0.
    """
    n_points: int
    x: NDArray
    z: NDArray

    @staticmethod
    def generate(rng: np.random.Generator, x_range: tuple[float, float]) -> 'PerturbParams':
        """
        Args:
            x_range (tuple[float, float]): (min, max) range of x-coordinates in the fault coordinate system.
        """

        min_x, max_x = x_range
        n_points = rng.integers(low=0, high=5)
        x = np.sort(rng.uniform(low=min_x, high=max_x, size=n_points))
        z = rng.uniform(low=-3, high=3, size=n_points)
        x = np.concatenate([[min_x], x, [max_x]])[:, np.newaxis]
        z = np.concatenate([[0], z, [0]])
        return PerturbParams(n_points=n_points, x=x, z=z)


@dataclass
class FaultShiftParams:
    displacement: DisplacementParams
    alpha_factor: AlphaFactorParams
    perturb: PerturbParams

    @staticmethod
    def generate(rng: np.random.Generator, X: NDArray) -> 'FaultShiftParams':
        """
        Args:
            X (NDArray): Flatten array of x-coordinates of the points in fault coordinate system.
        """
        x_range = X.min(), X.max()
        return FaultShiftParams(
            displacement=DisplacementParams.generate(rng),
            alpha_factor=AlphaFactorParams.generate(rng),
            perturb=PerturbParams.generate(rng, x_range)
        )


@dataclass
class FaultCoordinatesParams:
    """
    Parameters defining the position and orientation of a fault in the global cube.
    The transformation is R · (u - t) where R is the rotation matrix and t is the translation vector.
    """
    t_shift: NDArray
    R_matrix: NDArray


    @staticmethod
    def generate(rng: np.random.Generator) -> 'FaultCoordinatesParams':
        # integers instead of uniform to make the fault label more accurate
        x_shift = rng.integers(low=10, high=GEN_SHAPE[0] - 10)
        z_shift = rng.integers(low=-50, high=GEN_SHAPE[1] + 50)
        y_shift = rng.integers(low=-50, high=50)
        t_shift = np.array([x_shift, y_shift, z_shift])

        y_rotate = rng.uniform(-0.35, 0.35) + 0.5 * np.pi
        z_rotate = rng.uniform(0, 2 * np.pi)
        rotation = Rotation.from_euler('yz', [y_rotate, z_rotate])
        rotation_matrix = rotation.as_matrix()


        return FaultCoordinatesParams(
            t_shift=t_shift,
            R_matrix=rotation_matrix
        )


# endregion: Params


# region: Transform


def apply_transform(points: NDArray, R_mat: NDArray, t_vec: NDArray) -> NDArray:
    """
    Applies a 3D affine transformation `points_new = R_mat @ points_old + t_vec`.

    Args:
        points (NDArray): A 2D array of shape (3, N) representing N 3D points.
                            These points are transformed in-place.
        R_mat (NDArray): A 2D array of shape (3, 3) representing the rotation matrix.
        t_vec (NDArray): A 1D array of shape (3,) representing the translation vector.
    """
    return R_mat @ points + t_vec[:, np.newaxis]


# endregion: Transform


# region: Shift

def _generate_perturb_interpolator(params: PerturbParams) -> RBFInterpolator:
    """
    Generate perturbed surface and return interpolator to calculate the perturbation on new points.
    The interpolation method is cubic but can changed to biharmonic spline (thin plate spline).

    Args:
        params (PerturbParams): Parameters containing the control points for interpolation.

    Returns:
        RBFInterpolator: An RBFInterpolator object that can be called with new (x, y) coordinates
                         to evaluate the interpolated perturbation value at those points.
    """
    return RBFInterpolator(params.x, params.z, kernel='cubic', smoothing=10)


def _generate_fault_displacement_surface(X: NDArray, Y: NDArray, params: DisplacementParams) -> NDArray:
    """
    Generates the displacement surface for a fault at z=0.

    This function calculates the displacement at z=0 for each (x, y) point by creating an ellipse on the fault plane.

    Args:
        X (NDArray): Flattened array of x-coordinates in the fault's coordinate system.
        Y (NDArray): Flattened array of y-coordinates in the fault's coordinate system.
        params (DisplacementParams): Parameters for the displacement function.

    Returns:
        NDArray: The displacement d_xy at each point.
    """

    # Calculate r(x, y) surface
    r_xy = np.sqrt((X / params.lx) ** 2 + (Y / params.ly) ** 2)
    r_xy = np.minimum(r_xy, 1)  # remove out of range points.

    # Calculate d(x,y) surface (d for displacement)
    d_xy = np.sqrt(((1 + r_xy) ** 2) / 4 - r_xy ** 2)
    d_xy *= 2 * params.d_max * (1 - r_xy)

    return d_xy


def _generate_fault_alpha_factor(X: NDArray, Z: NDArray, fx: RBFInterpolator, params: AlphaFactorParams,
                            ) -> tuple[NDArray, NDArray]:
    """
    Generate the α factor for shift along the y-axis in the fault's coordinate system.
    In contrast to the paper, this alpha also contains the multiplication by λ and (λ - 1).

    Args:
        X (NDArray): Flattened array of x-coordinates in the fault's coordinate system.
        Z (NDArray): Flattened array of z-coordinates in the fault's coordinate system.
        fx (RBFInterpolator): Interpolator object for calculating f(x) - the perturbed surface.
        params (AlphaFactorParams): Parameters for the alpha factor calculation.

    Returns:
        tuple[NDArray, NDArray, NDArray]:
            - alpha_x  (NDArray): The alpha factor of each point.
            - f_x      (NDArray): The interpolated f(x) values for each point.
            - fault_idx (NDArray): The indexes of the points that (almost) on the fault surface.
    """

    # Calculate α(x, z)
    f_x = fx(X[:, np.newaxis])  # (n_points)


    alpha = Z - f_x
    diff_z_lt_0 = alpha < 0

    fault_idx = alpha < 1  # |Z - f_x| < 1 ⇔ the point is on/near the fault surface

    alpha = np.maximum(1 - np.abs(alpha) / params.gamma, 0) ** 2  # α = max(1 - |Z - f_x| / γ, 0) ** 2
    alpha[~diff_z_lt_0] *= params.lam  # α[Z >= f_x] = λ * (max(1 - |Z - f_x| / γ, 0)) ** 2
    alpha[diff_z_lt_0] *= (params.lam - 1)  # α[Z < f_x] = (λ - 1) * (max(1 - |Z - f_x| / γ, 0)) ** 2

    return alpha, f_x, fault_idx


def _generate_fault_x_shift(X: NDArray, Y: NDArray, Z: NDArray,
                            fx: RBFInterpolator, params: FaultShiftParams) \
                                -> tuple[NDArray, NDArray, NDArray]:
    """
    Generate the shifts along the y-axis due to a fault.
    This function combines the fault displacement surface and the alpha factor
    to calculate the total y-shift for each point.

    Args:
        X (NDArray): Flattened array of x-coordinates in the fault's coordinate system.
        Y (NDArray): Flattened array of y-coordinates in the fault's coordinate system.
        Z (NDArray): Flattened array of z-coordinates in the fault's coordinate system.
        fx (RBFInterpolator): Interpolator object for calculating f(x) - the perturbed surface.
        params (FaultShiftParams): Parameters for the fault shift calculation.

    Returns:
        tuple[NDArray, NDArray, NDArray]:
            - y_shift    (NDArray): The shift along the y-axis for each point.
            - f_x        (NDArray): The interpolated f(x) values
            - fault_idx  (NDArray): Boolean mask of points meeting minimum displacement
    """
    # Calculate the shift
    d_xy = _generate_fault_displacement_surface(X, Y, params.displacement)
    alpha_xz, f_x, fault_idx = _generate_fault_alpha_factor(X, Z, fx, params.alpha_factor)
    d_xy *= alpha_xz

    fault_idx &= (np.abs(d_xy) >= 1)
    return d_xy, f_x, fault_idx


def _generate_fault_z_shift(shifted_X: NDArray, fx: RBFInterpolator, f_x: NDArray) -> NDArray:
    """
    Generate the shifts along the z-axis in the fault's coordinate system.
    The z-shift is calculated as: shift_z = fx(X, Y) - fx(X+shift_X, Y)

    Args:
        shifted_X (NDArray): Flattened array of x-coordinates after the y-shift.
        fx (RBFInterpolator): Interpolator object for calculating f(x) - the perturbed surface.
        f_x (NDArray): The interpolated f(x) values for the original coordinates.

    Returns:
        NDArray: The shift along the z-axis
    """
    shift_z = fx(shifted_X[:, np.newaxis])
    shift_z -= f_x
    return shift_z


def generate_and_apply_fault_shift(rng: np.random.Generator, points: NDArray) -> NDArray:
    params = FaultShiftParams.generate(rng, points[0])
    X, Y, Z = points
    fx = _generate_perturb_interpolator(params.perturb)

    x_shift, f_x, fault_idx = _generate_fault_x_shift(*points, fx=fx, params=params)

    X += x_shift
    z_shift = _generate_fault_z_shift(shifted_X=X, fx=fx, f_x=f_x)
    Z += z_shift
    return fault_idx


# endregion: Shift

def generate_random_faults(rng: np.random.Generator) -> tuple[NDArray, list[NDArray]]:
    """
    Generate a sequence of random fault transformations and apply them to the coordinate grid.

    Returns:
        tuple[NDArray, list[NDArray]]:
            - points (NDArray): Transformed coordinates.
            - faults_idx (list[NDArray]): List of fault voxel indices per fault.
    """
    points = create_cube_indexes(add_y=True)
    faults_idx = []

    prev_coords_params = FaultCoordinatesParams(t_shift=np.zeros(3), R_matrix=np.eye(3))
    n_faults = rng.integers(0, 3)
    for _ in range(n_faults):
        # Generate affine transformation params
        coords_params = FaultCoordinatesParams.generate(rng)
        t = coords_params.R_matrix @ (prev_coords_params.t_shift - coords_params.t_shift)
        R = coords_params.R_matrix @ prev_coords_params.R_matrix.T
        points = apply_transform(points=points, R_mat=R, t_vec=t)

        # Generate fault
        curr_fault_mask = generate_and_apply_fault_shift(rng, points=points)
        curr_faults_idx = np.nonzero(curr_fault_mask)[0]
        if len(curr_faults_idx) > 0:
            faults_idx.append(curr_faults_idx)

        prev_coords_params = coords_params

    points = apply_transform(points=points, R_mat=prev_coords_params.R_matrix.T, t_vec=prev_coords_params.t_shift)

    points = points[[0, 2]]  # remove the redundant y axis

    return points, faults_idx


def generate_and_apply_faults(rng: np.random.Generator, slices: list[NDArray]) -> tuple[list[NDArray], list[NDArray]]:
    """
    Generate random fault transformations and resample each input cube at the transformed coordinates.

    Args:
        rng (np.random.Generator): Random number generator for reproducible fault generation.
        slices (list[NDArray]): List of 2D arrays to be faulted, each with shape GEN_SHAPE.

    Returns:
        tuple[list[NDArray], list[NDArray]]:
            - faulted_slices (list[NDArray]): Slices sampled at the transformed coordinates
            - faults_idx    (list[NDArray]): List of pixel indices (per fault) affected during shifting
    """

    points, faults_idx = generate_random_faults(rng)
    axes = tuple([np.arange(s, dtype=float) for s in GEN_SHAPE])

    faulted_cubes = []
    for cube in slices:
        interpolator = RegularGridInterpolator(axes, cube, bounds_error=False, fill_value=0)
        faulted_cubes.append(interpolator(points.T).reshape(GEN_SHAPE))

    orig_points = create_cube_indexes(add_y=False).astype(int)
    faults_idx = [orig_points[:, idx].T for idx in faults_idx]


    return faulted_cubes, faults_idx
