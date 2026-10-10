"""Normalized DLT homography estimation and inverse bilinear warping."""

from __future__ import annotations

import numpy as np

from src.core.validation import validate_image_array


class HomographyError(ValueError):
    """Raised when a homography or warp request is invalid."""


def _as_points(points: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise HomographyError(f"{name} must have shape (N, 2)")
    if array.shape[0] < 4:
        raise HomographyError(f"{name} must contain at least four points")
    if not np.isfinite(array).all():
        raise HomographyError(f"{name} must contain only finite values")
    return array


def _normalization_transform(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance <= np.finfo(np.float64).eps:
        raise HomographyError("point configuration has no spatial extent")
    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    normalized = (transform @ homogeneous.T).T[:, :2]
    return normalized, transform


def estimate_homography(source_points: np.ndarray, destination_points: np.ndarray) -> np.ndarray:
    """Estimate a source-to-destination homography using normalized DLT."""

    source = _as_points(source_points, "source_points")
    destination = _as_points(destination_points, "destination_points")
    if source.shape != destination.shape:
        raise HomographyError("source and destination point arrays must have equal shape")

    source_normalized, source_transform = _normalization_transform(source)
    destination_normalized, destination_transform = _normalization_transform(destination)

    rows: list[list[float]] = []
    for (x, y), (u, v) in zip(source_normalized, destination_normalized, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    system = np.asarray(rows, dtype=np.float64)
    if np.linalg.matrix_rank(system) < 8:
        raise HomographyError("point configuration is degenerate")

    _, _, right_vectors = np.linalg.svd(system)
    normalized_homography = right_vectors[-1].reshape(3, 3)
    homography = (
        np.linalg.inv(destination_transform)
        @ normalized_homography
        @ source_transform
    )
    scale = homography[2, 2]
    if abs(scale) > np.finfo(np.float64).eps:
        homography /= scale
    else:
        norm = np.linalg.norm(homography)
        if norm <= np.finfo(np.float64).eps:
            raise HomographyError("estimated homography has zero magnitude")
        homography /= norm
    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) <= 1e-14:
        raise HomographyError("estimated homography is singular or non-finite")
    return homography


def project_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Project 2-D points through a source-to-destination homography."""

    array = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(homography, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise HomographyError("points must have shape (N, 2)")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise HomographyError("homography must be a finite 3x3 matrix")
    homogeneous = np.column_stack((array, np.ones(len(array), dtype=np.float64)))
    projected = (matrix @ homogeneous.T).T
    denominator = projected[:, 2]
    if np.any(np.abs(denominator) <= np.finfo(np.float64).eps):
        raise HomographyError("a projected point lies at infinity")
    return projected[:, :2] / denominator[:, None]


def inverse_warp_bilinear(
    image: np.ndarray,
    source_to_destination: np.ndarray,
    output_shape: tuple[int, int],
    *,
    border_value: int,
) -> np.ndarray:
    """Warp an image by inverse mapping and bilinear interpolation."""

    validate_image_array(image)
    matrix = np.asarray(source_to_destination, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise HomographyError("source_to_destination must be a finite 3x3 matrix")
    if abs(np.linalg.det(matrix)) <= 1e-14:
        raise HomographyError("source_to_destination must be invertible")
    if len(output_shape) != 2 or output_shape[0] <= 0 or output_shape[1] <= 0:
        raise HomographyError("output_shape must contain positive height and width")
    if not 0 <= border_value <= 255:
        raise HomographyError("border_value must be between 0 and 255")

    output_height, output_width = output_shape
    destination_y, destination_x = np.indices(
        (output_height, output_width), dtype=np.float64
    )
    destination = np.stack(
        (destination_x.ravel(), destination_y.ravel(), np.ones(output_height * output_width)),
        axis=0,
    )
    inverse = np.linalg.inv(matrix)
    source = inverse @ destination
    denominator = source[2]
    finite = np.abs(denominator) > np.finfo(np.float64).eps

    source_x = np.full(denominator.shape, np.nan, dtype=np.float64)
    source_y = np.full(denominator.shape, np.nan, dtype=np.float64)
    source_x[finite] = source[0, finite] / denominator[finite]
    source_y[finite] = source[1, finite] / denominator[finite]

    height, width = image.shape[:2]
    coordinate_tolerance = 1e-9
    source_x[np.abs(source_x) <= coordinate_tolerance] = 0.0
    source_y[np.abs(source_y) <= coordinate_tolerance] = 0.0
    source_x[np.abs(source_x - (width - 1)) <= coordinate_tolerance] = width - 1
    source_y[np.abs(source_y - (height - 1)) <= coordinate_tolerance] = height - 1
    contributes = (
        finite
        & (source_x > -1.0)
        & (source_x < width)
        & (source_y > -1.0)
        & (source_y < height)
    )

    channels = () if image.ndim == 2 else (image.shape[2],)
    output = np.full((output_height, output_width) + channels, border_value, dtype=np.float64)
    if not np.any(contributes):
        return output.astype(np.uint8)

    x = source_x[contributes]
    y = source_y[contributes]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = x - x0
    dy = y - y0

    def sample(sample_x: np.ndarray, sample_y: np.ndarray) -> np.ndarray:
        inside = (
            (sample_x >= 0)
            & (sample_x < width)
            & (sample_y >= 0)
            & (sample_y < height)
        )
        if image.ndim == 2:
            sampled = np.full(len(sample_x), border_value, dtype=np.float64)
        else:
            sampled = np.full(
                (len(sample_x), image.shape[2]), border_value, dtype=np.float64
            )
        sampled[inside] = image[sample_y[inside], sample_x[inside]]
        return sampled

    top_left = sample(x0, y0)
    top_right = sample(x1, y0)
    bottom_left = sample(x0, y1)
    bottom_right = sample(x1, y1)

    if image.ndim == 2:
        values = (
            top_left * (1.0 - dx) * (1.0 - dy)
            + top_right * dx * (1.0 - dy)
            + bottom_left * (1.0 - dx) * dy
            + bottom_right * dx * dy
        )
        output.ravel()[contributes] = values
    else:
        dx = dx[:, None]
        dy = dy[:, None]
        values = (
            top_left * (1.0 - dx) * (1.0 - dy)
            + top_right * dx * (1.0 - dy)
            + bottom_left * (1.0 - dx) * dy
            + bottom_right * dx * dy
        )
        output.reshape(-1, image.shape[2])[contributes] = values

    return np.clip(np.rint(output), 0, 255).astype(np.uint8)

