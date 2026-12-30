"""Small analytic polynomial spherical yaw-moment prototype for Step 9.

Only global yaw is a nuisance: elevation and relative azimuth are preserved.
The basis P_l(z)*(x-iy)^m is polynomial and smooth on the whole sphere,
including its poles. It is not a normalized spherical-harmonic basis.
Input feature values are held fixed under a coordinate yaw. A vision encoder or
positional encoder may itself change its values after panorama reprojection, so
this module makes no end-to-end invariance or descriptor-completeness claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SphericalMoments:
    """Area-normalized moments with axes [channel, elevation order, azimuth m]."""

    values: np.ndarray
    observed_area: float
    declared_area: float

    @property
    def coverage(self) -> float:
        return self.observed_area / self.declared_area

    @property
    def content(self) -> np.ndarray:
        """The l=0, m=0 weighted mean of each observed feature channel."""
        return self.values[:, 0, 0].real.copy()

    def get(self, channel: int, elevation_order: int, azimuth_order: int) -> complex:
        """Negative m follows conjugate symmetry for real input features."""
        if (not all(isinstance(v, (int, np.integer)) for v in
                    (channel, elevation_order, azimuth_order))
                or not 0 <= channel < self.values.shape[0]
                or not 0 <= elevation_order < self.values.shape[1]
                or not abs(azimuth_order) < self.values.shape[2]):
            raise IndexError("moment index outside the computed order range")
        value = self.values[channel, elevation_order, abs(azimuth_order)]
        return complex(value.conjugate() if azimuth_order < 0 else value)


def erp_cell_weights(
    longitude_edges: np.ndarray, latitude_edges: np.ndarray
) -> np.ndarray:
    """Exact ERP cell solid angles, shape [latitude row, longitude column].

    Longitude edges must be increasing in an unwrapped interval of width <= 2pi;
    its start is arbitrary. Latitude is elevation, increasing south to north.
    """
    lon = np.asarray(longitude_edges, dtype=np.float64)
    lat = np.asarray(latitude_edges, dtype=np.float64)
    if lon.ndim != 1 or lat.ndim != 1 or len(lon) < 2 or len(lat) < 2:
        raise ValueError("ERP edges must be one-dimensional with at least two entries")
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise ValueError("ERP edges must be finite")
    dlon = np.diff(lon)
    if np.any(dlon <= 0) or lon[-1] - lon[0] > 2 * np.pi + 1e-12:
        raise ValueError("longitude edges must increase over at most one turn")
    if np.any(np.diff(lat) <= 0) or lat[0] < -np.pi / 2 or lat[-1] > np.pi / 2:
        raise ValueError("latitude edges must increase within [-pi/2, pi/2]")
    return np.diff(np.sin(lat))[:, None] * dlon[None, :]


def spherical_moments(
    longitude: np.ndarray,
    latitude: np.ndarray,
    solid_angle: np.ndarray,
    features: np.ndarray,
    *,
    max_elevation_order: int,
    max_azimuth_order: int,
    observed: np.ndarray | None = None,
    declared_area: float = 4 * np.pi,
) -> SphericalMoments:
    """Compute a[c,l,m] = sum(w*f_c*P_l(z)*(x-iy)^m)/A_obs.

    Here x=cos(theta)cos(phi), y=cos(theta)sin(phi), z=sin(theta).
    Under phi -> phi+delta, each moment gains exp(-im*delta). The basis
    polynomial has degree l+m and vanishes at either pole for m>0.

    ``observed=False`` means unknown, never zero-valued content. Such feature rows
    may contain NaN and are excluded from both numerator and observed area.
    The caller declares the intended support area; coverage is A_obs/A_declared.
    An incomplete panorama is not extrapolated to a full-sphere descriptor.
    Complexity is O(N*C*(L+1)*(M+1)); no pairwise ray matrix is constructed.
    """
    phi = np.asarray(longitude, dtype=np.float64)
    theta = np.asarray(latitude, dtype=np.float64)
    weight = np.asarray(solid_angle, dtype=np.float64)
    field = np.asarray(features, dtype=np.float64)
    if phi.ndim != 1 or theta.shape != phi.shape or weight.shape != phi.shape:
        raise ValueError("longitude, latitude and solid_angle must be matching vectors")
    if field.ndim != 2 or field.shape[0] != len(phi) or field.shape[1] < 1:
        raise ValueError("features must have shape [rays, channels]")
    if not isinstance(max_elevation_order, int) or max_elevation_order < 0:
        raise ValueError("max_elevation_order must be a nonnegative integer")
    if not isinstance(max_azimuth_order, int) or max_azimuth_order < 0:
        raise ValueError("max_azimuth_order must be a nonnegative integer")
    if max_elevation_order > 32 or max_azimuth_order > 32:
        raise ValueError("prototype order cap is 32 on each axis")
    mask = np.ones(len(phi), dtype=bool) if observed is None else np.asarray(observed)
    if mask.shape != phi.shape or mask.dtype != np.bool_:
        raise ValueError("observed must be a Boolean vector matching the rays")
    if not np.all(np.isfinite(phi)) or not np.all(np.isfinite(theta)):
        raise ValueError("ray coordinates must be finite")
    if np.any(np.abs(theta) > np.pi / 2 + 1e-12):
        raise ValueError("latitude is elevation within [-pi/2, pi/2]")
    if not np.all(np.isfinite(weight)) or np.any(weight < 0):
        raise ValueError("solid angles must be finite and nonnegative")
    if not np.all(np.isfinite(field[mask])):
        raise ValueError("observed features must be finite")
    if not np.isfinite(declared_area) or declared_area <= 0:
        raise ValueError("declared_area must be finite and positive")
    area = float(np.sum(weight[mask], dtype=np.float64))
    if area <= 0 or area > declared_area * (1 + 1e-12):
        raise ValueError("observed area must be positive and within declared area")

    phi = phi[mask]
    theta = theta[mask]
    z = np.sin(theta)
    radius = np.cos(theta)
    radius[np.abs(theta) == np.pi / 2] = 0.0
    xy = radius * (np.cos(phi) - 1j * np.sin(phi))
    weighted = field[mask] * weight[mask, None] / area
    out = np.empty((field.shape[1], max_elevation_order + 1,
                    max_azimuth_order + 1), dtype=np.complex128)
    for ell in range(max_elevation_order + 1):
        coefficients = np.zeros(ell + 1, dtype=np.float64)
        coefficients[ell] = 1
        vertical = np.polynomial.legendre.legval(z, coefficients)
        elevated = weighted * vertical[:, None]
        azimuth = np.ones(len(xy), dtype=np.complex128)
        for m in range(max_azimuth_order + 1):
            out[:, ell, m] = elevated.T @ azimuth
            azimuth *= xy
    return SphericalMoments(out, area, float(declared_area))


def cross_spectrum(
    moments: SphericalMoments, first: tuple[int, int, int],
    second: tuple[int, int, int]
) -> complex:
    """Yaw-invariant cross-channel/elevation product retaining relative phase."""
    if first[2] != second[2]:
        raise ValueError("cross-spectrum terms must have the same azimuth order")
    return moments.get(*first) * moments.get(*second).conjugate()


def bispectrum(
    moments: SphericalMoments, first: tuple[int, int, int],
    second: tuple[int, int, int], third: tuple[int, int, int]
) -> complex:
    """Selected yaw-invariant triple product retaining relative Fourier phase."""
    if first[2] + second[2] != third[2]:
        raise ValueError("bispectrum azimuth orders must satisfy m+n=k")
    return (moments.get(*first) * moments.get(*second)
            * moments.get(*third).conjugate())
