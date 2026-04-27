from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def wrap_angle(x: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def make_random_theta(shape: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Random initial phase field."""
    return rng.uniform(-np.pi, np.pi, size=shape).astype(np.float64)


def periodic_laplacian(theta: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Periodic nearest-neighbor Laplacian in arbitrary dimension."""
    lap = np.zeros_like(theta)
    for ax in range(theta.ndim):
        lap += np.roll(theta, +1, axis=ax)
        lap += np.roll(theta, -1, axis=ax)
        lap -= 2.0 * theta
    return lap / (dx * dx)


def order_parameter(theta: np.ndarray) -> Tuple[float, float]:
    """Global Kuramoto-like order parameter."""
    z = np.exp(1j * theta)
    mean_z = z.mean()
    return float(np.abs(mean_z)), float(np.angle(mean_z))


def gradient_energy(theta: np.ndarray) -> float:
    """Dimensionless gradient-energy proxy using wrapped nearest-neighbor differences."""
    energy = 0.0
    for ax in range(theta.ndim):
        dtheta = wrap_angle(np.roll(theta, -1, axis=ax) - theta)
        energy += np.mean(dtheta**2)
    return float(energy)


def kinetic_energy(v: np.ndarray) -> float:
    """Dimensionless kinetic-energy proxy."""
    return float(np.mean(v**2))


def correlator_1d(theta: np.ndarray, max_r: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """C(r) = < cos(theta_{i+r} - theta_i) > for 1D fields."""
    if theta.ndim != 1:
        raise ValueError("correlator_1d requires a 1D field.")
    n = theta.shape[0]
    if max_r is None:
        max_r = n // 2
    rs = np.arange(max_r + 1)
    values = np.zeros_like(rs, dtype=np.float64)
    for r in rs:
        values[r] = np.mean(np.cos(np.roll(theta, -r) - theta))
    return rs, values


def correlator_axis_avg(theta: np.ndarray, max_r: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-averaged correlator for 2D or 3D fields."""
    ndim = theta.ndim
    min_length = min(theta.shape)
    if max_r is None:
        max_r = min_length // 2
    rs = np.arange(max_r + 1)
    values = np.zeros_like(rs, dtype=np.float64)

    for r in rs:
        samples = []
        for ax in range(ndim):
            samples.append(np.mean(np.cos(np.roll(theta, -r, axis=ax) - theta)))
        values[r] = np.mean(samples)
    return rs, values


def coherence_length_from_correlator(
    r: np.ndarray,
    correlator: np.ndarray,
    threshold: float = np.exp(-1),
) -> float:
    """First-crossing coherence length estimate."""
    below = np.where(correlator < threshold)[0]
    if len(below) == 0:
        return float(r[-1])
    return float(r[below[0]])


@dataclass
class AxionModel:
    """
    Dimensionless / semi-dimensionless model for exploratory numerics.

    Evolution variable:
        u = ln(Ti / T), so T(u) = Ti * exp(-u)

    Radiation domination:
        H(T) = H_ref * (T / T_ref)^2
        a(T) ∝ 1 / T

    Full equation in u:
        theta_u = v
        v_u = -v + kappa(u) Lap(theta) - mu2(u) sin(theta)

    where
        kappa(u) = 1 / (a^2 H^2)
        mu2(u)   = (m_a / H)^2
    """

    Ti: float = 5.0
    T0: float = 0.15
    m0: float = 1e-19
    n: float = 4.0
    H_ref: float = 1.0
    T_ref: float = 1.0
    dx: float = 1.0

    def T_of_u(self, u: float) -> float:
        return self.Ti * np.exp(-u)

    def H(self, T: float) -> float:
        return self.H_ref * (T / self.T_ref) ** 2

    def a(self, T: float) -> float:
        return self.T_ref / T

    def m_a(self, T: float) -> float:
        if T >= self.T0:
            return self.m0 * (T / self.T0) ** (-self.n)
        return self.m0

    def mu(self, u: float) -> float:
        temperature = self.T_of_u(u)
        return self.m_a(temperature) / self.H(temperature)

    def mu2(self, u: float) -> float:
        value = self.mu(u)
        return value * value

    def kappa(self, u: float) -> float:
        temperature = self.T_of_u(u)
        scale_factor = self.a(temperature)
        hubble = self.H(temperature)
        return 1.0 / (scale_factor * scale_factor * hubble * hubble)


def rhs_full(
    u: float,
    theta: np.ndarray,
    v: np.ndarray,
    model: AxionModel,
) -> Tuple[np.ndarray, np.ndarray]:
    lap = periodic_laplacian(theta, dx=model.dx)
    dtheta = v
    dv = -v + model.kappa(u) * lap - model.mu2(u) * np.sin(theta)
    return dtheta, dv


def rhs_overdamped(u: float, theta: np.ndarray, model: AxionModel) -> np.ndarray:
    lap = periodic_laplacian(theta, dx=model.dx)
    return model.kappa(u) * lap - model.mu2(u) * np.sin(theta)


def rk4_step_full(
    u: float,
    du: float,
    theta: np.ndarray,
    v: np.ndarray,
    model: AxionModel,
) -> Tuple[np.ndarray, np.ndarray]:
    k1_theta, k1_v = rhs_full(u, theta, v, model)

    k2_theta, k2_v = rhs_full(
        u + 0.5 * du,
        theta + 0.5 * du * k1_theta,
        v + 0.5 * du * k1_v,
        model,
    )

    k3_theta, k3_v = rhs_full(
        u + 0.5 * du,
        theta + 0.5 * du * k2_theta,
        v + 0.5 * du * k2_v,
        model,
    )

    k4_theta, k4_v = rhs_full(
        u + du,
        theta + du * k3_theta,
        v + du * k3_v,
        model,
    )

    theta_new = theta + (du / 6.0) * (k1_theta + 2 * k2_theta + 2 * k3_theta + k4_theta)
    v_new = v + (du / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
    theta_new = wrap_angle(theta_new)
    return theta_new, v_new


def rk4_step_overdamped(u: float, du: float, theta: np.ndarray, model: AxionModel) -> np.ndarray:
    k1 = rhs_overdamped(u, theta, model)
    k2 = rhs_overdamped(u + 0.5 * du, theta + 0.5 * du * k1, model)
    k3 = rhs_overdamped(u + 0.5 * du, theta + 0.5 * du * k2, model)
    k4 = rhs_overdamped(u + du, theta + du * k3, model)
    theta_new = theta + (du / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    theta_new = wrap_angle(theta_new)
    return theta_new


def run_simulation(
    shape: Tuple[int, ...] = (1024,),
    model: Optional[AxionModel] = None,
    u_max: float = 8.0,
    du: float = 1e-3,
    seed: int = 0,
    overdamped: bool = False,
    store_every: int = 50,
    snapshot_every: int = 500,
    compute_correlator: bool = False,
    correlator_max_r: Optional[int] = None,
) -> Dict[str, object]:
    """Run one simulation and return time series plus final fields."""
    if model is None:
        model = AxionModel()

    rng = np.random.default_rng(seed)
    theta = make_random_theta(shape, rng)
    v = np.zeros_like(theta)
    nsteps = int(np.ceil(u_max / du))

    hist = {
        "u": [],
        "T": [],
        "mu": [],
        "R": [],
        "Psi": [],
        "Egrad": [],
        "Ekin": [],
        "xi": [],
        "snapshot_u": [],
        "snapshots": [],
    }

    for step in range(nsteps + 1):
        u = step * du

        if step % store_every == 0:
            order, phase = order_parameter(theta)
            hist["u"].append(u)
            hist["T"].append(model.T_of_u(u))
            hist["mu"].append(model.mu(u))
            hist["R"].append(order)
            hist["Psi"].append(phase)
            hist["Egrad"].append(gradient_energy(theta))
            hist["Ekin"].append(0.0 if overdamped else kinetic_energy(v))

            if compute_correlator:
                if theta.ndim == 1:
                    radius, corr = correlator_1d(theta, max_r=correlator_max_r)
                else:
                    radius, corr = correlator_axis_avg(theta, max_r=correlator_max_r)
                hist["xi"].append(coherence_length_from_correlator(radius, corr))
            else:
                hist["xi"].append(np.nan)

        if step % snapshot_every == 0:
            hist["snapshot_u"].append(u)
            hist["snapshots"].append(theta.copy())

        if step == nsteps:
            break

        if overdamped:
            theta = rk4_step_overdamped(u, du, theta, model)
        else:
            theta, v = rk4_step_full(u, du, theta, v, model)

    for key in ["u", "T", "mu", "R", "Psi", "Egrad", "Ekin", "xi", "snapshot_u"]:
        hist[key] = np.array(hist[key], dtype=np.float64)

    hist["final_theta"] = theta
    hist["final_v"] = v
    hist["shape"] = shape
    hist["overdamped"] = overdamped
    hist["seed"] = seed
    hist["model"] = model
    return hist


def find_u_osc(u: np.ndarray, mu: np.ndarray, target: float = 3.0) -> float:
    """Estimate u_osc from mu(u)=target by first crossing."""
    idx = np.where(mu >= target)[0]
    if len(idx) == 0:
        return np.nan
    return float(u[idx[0]])


def value_at_u(u: np.ndarray, y: np.ndarray, u0: float) -> float:
    """Nearest-sample value."""
    if np.isnan(u0):
        return np.nan
    index = np.argmin(np.abs(u - u0))
    return float(y[index])


def find_u_coh_from_R(u: np.ndarray, R: np.ndarray, threshold: float = 0.5) -> float:
    """First time where R crosses a chosen threshold."""
    idx = np.where(R >= threshold)[0]
    if len(idx) == 0:
        return np.nan
    return float(u[idx[0]])
