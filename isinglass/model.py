"""Random Field Ising Model dynamics on the GPU (PyTorch/CUDA).

Hamiltonian
    H = -J Σ_<ij> s_i s_j - Σ_i h_i s_i - H_ext Σ_i s_i,   with h_i ~ N(0, Δ).

Three dynamics are provided:

* :func:`avalanche` — T = 0 field ramp. Spins start all-down and the external
  field H_ext is ramped upward; each step is relaxed to the unique metastable
  state reached from below via synchronous down→up flips. Because the ferromagnetic process is monotone,
  the no-passing (Middleton) theorem guarantees the fixed point is independent
  of update order. The bursts of flips between field steps are the avalanches
  (Barkhausen crackling), and each site records log(1 + n), with n the number
  of spins flipped in its field step (simultaneous avalanches are pooled).

* :func:`thermal` — finite-temperature Metropolis Monte Carlo, vectorized on the
  checkerboard sublattice. Δ = 0 and T = T_c ≈ 2.269 reproduces the clean 2D
  Ising critical point; Δ > 0 pins and roughens the domain walls (Imry–Ma
  disorder in d = 2).

* :func:`ea` — Edwards–Anderson random-bond Ising model: quenched Gaussian
  couplings J_ij = J0 + N(0, σ) instead of a random field. Metropolis Monte
  Carlo on the checkerboard; J0 > 0 gives domain walls, J0 = 0 the pure spin
  glass.

The quenched fields can be spatially correlated (``correlation > 0``): white
noise pins individual sites and renders as salt-and-pepper speckle, while a
correlated field produces the larger, organic domains that read as art.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .filters import gaussian_blur

T_C = 2.0 / math.log(1.0 + math.sqrt(2.0))  # ≈ 2.269185


def _neighbor_sum(s: torch.Tensor) -> torch.Tensor:
    """Sum of the 4 nearest neighbours (periodic BC) via torch.roll."""
    return (
        torch.roll(s, 1, 0)
        + torch.roll(s, -1, 0)
        + torch.roll(s, 1, 1)
        + torch.roll(s, -1, 1)
    )


def _neighbor_sum_ea(
    s: torch.Tensor, jr: torch.Tensor, jd: torch.Tensor
) -> torch.Tensor:
    """Weighted sum of the 4 nearest neighbours with per-bond couplings.

    ``jr[i, j]`` couples ``(i, j)`` to ``(i, j + 1)`` and ``jd[i, j]`` couples
    ``(i, j)`` to ``(i + 1, j)``; the periodic left/up bonds are the rolls of
    ``jr``/``jd`` by one site in the opposite direction.
    """
    return (
        jr * torch.roll(s, -1, 1)
        + torch.roll(jr, 1, 1) * torch.roll(s, 1, 1)
        + jd * torch.roll(s, -1, 0)
        + torch.roll(jd, 1, 0) * torch.roll(s, 1, 0)
    )


def _parity_masks(
    shape: tuple[int, int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkerboard parity masks for synchronous sublattice updates."""
    H, W = shape
    if H % 2 or W % 2:
        # Across an odd periodic seam two neighbours share a parity and would
        # flip together, which breaks detailed balance.
        raise ValueError(f"checkerboard updates need even lattice sides, got {H}x{W}")
    grid = (
        torch.arange(H, device=device)[:, None]
        + torch.arange(W, device=device)[None, :]
    )
    even = grid % 2 == 0
    return even, ~even


def _correlated_noise(
    shape: tuple[int, int],
    correlation: float,
    seed: int,
    unit_std: bool = True,
) -> torch.Tensor:
    """Gaussian random field with correlation length ``correlation`` (in cells).

    Generated on CPU so it is deterministic across devices; the caller moves it
    to the compute device.  With ``unit_std`` the result has standard deviation
    one, so the physical width can be applied afterwards.
    """
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn(shape, generator=gen, dtype=torch.float32)
    if correlation > 0:
        h = gaussian_blur(h, correlation)
    if unit_std:
        std = float(h.std())
        if std > 1e-8:
            h = h / std
    return h


def _dynamics_generator(seed: int, device: torch.device) -> torch.Generator:
    """RNG for the initial spins and the Metropolis draws.

    The quenched disorder always comes from a CPU generator seeded with
    ``seed``. On CPU the dynamics would replay that very stream and start from
    spins correlated with the field, so it gets its own. CUDA uses a different
    algorithm and is already independent.
    """
    if device.type == "cpu":
        seed += 0x5EED1E55
    return torch.Generator(device=device).manual_seed(seed)


def _quenched_field(
    shape: tuple[int, int],
    disorder: float,
    correlation: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    h = _correlated_noise(shape, correlation, seed)
    return (h * disorder).to(device)


def _beta_map(
    shape: tuple[int, int],
    temperature: float,
    gradient: float,
    device: torch.device,
) -> float | torch.Tensor:
    """Inverse temperature, optionally varying linearly across the frame."""
    if abs(gradient) < 1e-9:
        return 1.0 / temperature
    H, W = shape
    x = torch.linspace(-0.5, 0.5, W, device=device)
    T = temperature * (1.0 + gradient * x).clamp(min=0.05)
    return (1.0 / T).view(1, W).expand(H, W)


def _focus_field(
    shape: tuple[int, int],
    strength: float,
    radius: float,
    center: tuple[float, float],
    device: torch.device,
) -> torch.Tensor | None:
    """Smooth external-field blob used as a compositional focal point."""
    if abs(strength) < 1e-9:
        return None
    H, W = shape
    y = torch.linspace(0.0, 1.0, H, device=device).view(H, 1)
    x = torch.linspace(0.0, 1.0, W, device=device).view(1, W)
    cx, cy = center
    r = max(float(radius), 0.02)
    g = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * r * r))
    return strength * g


def _metropolis(
    s: torch.Tensor,
    local_field: Callable[[torch.Tensor], torch.Tensor],
    beta: float | torch.Tensor,
    even: torch.Tensor,
    odd: torch.Tensor,
    gen: torch.Generator,
    sweeps: int,
) -> None:
    """Checkerboard Metropolis sweeps; mutates ``s`` in place.

    ``local_field`` maps the current spins to the per-site field
    ``Σ_j J_ij s_j + h_i + H_ext`` (i.e. excluding the ``s_i`` prefactor of dE).
    """
    shape = s.shape
    with torch.no_grad():
        for _ in range(sweeps):
            for parity in (even, odd):
                dE = 2.0 * s * local_field(s)
                r = torch.rand(shape, generator=gen, device=s.device)
                accept = (dE <= 0) | (r < torch.exp(-torch.clamp(dE, 0, None) * beta))
                flip = accept & parity
                s[flip] *= -1


def _relax(
    s: torch.Tensor,
    h: torch.Tensor,
    h_ext: float,
    j: float,
    max_iter: int,
) -> tuple[int, torch.Tensor]:
    """Zero-temperature relaxation at fixed external field; mutates ``s`` in place.

    Returns ``(num_flips, cascade_mask)`` for a single avalanche.
    """
    total = 0
    cascade = torch.zeros_like(s, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(max_iter):
            f = j * _neighbor_sum(s) + h + h_ext
            unstable = (s < 0) & (f > 0)
            if not unstable.any():
                break
            cascade |= unstable
            s[unstable] = 1.0
            total += int(unstable.sum().item())
    return total, cascade


def avalanche(
    shape: tuple[int, int],
    disorder: float,
    target_m: float,
    ramp_steps: int,
    seed: int,
    device: torch.device,
    j: float = 1.0,
    correlation: float = 0.0,
    nucleate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """T = 0 field ramp; returns the spin configuration at m ≈ ``target_m``.

    Args:
        correlation: correlation length of the quenched field, in cells. 0 is
            the original white-noise disorder, which looks like speckle.
        nucleate: start with one up-spin at the centre instead of the uniform
            down state. It seeds one cluster there; the disorder still
            nucleates others elsewhere.

    Returns:
        s:        spin configuration (float32, {-1, +1}).
        activity: log(1 + n) per flipped site, n being the flips in its field
                  step; 0 where ``s`` is still down.
    """
    if disorder <= 0:
        raise ValueError("disorder must be > 0 in avalanche mode")

    H, W = shape
    h = _quenched_field(shape, disorder, correlation, seed, device)

    s = -torch.ones((H, W), dtype=torch.float32, device=device)
    if nucleate:
        s[H // 2, W // 2] = 1.0
    activity = torch.zeros((H, W), dtype=torch.float32, device=device)

    margin = 4.0 * j + 6.0 * disorder
    h_ext = -margin
    dh = (2.0 * margin) / ramp_steps
    max_iter = H + W  # lattice diameter: safe bound for front propagation

    best_s, best_activity = s.clone(), activity.clone()
    best_err = float("inf")

    for _ in range(ramp_steps):
        h_ext += dh
        n, mask = _relax(s, h, h_ext, j, max_iter)
        if n > 0:
            activity[mask] = math.log1p(n)
        m = float(s.mean().item())
        err = abs(m - target_m)
        if err < best_err:
            best_err = err
            best_s, best_activity = s.clone(), activity.clone()
        if m >= target_m:
            break

    return best_s, best_activity


def thermal(
    shape: tuple[int, int],
    temperature: float,
    disorder: float,
    field: float,
    sweeps: int,
    seed: int,
    device: torch.device,
    j: float = 1.0,
    correlation: float = 0.0,
    temp_gradient: float = 0.0,
    focus: float = 0.0,
    focus_radius: float = 0.26,
    focus_center: tuple[float, float] = (0.5, 0.5),
) -> torch.Tensor:
    """Finite-temperature Metropolis Monte Carlo (checkerboard, GPU).

    ``temp_gradient`` varies the heat-bath temperature linearly across the
    frame: cold domains on one side, fine grain on the other.  ``focus`` adds a
    Gaussian external-field blob, a compositional focal point rather than a new
    model: it grows one large domain whose wall becomes the subject.

    Returns:
        s: final spin configuration (float32, {-1, +1}).
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use avalanche mode for T = 0")

    H, W = shape
    gen = _dynamics_generator(seed, device)
    h = _quenched_field(shape, disorder, correlation, seed, device)
    bias = _focus_field(shape, focus, focus_radius, focus_center, device)

    s = (torch.rand((H, W), generator=gen, device=device) < 0.5).float() * 2 - 1

    even, odd = _parity_masks((H, W), device)
    beta = _beta_map(shape, temperature, temp_gradient, device)
    _metropolis(
        s,
        lambda s: j * _neighbor_sum(s) + h + field + (bias if bias is not None else 0.0),
        beta,
        even,
        odd,
        gen,
        sweeps,
    )
    return s


def ea(
    shape: tuple[int, int],
    temperature: float,
    j0: float,
    j_sigma: float,
    field: float,
    sweeps: int,
    seed: int,
    device: torch.device,
    correlation: float = 0.0,
    focus: float = 0.0,
    focus_radius: float = 0.26,
    focus_center: tuple[float, float] = (0.5, 0.5),
) -> torch.Tensor:
    """Edwards–Anderson random-bond Ising model (finite-T Metropolis, checkerboard).

    Quenched Gaussian couplings ``J_ij = J0 + N(0, σ)`` on every
    nearest-neighbour bond. ``J0 > 0`` is the random-bond ferromagnet — clean
    Ising at ``σ = 0``, domain walls roughened by bond disorder for ``σ > 0`` —
    while ``J0 = 0`` recovers the pure Edwards–Anderson spin glass (the
    finite-dimensional cousin of Sherrington–Kirkpatrick), which has no
    finite-temperature transition in 2D and therefore no ordered domains.

    Frustration (not a random field) is the source of disorder, so there is no
    no-passing theorem and only thermal dynamics apply.

    Returns:
        s: final spin configuration (float32, {-1, +1}).
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    H, W = shape
    gen = _dynamics_generator(seed, device)

    jr = j0 + j_sigma * _correlated_noise(shape, correlation, seed + 1)
    jd = j0 + j_sigma * _correlated_noise(shape, correlation, seed + 2)
    jr = jr.to(device)
    jd = jd.to(device)

    s = (torch.rand((H, W), generator=gen, device=device) < 0.5).float() * 2 - 1

    even, odd = _parity_masks((H, W), device)
    beta = 1.0 / temperature
    bias = _focus_field(shape, focus, focus_radius, focus_center, device)
    _metropolis(
        s,
        lambda s: _neighbor_sum_ea(s, jr, jd) + field + (bias if bias is not None else 0.0),
        beta,
        even,
        odd,
        gen,
        sweeps,
    )
    return s
