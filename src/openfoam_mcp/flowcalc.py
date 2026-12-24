"""Hand calculations that set up a case: Reynolds number, near-wall cell size, inlet turbulence, time step."""

from __future__ import annotations

import math

from .errors import FoamError

FLUIDS = {
    "air": {"rho": 1.2, "nu": 1.5e-5},
    "water": {"rho": 998.0, "nu": 1.0e-6},
    "mars": {"rho": 0.017, "nu": 6.5e-4},  # CO2 at ~700 Pa, ~220 K (Jezero crater)
}
_SOUND = {"air": 343.0, "water": 1482.0, "mars": 233.0}
_C_MU = 0.09


def _r(v: float) -> float:
    return float(f"{v:.4g}")


def fluid(name: str, rho: float | None, nu: float | None) -> dict[str, float]:
    """Density and kinematic viscosity of a named fluid; `rho` and `nu` override it, and define a 'custom' one."""
    if name == "custom":
        if rho is None or nu is None:
            raise FoamError("fluid='custom' needs rho and nu.")
        props = {"rho": rho, "nu": nu}
    elif name in FLUIDS:
        props = {"rho": FLUIDS[name]["rho"] if rho is None else rho, "nu": FLUIDS[name]["nu"] if nu is None else nu}
    else:
        raise FoamError(f"Unknown fluid '{name}'. Use {sorted(FLUIDS)} or 'custom'.")
    for label, value in props.items():
        _positive(label, value)
    return props


def _positive(label: str, value: float) -> None:
    if not value > 0:
        raise FoamError(f"{label} must be positive.")
    if not 1e-15 < value < 1e15:
        raise FoamError(f"{label} = {value:g} is no sensible value in SI units.")


def estimate(
    speed: float,
    length: float,
    fluid_name: str = "air",
    rho: float | None = None,
    nu: float | None = None,
    y_plus: float = 30.0,
    expansion_ratio: float = 1.2,
    intensity: float = 0.05,
    turbulence_length: float | None = None,
    viscosity_ratio: float | None = None,
    area: float | None = None,
    cell_size: float | None = None,
    courant: float = 1.0,
    internal: bool = False,
) -> dict:
    given = {"speed": speed, "length": length, "y_plus": y_plus, "courant": courant, "expansion_ratio": expansion_ratio, "intensity": intensity}
    given |= {"turbulence_length": turbulence_length, "viscosity_ratio": viscosity_ratio, "area": area, "cell_size": cell_size}
    for label, value in given.items():
        if value is not None:
            _positive(label, value)
    if expansion_ratio < 1 or intensity >= 1:
        raise FoamError("Need expansion_ratio >= 1 and intensity < 1 (0.05 means 5 %).")
    props = fluid(fluid_name, rho, nu)
    nu, rho = props["nu"], props["rho"]
    re = speed * length / nu
    q = 0.5 * rho * speed**2
    out: dict = {
        "fluid": {"name": fluid_name, "rho": rho, "nu": nu, "mu": _r(rho * nu)},
        "reynolds": _r(re),
        "dynamic_pressure_Pa": _r(q),
        "flow_through_time_s": _r(length / speed),
    }
    notes = []
    transition = 2300 if internal else 5e5
    laminar = re < transition
    out["regime"] = f"{'laminar' if laminar else 'turbulent'} (transition near Re = {transition:g} for {'pipes and ducts' if internal else 'a flat plate'})"

    # ---- wall
    if internal:
        # Fanning friction factor of a smooth pipe (Blasius up to 1e5, then Petukhov).
        cf = 16 / re if laminar else 0.0791 * re**-0.25 if re < 1e5 else (0.79 * math.log(re) - 1.64) ** -2 / 4
        delta = length / 2
    else:
        # Local values at the end of a smooth flat plate.
        cf = 0.664 / math.sqrt(re) if laminar else (2 * math.log10(re) - 0.65) ** -2.3
        delta = 4.91 * length / math.sqrt(re) if laminar else 0.37 * length * re**-0.2
    u_tau = speed * math.sqrt(cf / 2)
    centre = y_plus * nu / u_tau
    first = 2 * centre
    if first >= delta:
        layers = 1
    elif expansion_ratio == 1:
        layers = math.ceil(delta / first)
    else:
        layers = math.ceil(math.log(1 + delta * (expansion_ratio - 1) / first) / math.log(expansion_ratio))
    out["wall"] = {
        "friction_coefficient": _r(cf),
        "friction_velocity": _r(u_tau),
        "boundary_layer_thickness": _r(delta),
        "target_y_plus": y_plus,
        "first_cell_height": _r(first),
        "wall_to_first_cell_centre": _r(centre),
        "layers_to_cover_boundary_layer": layers,
        "expansion_ratio": expansion_ratio,
    }
    if not laminar and 5 < y_plus < 30:
        notes.append("y+ between 5 and 30 is the buffer layer: aim for about 1 (resolve the wall) or 30-300 (wall functions).")
    if first >= delta:
        notes.append("The first cell is as thick as the boundary layer: use a smaller y+ (about 1) at this Reynolds number.")

    # ---- inlet turbulence
    k = 1.5 * (speed * intensity) ** 2
    if viscosity_ratio is not None:
        omega = k / (viscosity_ratio * nu)
        basis = f"turbulent/laminar viscosity ratio {viscosity_ratio:g}"
        scale = math.sqrt(k) / (_C_MU**0.25 * omega)
    else:
        scale = turbulence_length or 0.07 * length
        omega = math.sqrt(k) / (_C_MU**0.25 * scale)
        basis = f"turbulence length scale {scale:.4g} m" + ("" if turbulence_length else " (0.07 x length)")
    nut = k / omega
    out["inlet_turbulence"] = {
        "intensity": intensity,
        "basis": basis,
        "k": _r(k),
        "epsilon": _r(_C_MU * k * omega),
        "omega": _r(omega),
        "nut": _r(nut),
        "nuTilda": _r(_nu_tilda(nut, nu)),
        "nut_over_nu": _r(nut / nu),
    }
    if viscosity_ratio is None and not internal and nut / nu > 100:
        notes.append(
            f"nut/nu = {nut / nu:.0f} at the inlet is high for external aerodynamics and thickens boundary layers; pass "
            "viscosity_ratio=1..10 (and a low intensity, e.g. 0.005) for a clean free stream."
        )

    # ---- time step, forces, compressibility
    if cell_size:
        out["time_step"] = {"cell_size": cell_size, "courant": courant, "deltaT": _r(courant * cell_size / speed)}
        notes.append("deltaT uses the free-stream speed; local speeds of 1.5-2 times that are common, so start lower or use adjustTimeStep.")
    if area:
        out["force_per_unit_coefficient_N"] = _r(q * area)
    if (sound := _SOUND.get(fluid_name)) and speed / sound > 0.3:
        notes.append(f"Mach number {speed / sound:.2f} > 0.3: compressibility matters, use a compressible solver.")
    out["assumptions"] = "smooth wall, zero pressure gradient; near-wall sizes are estimates, so check y+ after the first run (post_process yPlus)"
    if notes:
        out["notes"] = notes
    return out


def _nu_tilda(nut: float, nu: float) -> float:
    """Invert nut = nuTilda * fv1(nuTilda/nu) of the Spalart-Allmaras model."""
    x = max(nut / nu, 1e-12)
    chi = max(x, 1.0)
    for _ in range(60):  # Newton iterations on chi^4 = x (chi^3 + 7.1^3)
        f = chi**4 - x * (chi**3 + 7.1**3)
        chi = max(chi - f / (4 * chi**3 - 3 * x * chi**2 + 1e-30), 1e-9)
    return chi * nu
