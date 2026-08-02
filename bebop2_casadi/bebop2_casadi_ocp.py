"""CasADi/IPOPT OCP prototype using the Bebop2 Matlab aerodynamic model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

try:
    import casadi as ca
except ImportError as exc:  # pragma: no cover
    raise ImportError("CasADi is required. Install it with `pip install casadi`.") from exc


STATE_NAMES = [
    "dx", "dy", "dz",
    "vx", "vy", "vz",
    "phi", "theta", "psi",
    "p", "q", "r",
    "utau1", "utau2", "utau3", "utau4",
]
CONTROL_NAMES = ["u1", "u2", "u3", "u4"]


K_CT0 = np.array(
    [
        1.5608699335679425e-02,
        -5.5203712207002993e-02,
        6.8373739471780537e-01,
        -2.2386746543744325e00,
        3.0487551954496670e00,
        -1.5151394628763879e00,
        -1.4452997585238964e-02,
        4.5664172755604832e-01,
        -5.2451229104942632e-01,
        2.3311292320225827e-01,
        -2.5847908175511535e-02,
        4.0081035350267295e-02,
        -1.1555207086648811e-02,
        -2.2312195771809176e-03,
        -2.2536635249275513e-02,
        3.3603579143813935e-03,
    ],
    dtype=float,
)
K_CQ0 = np.array(
    [
        -2.2666283737348665e-03,
        -1.1272325229483371e-03,
        3.6755812531864369e-03,
        -1.0084483009293548e-01,
        2.2598950398682635e-01,
        -1.4625704645524937e-01,
        -3.0488011051989740e-03,
        -7.4756001696528445e-03,
        -1.1112951725382153e-01,
        1.2154218606659822e-01,
        3.3562635661743183e-03,
        3.6340289707626175e-03,
        -7.2880066350763410e-03,
        1.1629568968266250e-03,
        2.5734357204199219e-03,
        -6.8056363992066531e-04,
    ],
    dtype=float,
)
K_MODEL = {
    1: np.array([8.3830000000000005e-01, -2.8536999999999999e00], dtype=float),
    2: np.array([3.0010201085253096e-02, -8.9189122199398146e-02], dtype=float),
    3: np.array([-5.0932092901974557e-01, 3.9966451853283669e-01], dtype=float),
    4: -3.9621480670528505e-05,
    5: 2.2925907776961882e-05,
    6: 4.6444946965533518e-06,
    7: -9.6610559042848528e-07,
    8: np.array(
        [
            1.1744348774819557e-02,
            -4.9783056660455006e-04,
            1.6876894655524964e-02,
            -2.6481727161199176e-02,
            6.2434913619265037e-02,
            -4.5688818395152909e-02,
        ],
        dtype=float,
    ),
    9: np.array(
        [
            -8.4625851462271237e-02,
            2.7646286183395224e-01,
            1.0188252424024191e-01,
            -1.9418572213526053e-01,
            3.6284183800335434e-02,
            1.9786776362575691e-02,
        ],
        dtype=float,
    ),
    10: np.array(
        [
            -3.0729246620140552e-02,
            7.5908541159230708e-02,
            -1.3399020881700217e-02,
            -4.5066769504689422e-02,
            1.5521950307707686e-02,
            -5.7219661069848118e-03,
        ],
        dtype=float,
    ),
}


@dataclass(frozen=True)
class Bebop2Params:
    n: int = 100
    g: float = 9.81
    epsilon: float = 1.0
    mass: float = 0.510
    ixx: float = 0.001920
    iyy: float = 0.001850
    izz: float = 0.003340
    omega_max: float = 10000.0  # CHANGE HERE FOR 10500
    omega_min: float = 5000.0
    tau: float = 0.01  # CHANGED HERE FROM 0.04
    mx_ext: float = 0.0
    my_ext: float = 0.0 
    mz_ext: float = 0.0
    maxphi: float = 80.0 * np.pi / 180.0
    maxtheta: float = 80.0 * np.pi / 180.0
    rho: float = 1.225
    rotor_radius: float = 0.075
    arm_l: float = 0.088
    arm_b: float = 0.115
    rotor_yaw_sign: float = 1.0

    @property
    def area(self) -> float:
        return float(np.pi * self.rotor_radius**2)

    @property
    def body_area(self) -> float:
        return float(4.0 * self.arm_b * self.arm_l)

    @property
    def rpm_to_rad_s(self) -> float:
        return float(2.0 * np.pi / 60.0)

    @property
    def hover_omega(self) -> float:
        coeff = K_CT0[0] * self.rho * self.rotor_radius**2 * self.area / self.mass
        return float((self.g / (4.0 * coeff * self.rpm_to_rad_s**2)) ** 0.5)


@dataclass(frozen=True)
class BoundaryConditions:
    initial: np.ndarray = field(default_factory=lambda: np.zeros(12))
    final: np.ndarray = field(default_factory=lambda: np.zeros(12))
    utau0: np.ndarray = field(default_factory=lambda: np.zeros(4))
    tn_guess: float = 2.0


def _as_vector(values: np.ndarray | list[float], expected: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.size != expected:
        raise ValueError(f"{name} must have {expected} values, got {vector.size}.")
    return vector


def make_boundary_conditions(
    initial: np.ndarray | list[float] | None = None,
    final: np.ndarray | list[float] | None = None,
    utau0: np.ndarray | list[float] | None = None,
    tn_guess: float = 2.0,
) -> BoundaryConditions:
    return BoundaryConditions(
        initial=np.zeros(12) if initial is None else _as_vector(initial, 12, "initial"),
        final=np.zeros(12) if final is None else _as_vector(final, 12, "final"),
        utau0=np.zeros(4) if utau0 is None else _as_vector(utau0, 4, "utau0"),
        tn_guess=float(tn_guess),
    )


def _omega_from_utau(utau1, utau2, utau3, utau4, params: Bebop2Params):
    omega1 = params.omega_min + utau1 * (params.omega_max - params.omega_min)
    omega2 = params.omega_min + utau2 * (params.omega_max - params.omega_min)
    omega3 = params.omega_min + utau3 * (params.omega_max - params.omega_min)
    omega4 = params.omega_min + utau4 * (params.omega_max - params.omega_min)
    return omega1, omega2, omega3, omega4


SMOOTH_EPS = 1e-8


def _smooth_abs(value):
    return ca.sqrt(value**2 + SMOOTH_EPS)


def _safe_sign(value):
    return value / _smooth_abs(value)


def _clip(value, low: float, high: float):
    return ca.fmin(ca.fmax(value, low), high)


def _p1n(x1, n: int, bias: bool, u):
    terms = []
    if bias:
        terms.append(u)
    terms.extend((x1**power) * u for power in range(1, n + 1))
    return terms


def _p32(x1, x2, u, bias: bool = False):
    terms = []
    if bias:
        terms.append(u)
    terms.extend([x1 * u, x1**2 * u, x1 * x2 * u, x1**3 * u, x1 * x2**2 * u, x1**2 * x2 * u])
    return terms


def _p52_ct_cq(alpha, mu):
    return [
        1.0,
        mu,
        mu**2,
        mu**3,
        mu**4,
        mu**5,
        mu * alpha,
        mu**2 * alpha,
        mu**3 * alpha,
        mu**4 * alpha,
        mu * alpha**2,
        mu**2 * alpha**2,
        mu**3 * alpha**2,
        mu * alpha**3,
        mu**2 * alpha**3,
        mu * alpha**4,
    ]


def _dot_terms(terms, coeffs: np.ndarray):
    out = 0.0
    for term, coeff in zip(terms, coeffs):
        out += float(coeff) * term
    return out


def forces_moments(vel: list, rates: list, omega_rpm: list, params: Bebop2Params):
    u, v, w = vel
    p, q, r = rates
    omega = [om * params.rpm_to_rad_s for om in omega_rpm]

    va = ca.sqrt(u**2 + v**2 + w**2 + SMOOTH_EPS)
    u_bar = u / va
    v_bar = v / va
    w_bar = w / va

    rotor_positions = [
        (params.arm_l, -params.arm_b, 0.0),
        (params.arm_l, params.arm_b, 0.0),
        (-params.arm_l, params.arm_b, 0.0),
        (-params.arm_l, -params.arm_b, 0.0),
    ]
    sl = [1.0, -1.0, -1.0, 1.0]
    sm = [1.0, 1.0, -1.0, -1.0]
    sn = [-1.0, 1.0, -1.0, 1.0]

    thrust = []
    x_forces = []
    y_forces = []
    l_moments = []
    m_moments = []
    n_moments = []

    for idx, (arm_x, arm_y, arm_z) in enumerate(rotor_positions):
        rotor_u = q * arm_z - r * arm_y + u
        rotor_v = r * arm_x - p * arm_z + v
        rotor_w = p * arm_y - q * arm_x + w
        rotor_speed = ca.sqrt(rotor_u**2 + rotor_v**2 + rotor_w**2 + SMOOTH_EPS)
        mu = rotor_speed / (omega[idx] * params.rotor_radius + SMOOTH_EPS)
        mu = _clip(mu, 0.0, 0.6)
        xy_speed = ca.sqrt(rotor_u**2 + rotor_v**2 + SMOOTH_EPS)
        alpha = ca.atan(rotor_w / xy_speed)

        dynhead = params.rho * omega[idx] ** 2 * params.rotor_radius**2
        ct = _dot_terms(_p52_ct_cq(alpha, mu), K_CT0)
        cq = _dot_terms(_p52_ct_cq(alpha, mu), K_CQ0)

        thrust_i = ct * dynhead * params.area
        thrust.append(thrust_i)
        x_forces.append(rotor_u * omega[idx] * K_MODEL[4] + sn[idx] * rotor_v * omega[idx] * K_MODEL[5])
        y_forces.append(-sn[idx] * rotor_u * omega[idx] * K_MODEL[5] + rotor_v * omega[idx] * K_MODEL[4])
        l_moments.append(sn[idx] * rotor_u * omega[idx] * K_MODEL[7] - rotor_v * omega[idx] * K_MODEL[6])
        m_moments.append(rotor_u * omega[idx] * K_MODEL[6] + sn[idx] * rotor_v * omega[idx] * K_MODEL[7])
        n_moments.append(params.rotor_yaw_sign * sn[idx] * cq * dynhead * params.area * params.rotor_radius)

    qbar_s = va**2 * params.body_area * params.rho / 2.0
    t0 = -_dot_terms(_p1n(_smooth_abs(w_bar), 2, False, qbar_s * _safe_sign(w_bar)), K_MODEL[1])
    x0 = _dot_terms(_p1n(_smooth_abs(u_bar), 2, False, qbar_s * _safe_sign(u_bar)), K_MODEL[2])
    y0 = _dot_terms(_p1n(_smooth_abs(v_bar), 2, False, qbar_s * _safe_sign(v_bar)), K_MODEL[3])
    l0 = _dot_terms(_p32(_smooth_abs(v_bar), w_bar, qbar_s * _safe_sign(v_bar)), K_MODEL[8])
    m0 = _dot_terms(_p32(_smooth_abs(u_bar), w_bar, qbar_s * _safe_sign(u_bar)), K_MODEL[9])
    n0 = _dot_terms(
        _p32(_smooth_abs(v_bar), _smooth_abs(u_bar), qbar_s * _safe_sign(v_bar) * _safe_sign(u_bar)),
        K_MODEL[10],
    )

    total_thrust = sum(thrust) + t0
    fx = sum(x_forces) + x0
    fy = sum(y_forces) + y0
    mx = sum(sl_i * params.arm_b * thrust_i for sl_i, thrust_i in zip(sl, thrust)) + l0 + sum(l_moments)
    my = sum(sm_i * params.arm_l * thrust_i for sm_i, thrust_i in zip(sm, thrust)) + m0 + sum(m_moments)
    mz = (
        sum(params.arm_b * sl_i * x_force for sl_i, x_force in zip(sl, x_forces))
        + sum(params.arm_l * sm_i * y_force for sm_i, y_force in zip(sm, y_forces))
        + sum(n_moments)
        + n0
    )

    return [fx, fy, -total_thrust], [mx, my, mz]


def dynamics(x: ca.MX, action: ca.MX, params: Bebop2Params) -> ca.MX:
    dx, dy, dz, vx, vy, vz, phi, theta, psi, p, q, r, utau1, utau2, utau3, utau4 = ca.vertsplit(x)
    u1, u2, u3, u4 = ca.vertsplit(action)

    omega1, omega2, omega3, omega4 = _omega_from_utau(utau1, utau2, utau3, utau4, params)

    d_dx = -q * dz + r * dy - vx
    d_dy = p * dz - r * dx - vy
    d_dz = -p * dy + q * dx - vz

    d_utau1 = (u1 - utau1) / params.tau
    d_utau2 = (u2 - utau2) / params.tau
    d_utau3 = (u3 - utau3) / params.tau
    d_utau4 = (u4 - utau4) / params.tau

    force_body, moment_body = forces_moments(
        vel=[vx, vy, vz],
        rates=[p, q, r],
        omega_rpm=[omega1, omega2, omega3, omega4],
        params=params,
    )
    moment_x = moment_body[0] + params.mx_ext
    moment_y = moment_body[1] + params.my_ext
    moment_z = moment_body[2] + params.mz_ext

    d_vx = -q * vz + r * vy - params.g * ca.sin(theta) + force_body[0] / params.mass
    d_vy = p * vz - r * vx + params.g * ca.cos(theta) * ca.sin(phi) + force_body[1] / params.mass
    d_vz = -p * vy + q * vx + params.g * ca.cos(theta) * ca.cos(phi) + force_body[2] / params.mass

    d_phi = p + q * ca.sin(phi) * ca.tan(theta) + r * ca.cos(phi) * ca.tan(theta)
    d_theta = q * ca.cos(phi) - r * ca.sin(phi)
    d_psi = q * ca.sin(phi) / ca.cos(theta) + r * ca.cos(phi) / ca.cos(theta)

    gyro_x = (params.izz - params.iyy) * q * r
    gyro_y = (params.ixx - params.izz) * p * r
    gyro_z = (params.iyy - params.ixx) * p * q
    d_p = (moment_x - gyro_x) / params.ixx
    d_q = (moment_y - gyro_y) / params.iyy
    d_r = (moment_z - gyro_z) / params.izz

    return ca.vertcat(
        d_dx, d_dy, d_dz,
        d_vx, d_vy, d_vz,
        d_phi, d_theta, d_psi,
        d_p, d_q, d_r,
        d_utau1, d_utau2, d_utau3, d_utau4,
    )


def _linear_guess(boundary: BoundaryConditions, params: Bebop2Params) -> tuple[np.ndarray, np.ndarray, float]:
    x0 = np.concatenate([boundary.initial, boundary.utau0])
    xf = np.concatenate([boundary.final, boundary.utau0])
    x_guess = np.linspace(x0, xf, params.n).T
    u_hover = (params.hover_omega - params.omega_min) / (params.omega_max - params.omega_min)
    u_guess = np.full((4, params.n), np.clip(u_hover, 0.0, 1.0))
    return x_guess, u_guess, boundary.tn_guess


def _coerce_guess_array(values: np.ndarray, rows: int, cols: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape == (rows, cols):
        return array
    if array.shape == (cols, rows):
        return array.T
    raise ValueError(f"{name} must have shape {(rows, cols)} or {(cols, rows)}, got {array.shape}.")


def solve_ocp(
    boundary: BoundaryConditions,
    params: Bebop2Params | None = None,
    ipopt_options: Mapping[str, object] | None = None,
    initial_guess: Mapping[str, np.ndarray | float] | None = None,
    final_state_indices: Sequence[int] | None = None,
) -> dict[str, np.ndarray | float | bool | str]:
    params = Bebop2Params() if params is None else params
    n = params.n

    opti = ca.Opti()
    x = opti.variable(16, n)
    u = opti.variable(4, n)
    tf = opti.variable()
    dt = tf / (n - 1)

    opti.subject_to(tf >= 0.05)
    opti.subject_to(tf <= 20.0)
    opti.subject_to(opti.bounded(0.0, u, 1.0))
    opti.subject_to(opti.bounded(0.0, x[12:16, :], 1.0))
    opti.subject_to(opti.bounded(-params.maxphi, x[6, :], params.maxphi))
    opti.subject_to(opti.bounded(-params.maxtheta, x[7, :], params.maxtheta))

    opti.subject_to(x[0:12, 0] == boundary.initial)
    opti.subject_to(x[12:16, 0] == boundary.utau0)
    if final_state_indices is None:
        opti.subject_to(x[0:12, -1] == boundary.final)
    else:
        final_indices = np.asarray(final_state_indices, dtype=int).reshape(-1)
        if final_indices.size == 0 or np.any(final_indices < 0) or np.any(final_indices >= 12):
            raise ValueError("final_state_indices must contain state indices in 0..11.")
        opti.subject_to(x[final_indices, -1] == boundary.final[final_indices])
    opti.subject_to(x[12:16, -1] == u[:, -1]) # ADD THIS TO ENSURE FINAL UTau MATCHES FINAL CONTROL INPUT

    smoothing_sum = 0.0
    for k in range(n - 1):
        fk = dynamics(x[:, k], u[:, k], params)
        fk1 = dynamics(x[:, k + 1], u[:, k + 1], params)
        xm = 0.5 * (x[:, k] + x[:, k + 1]) + dt / 8.0 * (fk - fk1)
        um = 0.5 * (u[:, k] + u[:, k + 1])
        fm = dynamics(xm, um, params)
        opti.subject_to(x[:, k + 1] - x[:, k] == dt / 6.0 * (fk + 4.0 * fm + fk1))
        smoothing_sum += ca.sumsqr(u[:, k]) + 4.0 * ca.sumsqr(um) + ca.sumsqr(u[:, k + 1])

    f_end = dynamics(x[:, -1], u[:, -1], params)
    opti.subject_to(f_end[5] == 0.0)
    opti.subject_to(f_end[9] == 0.0)
    opti.subject_to(f_end[10] == 0.0)
    opti.subject_to(f_end[11] == 0.0)

    smoothing_term = dt / 6.0 * smoothing_sum
    objective = params.epsilon * smoothing_term + (1.0 - params.epsilon) * tf
    opti.minimize(objective)

    x_guess, u_guess, tf_guess = _linear_guess(boundary, params)
    if initial_guess is not None:
        if "x" in initial_guess:
            x_guess = _coerce_guess_array(np.asarray(initial_guess["x"]), 16, n, "initial_guess['x']")
        if "u" in initial_guess:
            u_guess = _coerce_guess_array(np.asarray(initial_guess["u"]), 4, n, "initial_guess['u']")
        if "tf" in initial_guess:
            tf_guess = float(initial_guess["tf"])
    opti.set_initial(x, x_guess)
    opti.set_initial(u, u_guess)
    opti.set_initial(tf, tf_guess)

    default_ipopt_options = {
        "ipopt.print_level": 5,
        "ipopt.max_iter": 1500,
        "ipopt.tol": 1e-6,
        "print_time": True,
        "expand": True,
    }
    if ipopt_options:
        default_ipopt_options.update(dict(ipopt_options))
    opti.solver("ipopt", default_ipopt_options)

    try:
        solution = opti.solve()
        success = True
        status = "Solve_Succeeded"
        value = solution.value
    except RuntimeError as exc:
        success = False
        status = str(exc)
        value = opti.debug.value

    x_val = np.asarray(value(x), dtype=float)
    u_val = np.asarray(value(u), dtype=float)
    tf_val = float(value(tf))
    t_val = np.linspace(0.0, tf_val, n)

    result: dict[str, np.ndarray | float | bool | str] = {
        "Success": success,
        "status": status,
        "objective": float(value(objective)),
        "tf": tf_val,
        "t": t_val,
        "timegrid": t_val,
    }
    for idx, name in enumerate(STATE_NAMES):
        result[name] = x_val[idx, :]
    for idx, name in enumerate(CONTROL_NAMES):
        result[name] = u_val[idx, :]
    for idx, name in enumerate(["dx0", "dy0", "dz0", "vx0", "vy0", "vz0", "phi0", "theta0", "psi0", "p0", "q0", "r0"]):
        result[name] = float(boundary.initial[idx])
    for idx, name in enumerate(["dxn", "dyn", "dzn", "vxn", "vyn", "vzn", "phin", "thetan", "psin", "pn", "qn", "rn"]):
        result[name] = float(boundary.final[idx])
    result["utau0"] = boundary.utau0.copy()
    return result


def save_solution(path: str | Path, solution: Mapping[str, object]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    np.savez(path, **dict(solution))
    return path


def expand_solution_to_dataset_points(solution: Mapping[str, object], params: Bebop2Params) -> dict[str, np.ndarray | float | bool | str]:
    n = int(params.n)
    x_nodes = np.vstack([np.asarray(solution[key], dtype=float) for key in STATE_NAMES])
    u_nodes = np.vstack([np.asarray(solution[key], dtype=float) for key in CONTROL_NAMES])
    tf = float(solution["tf"])
    dt = tf / (n - 1)

    x_sym = ca.MX.sym("x", 16)
    u_sym = ca.MX.sym("u", 4)
    f_fun = ca.Function("bebop2_f", [x_sym, u_sym], [dynamics(x_sym, u_sym, params)])

    x_full = np.zeros((16, 2 * n - 1), dtype=float)
    u_full = np.zeros((4, 2 * n - 1), dtype=float)
    t_full = np.zeros(2 * n - 1, dtype=float)
    for k in range(n):
        full_idx = 2 * k
        x_full[:, full_idx] = x_nodes[:, k]
        u_full[:, full_idx] = u_nodes[:, k]
        t_full[full_idx] = k * dt
        if k == n - 1:
            continue
        fk = np.asarray(f_fun(x_nodes[:, k], u_nodes[:, k]), dtype=float).reshape(-1)
        fk1 = np.asarray(f_fun(x_nodes[:, k + 1], u_nodes[:, k + 1]), dtype=float).reshape(-1)
        x_full[:, full_idx + 1] = 0.5 * (x_nodes[:, k] + x_nodes[:, k + 1]) + dt / 8.0 * (fk - fk1)
        u_full[:, full_idx + 1] = 0.5 * (u_nodes[:, k] + u_nodes[:, k + 1])
        t_full[full_idx + 1] = k * dt + 0.5 * dt

    omega = np.zeros((2 * n - 1, 4), dtype=float)
    for motor in range(4):
        omega[:, motor] = params.omega_min + x_full[12 + motor] * (params.omega_max - params.omega_min)

    expanded = dict(solution)
    for idx, name in enumerate(STATE_NAMES):
        expanded[name] = x_full[idx]
    for idx, name in enumerate(CONTROL_NAMES):
        expanded[name] = u_full[idx]
    expanded["utau"] = x_full[12:16].T
    expanded["u"] = u_full.T
    expanded["omega"] = omega
    expanded["t"] = t_full
    expanded["timegrid"] = t_full
    expanded["dt"] = dt
    expanded["tf"] = tf
    return expanded
