"""Linear stability of rotating triangles under arbitrary central pair forces.

Companion module of J. A. Arredondo and A. Cardenas-Avendano, "Linear stability of
triangular relative equilibria under arbitrary central forces". The notebook
routh_triangles.ipynb calls the functions below and explains what each one shows.

Contents
    1. Core            the cubic, the stability test, the linearized equations
    2. Pair laws       equilibrium sides and stiffnesses of the laws in the paper
    3. Checks          one function per topic; each compares computed numbers with
                       the values printed in the paper and stops on a mismatch
    4. Figures         one function per figure of the paper

Conventions (those of the paper)
    Bodies are 1, 2, 3 and side k lies opposite body k, so triples are (1, 2, 3).
    mu is the total mass and omega the rotation rate. Growth rates and frequencies
    are in units of omega, and z = (lambda/omega)^2.
    The stiffness of a side is kappa = -r psi'(r)/psi(r), with psi = -g'(r)/r.

Requires Python 3.10+, NumPy, SciPy, SymPy and Matplotlib.
Run "python routh_triangles.py" to execute every check without the notebook.
"""

import json
import os
from decimal import Decimal, localcontext

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.linalg import det
from scipy.optimize import brentq, linear_sum_assignment, root

# Every number quoted in the paper is stored here by quote(): name -> row of the table.
QUOTED = {}


def require(condition, message):
    """Stop with a message if a check fails (active also under python -O)."""
    if not condition:
        raise ValueError(message)


def quote(where, name, value, printed):
    """Compare a computed value with the printed one, to the last printed digit."""
    mantissa, _, exponent = printed.partition("e")
    decimals = len(mantissa.partition(".")[2])
    tolerance = 0.5 * 10.0 ** (int(exponent or 0) - decimals)
    value = float(value)
    agrees = bool(np.isfinite(value) and abs(value - float(printed)) <= tolerance * (1 + 1e-9))
    QUOTED[name] = dict(where=where, computed=value, printed=printed, agrees=agrees)
    require(agrees, f"{where}, {name}: computed {value}, printed {printed}")
    return value


def print_quoted(*places):
    """Print computed and printed values, for the given sections or for the whole paper."""
    print(f"{'where':<16} {'quantity':<58} {'computed':>16}  {'in the paper':>12}")
    for name, row in QUOTED.items():
        if not places or row["where"] in places:
            mark = "" if row["agrees"] else "  MISMATCH"
            print(f"{row['where']:<16} {name:<58} {row['computed']:>16.9g}  {row['printed']:>12}{mark}")


def print_results(results):
    """Print the dictionary returned by a check, one entry per line."""
    for name, value in results.items():
        text = f"{value:.3g}" if isinstance(value, float) else value
        print(f"{name.replace('_', ' '):<45} {text}")


def write_values(path, results):
    """Export the quoted numbers and the results of the checks as JSON."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"quoted": QUOTED, "checks": results}, file, indent=2, default=float)


def rng_from_seed(seed):
    """Every random experiment owns its generator, so the order of the checks is irrelevant."""
    return np.random.Generator(np.random.PCG64(seed))


# =============================================================================
# 1. Core
# =============================================================================


def cubic_sin2(masses, sin2, kappa):
    """Coefficients (c2, c1, c0) of P3(z) = z^3 + c2 z^2 + c1 z + c0 (Theorem 1).

    sin2 holds sin^2(A_k). Accepts numbers, SymPy expressions, Decimals or arrays.
    """
    mu = sum(masses)
    twice_mean = E_m = E_sigma = E_W = 0
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        product = kappa[i] * kappa[j]
        sigma = masses[i] * masses[j] * sin2[k] / mu**2
        twice_mean += (mu - masses[k]) * kappa[k] / mu
        E_m += masses[k] * product / mu
        E_sigma += sigma * product
        E_W += sigma * product * kappa[k]  # sums to W kappa1 kappa2 kappa3 / mu^2
    return 8 - twice_mean, 16 - 4 * twice_mean + E_m + E_sigma, 4 * E_sigma - E_W


def sin2_angles(sides):
    """sin^2(A_k) from the three side lengths (law of cosines)."""
    r = np.asarray(sides, dtype=float)
    require(np.all(r > 0) and 2 * max(r) < sum(r), f"The sides {r} do not form a triangle")
    a, b = np.roll(r, 1), np.roll(r, 2)
    return 1 - ((a * a + b * b - r * r) / (2 * a * b)) ** 2


def cubic(masses, sides, kappa):
    """(c2, c1, c0) from masses, side lengths and stiffnesses."""
    return np.array(cubic_sin2(masses, sin2_angles(sides), kappa))


def discriminant(c2, c1, c0):
    """Discriminant of P3: negative exactly when two roots are not real."""
    return c2**2 * c1**2 - 4 * c1**3 - 4 * c2**3 * c0 - 27 * c0**2 + 18 * c2 * c1 * c0


def strict(c2, c1, c0):
    """True where the four inequalities of the stability criterion are strict (Theorem 2)."""
    return (c2 > 0) & (c1 > 0) & (c0 > 0) & (discriminant(c2, c1, c0) > 0)


def classify(masses, sides, kappa, tolerance=1e-10):
    """Verdict of Theorem 2 for one triangle with positive masses.

    Returns 'linearly stable', 'boundary' (no exponential growth, but some perturbations
    grow as a power of time) or 'unstable'. Values below `tolerance` count as equalities.
    """
    if not np.any(kappa):
        return "linearly stable"  # three linear springs: bounded although c0 = 0
    c = cubic(masses, sides, kappa)
    margins = np.array([discriminant(*c), *c])
    if np.all(margins > tolerance):
        return "linearly stable"
    return "boundary" if np.all(margins > -tolerance) else "unstable"


def mass_parameter(masses):
    """f = (m1 m2 + m1 m3 + m2 m3)/mu^2 of the Gascheau-Routh condition 27 f < 1."""
    m = np.asarray(masses, dtype=float)
    return m @ np.roll(m, 1) / m.sum() ** 2


def particle(u, kappa1, kappa2, sin2_A3):
    """Coefficients of P2(z) = z^2 + linear z + constant for a massless body 3.

    u = m2/(m1 + m2) is the mass fraction of primary 2 (Corollary 4).
    """
    return 4 - (u * kappa1 + (1 - u) * kappa2), u * (1 - u) * kappa1 * kappa2 * sin2_A3


def vertices(sides):
    """Positions of the three bodies, with side 1 on the horizontal axis."""
    r1, r2, r3 = sides
    sin2_angles(sides)  # validates the triangle
    x = (r1**2 + r3**2 - r2**2) / (2 * r1)
    return np.array([[x, np.sqrt(r3**2 - x**2)], [0, 0], [r1, 0]])


def linear_blocks(masses, sides, kappa):
    """Matrices H and J of the linearized equations X'' = 2 J X' + H X (omega = 1).

    X are displacements multiplied by sqrt(mass), in the rotating frame. H is assembled
    side by side from the pair forces, without using the cubic, and J is the rotation.
    """
    m = np.asarray(masses, dtype=float)
    require(np.all(m > 0), "The linearization requires three positive masses")
    w = np.sqrt(m / m.sum())
    points = vertices(sides)
    H = np.kron(np.outer(w, w), np.eye(2))
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        direction = (points[i] - points[j]) / sides[k]
        row = np.zeros((3, 2))
        row[i], row[j] = w[j] * direction, -w[i] * direction
        H += kappa[k] * np.outer(row, row)
    return H, np.kron(np.eye(3), [[0, 1], [-1, 0]])


def linearization(masses, sides, kappa):
    """Full 12 x 12 matrix, including the motion of the center of mass and the rotation."""
    H, J = linear_blocks(masses, sides, kappa)
    return np.block([[np.zeros((6, 6)), np.eye(6)], [H, 2 * J]])


def centered_blocks(masses, sides, kappa):
    """H and J on the four displacements that keep the center of mass fixed, and that basis."""
    H, J = linear_blocks(masses, sides, kappa)
    translations = np.kron(np.sqrt(np.asarray(masses, dtype=float))[:, None], np.eye(2))
    basis = np.linalg.qr(translations, mode="complete")[0][:, 2:]
    return basis.T @ H @ basis, basis.T @ J @ basis, basis


def reduced_system(masses, sides, kappa):
    """Matrix S and energy Hessian on the six internal directions (Appendix B).

    Position-momentum variables with the center of mass fixed (8 dimensions), then
    unchanged angular momentum (7), then the rotation of the triangle removed (6).
    """
    H, J, basis = centered_blocks(masses, sides, kappa)
    one = np.eye(4)
    S = np.block([[J, one], [H - one, J]])
    energy = np.block([[one - H, -J], [J, one]])
    m = np.asarray(masses, dtype=float)
    x = vertices(sides)
    x = basis.T @ ((x - m @ x / m.sum()) * np.sqrt(m)[:, None]).ravel()
    rotation = np.r_[J @ x, x]  # zero eigenvector: a rigid rotation
    momentum = np.r_[-x, J @ x]  # gradient of the angular momentum
    require(np.max(abs(S @ rotation)) < 1e-10, "The rotation is not a zero mode")
    Q = np.linalg.qr(np.c_[rotation, momentum], mode="complete")[0][:, 2:]
    return Q.T @ S @ Q, Q.T @ energy @ Q


def pencil_branches(masses, sides, kappa, Omega):
    """The four ordered eigenvalues of L'_Omega = K0 + Omega^2 I + 2 i Omega J (Appendix C)."""
    H, J, _ = centered_blocks(masses, sides, kappa)
    w = np.asarray(Omega)[..., None, None]
    return np.linalg.eigvalsh(H + w**2 * np.eye(4) + 2j * w * J)


def kernel_dimensions(matrix, eigenvalue, powers, tolerance=1e-7):
    """dim ker (matrix - eigenvalue)^p for p = 1..powers. One Jordan block gives 1, 2, 3, ..."""
    shifted = matrix - eigenvalue * np.eye(len(matrix))
    dimensions, power = [], np.eye(len(matrix))
    for _ in range(powers):
        power = power @ shifted
        s = np.linalg.svd(power, compute_uv=False)
        dimensions.append(int(np.sum(s < tolerance * s[0])))
    return dimensions


# =============================================================================
# 2. Pair laws: equilibrium sides and stiffnesses
# =============================================================================

U_NEWTON = (1 - np.sqrt(23 / 27)) / 2  # critical mass fraction of the smaller primary
U_RADIATION = (1 - np.sqrt(8 / 9)) / 2  # the same for the least favorable angle, 90 degrees
SLOPE_LARGER = -(1 + 13 / np.sqrt(69)) / 9  # d(critical fraction)/d(eta), larger primary oblate
SLOPE_SMALLER = (1 - 13 / np.sqrt(69)) / 9  # the same, smaller primary oblate


def fractions(q, h):
    """Mass fractions on a ray: q = (m2 + m3)/mu and h = m3/(m2 + m3)."""
    return np.array([1 - q, q * (1 - h), q * h])


def critical_q(h, f_c=1 / 27):
    """Smaller solution q of f(q, h) = f_c on the ray h."""
    return 2 * f_c / (1 + np.sqrt(1 - 4 * (1 - h * (1 - h)) * f_c))


def common_law_bound(kappa):
    """Largest spectrally stable f of an equilateral triangle with common stiffness kappa."""
    if kappa <= 2:
        return 1 / 3
    return (4 - kappa) ** 2 / (3 * kappa**2) if kappa < 4 else 0.0


def manev_bound(d):
    """Largest stable f for g = 1/r + 1/r^2 at side d."""
    return d**2 / (3 * (3 * d + 8) ** 2)


def schwarzschild_bound(d):
    """Largest stable f for g = 1/r + 1/r^3 at side d (zero for d <= sqrt(3))."""
    return np.where(d > np.sqrt(3), (d**2 - 3) ** 2 / (27 * (d**2 + 5) ** 2), 0.0)


def one_oblate_body(v):
    """Sides (in units of the legs) and stiffnesses with body 1 oblate, v = 3 C_1/r_2^2 = 3 eta_1/2."""
    legs = (3 + 5 * v) / (1 + v)
    return [(1 + v) ** (-1 / 3), 1, 1], [3, legs, legs]


def restricted_boundary(eta, larger):
    """Critical mass fraction of the smaller primary when the larger (or smaller) one is oblate."""
    sides, k = one_oblate_body(1.5 * eta)
    sin2_A3 = 1 - sides[0] ** 2 / 4

    def disc(u):
        linear, constant = particle(u if larger else 1 - u, k[0], k[1], sin2_A3)
        return linear**2 - 4 * constant

    return brentq(disc, 0, 0.1, xtol=1e-14)


def manev_triangle(masses, r0):
    """Sides and stiffnesses for g_k = 1/r + beta_k/r^2, beta_k proportional to the pair mass.

    r0 is the side of the equal-mass triangle that rotates at the same rate (beta = 1).
    """
    beta = 1.5 * (1 - masses / sum(masses))
    psi = (1 + 2 / r0) * r0**-3
    sides = np.array([brentq(lambda r, b=b: psi * r**4 - r - 2 * b, r0 / 2, 2 * r0) for b in beta])
    return sides, (3 * sides + 8 * beta) / (sides + 2 * beta)


def ray_boundary(coefficients, h, scan=True):
    """First loss of stability along a mass ray, a double root of the cubic.

    `coefficients(m)` returns (c2, c1, c0). With scan=True, 64 points up to q = 1/2 confirm
    that the triangle is stable below the boundary and unstable above it. A finite scan
    does not exclude narrower windows between the points.
    """

    def margin(q):
        c = coefficients(fractions(q, h))
        return min(discriminant(*c), *c)

    q_c = brentq(margin, 1e-4, 0.08, xtol=1e-14)
    if scan:
        c = coefficients(fractions(q_c, h))
        require(min(c) > 0 and abs(discriminant(*c)) < 1e-10, "Expected a double root")
        for q in np.r_[np.geomspace(1e-5, 0.01, 16), np.linspace(0.011, 0.5, 48)]:
            require((margin(q) > 0) == (q < q_c), f"Ray scan failed at h={h}, q={q}")
    return q_c


# Forces with two equilibrium distances d1 < d2: psi = A/r^p - B/r^q. All shapes and
# stiffnesses depend on the single coordinate x = d1/d2, and A, B drop out.
# (p, q) = (3, n+2) for g = 1/r - 1/r^n and (8, 14) for Lennard-Jones.

LJ = (8, 14)
LJ_PEAK = (7 / 4) ** (1 / 6)  # separation at which the Lennard-Jones psi is largest


def isosceles_branch(x, p, q, branch):
    """sin^2 of the angles and stiffnesses, base first. I1 has short legs and I2 long legs."""
    y = (1 - x**p) / (1 - x**q)
    short = (p - q * y) / (1 - y)
    long = (p - q * y * x ** (q - p)) / (1 - y * x ** (q - p))
    chi, base, leg = (1 / x, long, short) if branch == "I1" else (x, short, long)
    s = 1 - chi**2 / 4
    return (chi**2 * s, s, s), (base, leg, leg)


def force_ratio(x, p, q):
    """psi/psi_max at which the two equilibrium distances have the ratio x."""
    y = (1 - x**p) / (1 - x**q) if x != 1 else p / q
    return (y * q / p) ** (p / (q - p)) * (1 - y) / (1 - p / q)


def lj_x(level):
    """d1/d2 of the Lennard-Jones law at the force ratio psi/psi_max = level."""
    return brentq(lambda t: force_ratio(t, *LJ) - level, 1e-3, 1 - 1e-12, xtol=1e-15)


def lj_kappa(r):
    """Lennard-Jones stiffness at separation r."""
    return 8 - 6 / (np.asarray(r) ** 6 - 1)


def lj_triangle(branch, level):
    """Sides and stiffnesses of E1, E2, I1 or I2 at the force ratio `level`, body 1 at the apex."""

    def excess(r):
        return (r**-8 - r**-14) / (LJ_PEAK**-8 - LJ_PEAK**-14) - level

    d1 = brentq(excess, 1, LJ_PEAK, xtol=1e-15)
    d2 = brentq(excess, LJ_PEAK, 20, xtol=1e-15)
    sides = np.array(
        {"E1": [d1] * 3, "E2": [d2] * 3, "I1": [d2, d1, d1], "I2": [d1, d2, d2]}[branch]
    )
    return sides, lj_kappa(sides)


def half_inertia(sides):
    """Half the moment of inertia of three unit masses, the coordinate of Corbera et al."""
    return np.sum(np.square(sides)) / 6


# =============================================================================
# 3. Checks
# =============================================================================


def check_cubic():
    """Sect. 3, Theorem 1. The cubic against the eigenvalues of the 12 x 12 matrix.

    200 triangles with random masses, shapes and stiffnesses of either sign. The last
    test is the relation between c0 and the angular momentum (Sect. 4).
    """
    rng = rng_from_seed(20261)
    counts = np.zeros(4, dtype=int)
    worst = dict(roots=0.0, drifts=0.0, determinant=0.0, momentum=0.0)
    for _ in range(200):
        m = rng.uniform(0.05, 1.0, 3)
        angles = np.pi * rng.dirichlet([2, 2, 2])
        while min(angles) <= 0.3:
            angles = np.pi * rng.dirichlet([2, 2, 2])
        r = 2 * rng.uniform(0.5, 1.5) * np.sin(angles)
        k = rng.uniform(-6, 6, 3)
        nu = complex(*rng.normal(size=2))
        counts[sum(k > 0)] += 1
        c = cubic(m, r, k)
        matrix = linearization(m, r, k)
        # det(nu - matrix) = z (z+1)^2 P3(z) at a random complex nu.
        z = nu**2
        predicted = z * (z + 1) ** 2 * np.polyval([1, *c], z)
        worst["determinant"] = max(
            worst["determinant"], abs(det(nu * np.eye(12) - matrix) / predicted - 1)
        )
        # Match the twelve eigenvalues with multiplicity, whatever their order.
        expected = np.repeat([0, -1, -1, *np.roots([1, *c])], 2)
        cost = np.abs(np.linalg.eigvals(matrix)[:, None] ** 2 - expected)
        rows, columns = linear_sum_assignment(cost)
        errors = cost[rows, columns]
        # Jordan blocks of the drifts split by about sqrt(machine epsilon).
        worst["drifts"] = max(worst["drifts"], max(errors[columns < 6]))
        worst["roots"] = max(worst["roots"], max(errors[columns >= 6]))
        # c0 = -(kappa1 kappa2 kappa3 W/mu^2) dlnL/dlnomega, from the inertia of each pair.
        products = np.roll(m, 1) * np.roll(m, 2)
        inertia = products * r**2
        slope = 1 - 4 * sum(inertia / k) / sum(inertia)
        W = products @ np.sin(angles) ** 2
        worst["momentum"] = max(
            worst["momentum"], abs(c[2] + np.prod(k) * W * slope / sum(m) ** 2)
        )
    require(worst["drifts"] < 1e-6, "Unexpected splitting of the drift modes")
    require(
        max(worst["roots"], worst["determinant"], worst["momentum"]) < 1e-10,
        f"The cubic disagrees with the linearization: {worst}",
    )
    return dict(
        triangles=200,
        triangles_with_0_1_2_3_positive_stiffnesses=counts.tolist(),
        largest_error_internal_roots=worst["roots"],
        largest_error_drift_modes=worst["drifts"],
        largest_relative_error_determinant=worst["determinant"],
        largest_error_angular_momentum_relation=worst["momentum"],
    )


def check_boundary():
    """Sect. 3.1, Theorem 2(ii). On the boundary the motion is unbounded: Jordan blocks.

    The kernels of successive powers of (S - lambda) grow by one until they reach the
    block size. S is the 6 x 6 matrix of the internal motions.
    """
    results = {}
    equilateral, newton = [1, 1, 1], [3, 3, 3]
    # Double root: Newtonian triangle at 27 f = 1.
    m = fractions(critical_q(0.3), 0.3)
    require(classify(m, equilateral, newton) == "boundary", "Gascheau limit")
    S, _ = reduced_system(m, equilateral, newton)
    results["double_root"] = kernel_dimensions(S, 1j / np.sqrt(2), 3)
    require(results["double_root"] == [1, 2, 2], "Double root")
    # Triple root: solve for two stiffnesses at fixed masses, angles and third stiffness.
    m, angles = np.array([0.9685, 0.985, 0.6249]), np.array([0.4839, 0.5831])
    sides = np.sin([*angles, np.pi - sum(angles)])
    k3 = 5.58801575

    def conditions(pair):
        c2, c1, c0 = cubic(m, sides, [*pair, k3])
        return [c2**2 - 3 * c1, c2**3 - 27 * c0]

    solution = root(conditions, [2.9997, 2.10645], tol=1e-13)
    kappa = [*solution.x, k3]
    S, _ = reduced_system(m, sides, kappa)
    Omega = np.sqrt(cubic(m, sides, kappa)[0] / 3)
    results["triple_root"] = kernel_dimensions(S, 1j * Omega, 4, tolerance=1e-6)
    require(results["triple_root"] == [1, 2, 3, 3], "Triple root")
    # Zero root: end of the stable Lennard-Jones window, where c0 = 0.
    x0 = brentq(lambda t: cubic_sin2((1, 1, 1), *isosceles_branch(t, *LJ, "I2"))[2], 0.95, 0.98)
    sides, kappa = lj_triangle("I2", force_ratio(x0, *LJ))
    S, _ = reduced_system([1, 1, 1], sides, kappa)
    results["zero_root"] = kernel_dimensions(S, 0, 3)
    require(results["zero_root"] == [1, 2, 2], "Zero root")
    # Two vanishing stiffnesses: zero is defective. Three: every solution is bounded.
    S, _ = reduced_system([2, 3, 5], [1.2, 1.0, 0.9], [2, 0, 0])
    results["two_zero_stiffnesses"] = kernel_dimensions(S, 0, 3)
    require(results["two_zero_stiffnesses"] == [1, 2, 2], "Two vanishing stiffnesses")
    S, _ = reduced_system([2, 3, 5], [1.2, 1.0, 0.9], [0, 0, 0])
    results["three_zero_stiffnesses"] = kernel_dimensions(S, 0, 2)
    require(
        results["three_zero_stiffnesses"] == [2, 2] and kernel_dimensions(S, 2j, 2) == [2, 2],
        "Three vanishing stiffnesses",
    )
    quote("Sect. 1", "Newtonian critical mass fraction u_N", U_NEWTON, "0.03852")
    return results


def mass_derivative(z, u, sin2, kappa):
    """d P3(z)/d eps at eps = m3/(m1+m2) = 0, by exact interpolation.

    At a resonant root (1+eps)^2 P3 is a quadratic in eps that vanishes at 0, so
    two values determine its slope.
    """

    def scaled(eps):
        c2, c1, c0 = cubic_sin2((1 - u, u, eps), sin2, kappa)
        return (1 + eps) ** 2 * (((z + c2) * z + c1) * z + c0)

    return (4 * scaled(1) - scaled(2)) / 2


def resonant_pair(u, kappa1, kappa2, sin2, eps):
    """Tune kappa3 to each root of P2 in turn and give body 3 the mass ratio eps.

    z_r is the root shared with the binary and z_n the other one. Uses 70 digits because
    the discriminant is close to zero. Yields mode, z_r, z_n, p = dP3/deps, (c2, c1, c0).
    """
    u, kappa1, kappa2 = (Decimal(float(value)) for value in (u, kappa1, kappa2))
    sin2 = tuple(Decimal(float(value)) for value in sin2)
    s1, s2 = sin2[0].sqrt(), sin2[1].sqrt()
    cos3 = (sin2[0] + sin2[1] - sin2[2]) / (2 * s1 * s2)
    w = 1 - u
    linear, constant = particle(u, kappa1, kappa2, sin2[2])
    fast = -(linear + (linear**2 - 4 * constant).sqrt()) / 2
    slow = constant / fast
    require(fast < slow < 0 and abs(cos3) < 1, "Invalid restricted sample")
    for mode, z_r, z_n in (("fast", fast, slow), ("slow", slow, fast)):
        kappa3 = 4 + z_r
        X, Y = u * (kappa3 - kappa1), w * (kappa3 - kappa2)
        p = z_r * X * Y / (u * w) + kappa3 * (kappa2 * X * sin2[0] + kappa1 * Y * sin2[1])
        # The proof of Corollary 4(iv) writes p as a sum of squares, hence p > 0.
        squares = (X * s1 + Y * s2 * cos3) ** 2 + (Y * s2) ** 2 * (1 - cos3**2)
        positive = (
            kappa2 * X**2 * sin2[0] / u
            + kappa1 * Y**2 * sin2[1] / w
            + kappa1 * kappa2 * squares / (X + Y)
        )
        direct = mass_derivative(z_r, u, sin2, (kappa1, kappa2, kappa3))
        require(
            p > 0 and max(abs(p - positive), abs(p - direct)) < p * Decimal("1e-55"),
            f"{mode}: the three expressions of p disagree",
        )
        yield mode, z_r, z_n, p, cubic_sin2((w, u, eps), sin2, (kappa1, kappa2, kappa3))


def check_resonance_sample():
    """Corollary 4(iv) on random restricted problems, at both resonances (not quoted in the paper)."""
    rng = rng_from_seed(11)
    draws = retained = positive = slow_unstable = fast_stable = 0
    with localcontext() as context:
        context.prec = 70
        while retained < 3000:
            draws += 1
            sin2 = np.sin(np.pi * rng.dirichlet([2, 2, 2])) ** 2
            u = rng.uniform(0.005, 0.5)
            kappa1, kappa2 = rng.uniform(-3, 4.5, 2)
            linear, constant = particle(u, kappa1, kappa2, sin2[2])
            if linear <= 0 or constant <= 0 or linear**2 - 4 * constant <= 1e-3:
                continue
            retained += 1
            if min(kappa1, kappa2) <= 0:
                continue
            positive += 1
            for mode, _, _, _, c in resonant_pair(u, kappa1, kappa2, sin2, Decimal("1e-7")):
                if mode == "slow":
                    slow_unstable += int(discriminant(*c) < 0)
                else:
                    fast_stable += int(strict(*c))
    require(positive > 0 and slow_unstable == positive, "Every slow resonance is unstable")
    require(fast_stable == positive, "Every fast resonance is linearly stable")
    return dict(
        draws=draws,
        stable_restricted_problems=retained,
        with_two_positive_stiffnesses=positive,
        unstable_at_the_slow_resonance=slow_unstable,
        stable_at_the_fast_resonance=fast_stable,
        mass_ratio=1e-7,
    )


def check_energy():
    """Sect. 4, Proposition 5. Energy index and sign of each mode on random triangles.

    The index counted on the 6 x 6 energy Hessian must equal n_+ - [c0 kappa1 kappa2 kappa3 > 0].
    Stable triangles then have either no negative mode or exactly one, never the fastest.
    """
    rng = rng_from_seed(20263)
    patterns, stable = {}, 0
    for n in range(600):
        # Half of the sample has one dominant mass, where three positive stiffnesses can be stable.
        dominant = n % 2 == 0
        m = np.array([1.0, *rng.uniform(0.002, 0.03 if dominant else 1.0, 2)])
        angles = np.pi * rng.dirichlet([3, 3, 3])
        if min(angles) < 0.2:
            continue
        sides = np.sin(angles)
        kappa = rng.uniform(0.5, 4.5, 3) if dominant else rng.uniform(-6, 5, 3)
        c = cubic(m, sides, kappa)
        if min(abs(kappa)) < 0.05 or abs(c[2]) < 1e-4:
            continue
        S, energy = reduced_system(m, sides, kappa)
        index = int(np.sum(np.linalg.eigvalsh(energy) < 0))
        positive = int(np.sum(kappa > 0))
        require(index == positive - int(c[2] * np.prod(kappa) > 0), "Energy index formula")
        if not strict(*c) or discriminant(*c) < 1e-6:
            continue
        stable += 1
        values, vectors = np.linalg.eig(S)
        order = np.argsort(values.imag)[-3:]
        signs = np.sign(np.einsum("ij,ik,kj->j", vectors.conj(), energy, vectors).real[order])
        pattern = "".join("+" if s > 0 else "-" for s in signs)
        require(pattern in (["+++"] if positive <= 1 else ["-++", "+-+"]), "Signs of the modes")
        patterns[pattern] = patterns.get(pattern, 0) + 1
    return dict(stable_triangles=stable, signs_slowest_to_fastest=patterns)


# The three triangles whose modes are discussed in Appendix C:
# masses, sides, stiffnesses, signs of the mode energies.
MODE_EXAMPLES = {
    "Newtonian": ([0.97, 0.02, 0.01], [1.0] * 3, [3.0] * 3, [-1, 1, 1]),
    "Lennard-Jones I1": ([0.1, 0.45, 0.45], *lj_triangle("I1", 0.99), [1, 1, 1]),
    "middle mode negative": (
        [0.023145, 1.0, 0.004617],
        [0.889338, 2.351757, 2.051473],
        [2.581535, 4.813455, 4.068739],
        [1, -1, 1],
    ),
}


def mode_frequencies(masses, sides, kappa):
    """Frequencies sqrt(-z), slowest first, of a triangle whose cubic has negative roots."""
    z = np.roots([1, *cubic(masses, sides, kappa)])
    require(np.isreal(z).all() and np.all(z.real < 0), "The triangle is not spectrally stable")
    return np.sort(np.sqrt(-z.real))


def check_modes():
    """Appendix C and Fig. C.1. Energy of each mode against the crossings of the pencil."""
    results = {}
    for name, (m, r, k, expected) in MODE_EXAMPLES.items():
        frequencies = mode_frequencies(m, r, k)
        S, energy = reduced_system(m, r, k)
        values, vectors = np.linalg.eig(S)
        order = np.argsort(values.imag)[-3:]
        require(np.max(abs(values[order] - 1j * frequencies)) < 1e-9, name + " frequencies")
        V = vectors[:, order]
        signs = np.sign(np.einsum("ij,ik,kj->j", V.conj(), energy, V).real).astype(int).tolist()
        require(signs == expected, name + " signs of the mode energies")
        # The eigenvalue that vanishes at each frequency crosses zero upward for positive energy.
        zeros = pencil_branches(m, r, k, frequencies)
        branch = (np.arange(3), np.argmin(abs(zeros), axis=1))
        require(np.max(abs(zeros[branch])) < 1e-9, name + " zero crossings")
        step = 1e-6
        slopes = pencil_branches(m, r, k, frequencies + step) - pencil_branches(
            m, r, k, frequencies - step
        )
        require(np.array_equal(np.sign(slopes[branch]), signs), name + " crossing directions")
        results[name] = dict(frequencies=frequencies.tolist(), energy_signs=signs)
    start = pencil_branches(*MODE_EXAMPLES["Newtonian"][:3], 0.0)
    quote("Fig. C.1", "third eigenvalue at Omega = 0, panel (a)", start[2], "2.93")
    quote("Fig. C.1", "fourth eigenvalue at Omega = 0, panel (a)", start[3], "3")
    kappa = MODE_EXAMPLES["Lennard-Jones I1"][2]
    quote("Fig. C.1", "base stiffness, panel (b)", kappa[0], "1.36")
    quote("Fig. C.1", "leg stiffness, panel (b)", kappa[1], "-1.66")
    return results


def check_radiation():
    """Sect. 5.1. Radiation pressure changes the angles and keeps every stiffness at 3."""
    quote("Sect. 5.1", "radiation limit u_rad (right angle)", U_RADIATION, "0.02860")
    lowering = 1 - U_RADIATION / U_NEWTON
    require(0.2 < lowering < 0.3, "'about a quarter'")
    # Two examples of the text: loss of stability at a right angle for u between the two
    # limits, and stability above the Newtonian limit when the angle approaches 180 degrees.
    margin = lambda u, A3: 1 - 36 * u * (1 - u) * np.sin(A3) ** 2
    require(margin(0.033, np.pi / 3) > 0 > margin(0.033, np.pi / 2), "Destabilization")
    require(margin(0.3, np.pi / 3) < 0 < margin(0.3, np.radians(175)), "Stabilization")
    # The closed test agrees with the general criterion for a very light third body.
    for u, A3 in ((0.033, np.pi / 3), (0.033, np.pi / 2), (0.3, np.radians(175))):
        sides = [1, 1, 2 * np.sin(A3 / 2)]
        verdict = classify([1 - u, u, 1e-9], sides, [3, 3, 3])
        require((verdict == "linearly stable") == (margin(u, A3) > 0), "Radiation criterion")
    return dict(relative_lowering_of_the_limit=lowering)


def oblate_weight(fraction):
    """L_k of the first-order shift f_c = 1/27 - sum_k eta_k L_k, for the mass fraction m_k/mu."""
    return 6 * fraction**2 - 52 * fraction / 9 + 22 / 81


def check_oblateness():
    """Sect. 5.2.1 and Fig. 2. The stability boundary with oblate bodies."""
    q0 = critical_q(0.5)
    slope = -oblate_weight(1 - q0) / (1 - 1.5 * q0)
    quote("Sect. 5.2.1", "q_0 on m2 = m3", q0, "0.0381273")
    quote("Sect. 5.2.1", "slope of q_c on m2 = m3", slope, "-0.281407")
    exact = restricted_boundary(0.01, True)
    quote("Sect. 5.2.1", "critical fraction at eta_1 = 0.01", exact, "0.035782")
    first_order = U_NEWTON + 0.01 * SLOPE_LARGER
    quote("Sect. 5.2.1", "its first-order value", first_order, "0.035671")
    require(exact < 0.037 < U_NEWTON, "Example with mass fraction 0.037")
    # L_k > 0 on both intervals allowed on the Newtonian boundary, x(1-x) <= 1/27.
    x = np.linspace(0, U_NEWTON, 1001)
    require(min(oblate_weight(x)) > 0 and min(oblate_weight(1 - x)) > 0, "Sign of L_k")
    # First-order law for three finite masses, against the solved equilibrium (d_N = 1).
    worst = 0.0
    for h in (0.02, 0.4, 0.5, 0.85):
        weights = oblate_weight(fractions(critical_q(h), h))
        for direction in (*np.eye(3), np.array([0.3, 0.4, 0.9])):
            for step in (1e-5, 1e-4):
                eta = step * direction
                C = (sum(eta) - eta) / 2  # C_i + C_j of each pair
                sides = np.array([brentq(lambda r, b=b: r**5 - r**2 - 3 * b, 1, 2) for b in C])
                k = 3 + 6 * C / (sides**2 + 3 * C)
                q_c = brentq(
                    lambda q: discriminant(*cubic(fractions(q, h), sides, k)),
                    0.032,
                    0.042,
                    xtol=1e-14,
                )
                f_c = mass_parameter(fractions(q_c, h))
                worst = max(worst, abs(f_c - (1 / 27 - eta @ weights)) / step**2)
    require(worst < 6, "The remainder of the first-order shift is not of second order")
    return dict(largest_remainder_over_eta_squared=worst)


def check_prolate():
    """Appendix G. Prolate bodies, an energy minimum, and motion out of the plane."""

    def tangency(unknowns):
        v, u = unknowns
        sides, k = one_oblate_body(v)

        def disc(fraction):
            return discriminant(*cubic([1 - 2 * fraction, fraction, fraction], sides, k))

        return disc(u), disc(u + 1e-20j).imag / 1e-20  # complex-step derivative

    solution = root(tangency, [-0.455, 0.32], tol=1e-11)
    require(solution.success and max(abs(solution.fun)) < 1e-9, "Tangency of the discriminant")
    quote("Appendix G", "upper end v_c of stability for all masses", solution.x[0], "-0.454629")
    # Landmarks of the family: kappa_legs = 0, 2 and 4, and the collinear limit.
    for v, stiffness in ((-3 / 5, 0), (-1 / 3, 2), (1, 4)):
        require(abs(one_oblate_body(v)[1][1] - stiffness) < 1e-14, "Prolate landmark")
    require(abs(one_oblate_body(-7 / 8)[0][0] - 2) < 1e-14, "Collinear limit")
    # Exact example: masses (1, 10, 10) and v = -19/27.
    m, (sides, k) = [1, 10, 10], one_oblate_body(-19 / 27)
    c = cubic(m, sides, k)
    require(np.allclose([sides[0], k[1], c[2]], [3 / 2, -7 / 4, 65 / 768], atol=1e-13), "Example")
    _, energy = reduced_system(m, sides, k)
    require(strict(*c) and np.linalg.eigvalsh(energy)[0] > 0, "Planar energy minimum")
    # Vertical motion: restoring coefficient 1 on each side for central forces, kappa - 2 for
    # quadrupoles with fixed axes. The eigenvalue 0 is the motion of the center of mass.
    w = np.sqrt(np.array(m) / sum(m))
    pairs = np.zeros((3, 3))
    for n in range(3):
        i, j = (n + 1) % 3, (n + 2) % 3
        pairs[n, i], pairs[n, j] = w[j], -w[i]
    central = np.linalg.eigvalsh(pairs.T @ pairs)
    require(np.allclose(central, [0, 1, 1], atol=1e-12), "Vertical modes, central forces")
    fixed = np.linalg.eigvalsh(pairs.T @ np.diag(np.array(k) - 2) @ pairs)
    require(np.allclose(fixed, [k[1] - 2, 0, 1 + (k[1] - 3) * w[0] ** 2]), "Vertical modes")
    require(fixed[0] < 0, "Vertical instability of the example")
    return dict(c0=c[2], vertical_squared_frequencies=fixed.tolist())


def polynomial_bounds(expression, x, low, high):
    """Rigorous bounds of a polynomial on a positive rational interval (interval Horner)."""
    lower = upper = sp.Integer(0)
    for a in sp.Poly(expression, x).all_coeffs():
        lower, upper = min(lower * low, lower * high) + a, max(upper * low, upper * high) + a
    return lower, upper


def check_oblate_resonances():
    """Sect. 5.2.2. The slow and the fast resonance at the same primary masses, exactly.

    Units G = m1 + m2 = r_3 = 1, with m2 = 1/50 and only body 2 oblate. Every quantity is a
    polynomial in x = r_2, and the resonances are roots of a sextic.
    """
    where = "Sect. 5.2.2"
    x, eps = sp.symbols("r_2 epsilon")
    u = sp.Rational(1, 50)
    kappa1 = 5 - 2 * x**3
    z_r = kappa1 - 4
    sin2_A3 = 1 - x**2 / 4
    linear, constant = particle(u, kappa1, 3, sin2_A3)
    z_n = -linear - z_r
    sextic = sp.Poly(800 * x**6 + 6 * x**5 - 1224 * x**3 - 15 * x**2 + 460, x)
    require(
        sp.Poly(z_r**2 + linear * z_r + constant, x).monic() == sextic.monic()
        and sextic.count_roots(0, sp.oo) == 2,
        "Resonance equation",
    )
    c = cubic_sin2((1 - u, u, eps), (sin2_A3, x**2 * sin2_A3, sin2_A3), (kappa1, 3, kappa1))
    D = discriminant(*c)
    D_slope = sp.Poly(D.diff(eps).subs(eps, 0), x)
    p = sp.Poly(sum(a.diff(eps).subs(eps, 0) * z_r**i for i, a in enumerate(reversed(c))), x)
    for identity in (
        D.subs(eps, 0),
        p.as_expr() - (1 - u) * kappa1**2 * (kappa1 - 3) * x**2 * sin2_A3,
        D_slope.as_expr() + 4 * (z_r - z_n) ** 3 * p.as_expr(),
    ):
        require(sp.Poly(identity, x).rem(sextic).is_zero, "Identity at resonance")

    results = {}
    printed = {
        "slow": (85355, "0.85355628 0.20268824 -0.243731 -0.741144 6.23102 -3.06739"),
        "fast": (96953, "0.96953904 0.03241541 -0.822745 -0.173710 1.26101 1.37906"),
    }
    for mode, (left, values) in printed.items():
        low, high = sp.Rational(left, 100000), sp.Rational(left + 1, 100000)
        require(sextic.count_roots(low, high) == 1, f"{mode}: root not isolated")
        low, high = sextic.refine_root(low, high, eps=sp.Rational(1, 10**30))
        bounds = polynomial_bounds(D_slope, x, low, high)
        if mode == "slow":
            require(-3.068 < bounds[0] <= bounds[1] < -3.067, "Bounds of D'(0)")
        else:
            require(bounds[0] > 0, "Sign of D'(0)")
        r2 = (low + high) / 2
        C2 = (r2**-3 - 1) / 3
        shared, other = z_r.subs(x, r2), z_n.subs(x, r2)
        require((shared > other) == (mode == "slow") and 0 < C2 < sp.Rational(1, 3), "Mode")
        # The binary root is minus its squared radial frequency, (1 - 3 C2)/(1 + 3 C2).
        require(shared == -(1 - 3 * C2) / (1 + 3 * C2), "Radial frequency")
        computed = (r2, C2, shared, other, p.eval(r2), D_slope.eval(r2))
        names = ("r_2", "C_2", "z_r", "z_n", "p", "D'(0)")
        for name, value, text in zip(names, computed, values.split(), strict=True):
            results[f"{mode} {name}"] = quote(where, f"{mode} resonance {name}", value, text)
        if mode == "slow":
            growth = np.sqrt(float(-p.eval(r2) / (4 * shared * (shared - other))))
            quote(where, "growth rate / sqrt(m3)", growth, "3.585")
        else:
            require(0 < 0.49 - 10 * C2, "Polar radius of the disjoint spheroids")
    quote("Sect. 5.2.3", "slow resonance C_2, five decimals", results["slow C_2"], "0.20269")
    quote("Sect. 5.2.3", "fast resonance C_2, five decimals", results["fast C_2"], "0.03242")
    # Direct check with the 12 x 12 matrix at the rounded value of C_2.
    r2 = (1 + 3 * 0.20268824) ** (-1 / 3)
    k = 5 - 2 * r2**3
    rate = np.linalg.eigvals(linearization([0.98, 0.02, 1e-8], [1, r2, 1], [k, 3, k])).real.max()
    quote(where, "growth rate at m3 = 1e-8", rate, "3.585e-4")
    # Disjoint homogeneous spheroids have C_1 + C_2 < 1/10 and cannot reach the slow resonance.
    slowest_binary = (1 - sp.Rational(3, 10)) / (1 + sp.Rational(3, 10))
    require(slowest_binary == sp.Rational(7, 13) and slowest_binary > sp.Rational(1, 2), "Spheroids")
    return results


def check_solar_system():
    """Sect. 5.2.3. Oblateness in the Solar System examples (lengths in km, masses in kg)."""
    where = "Sect. 5.2.3"
    results = {}
    # Saturn's J2 and reference radius, and the satellite orbits: Jacobson (2022), Tables 6, 12.
    for name, distance, printed in (("Tethys", 295000, "6.8e-4"), ("Dione", 377700, "4.2e-4")):
        eta = 0.016290615 * (60330 / distance) ** 2
        quote(where, f"eta_1 of Saturn at {name}", eta, printed)
        percent = -100 * SLOPE_LARGER * eta / U_NEWTON
        require(0 < percent < 1, "Shift below one percent")
        results[f"{name}: lowering of the critical fraction (percent)"] = percent
    # Sun, Jupiter, Hektor: Burgos-Garcia et al. (2020), Sects. 2 and 5.2.
    m = np.array([1.989e30, 1.898e27, 7.91e18])
    eta = np.array([5e-6, 14736e-6, 0.476775]) * (np.array([695700, 69911, 92]) / 778.5e6) ** 2
    h = m[2] / (m[1] + m[2])
    q0 = critical_q(h)
    require(eta.argmax() == 1, "Jupiter has the largest oblateness parameter")
    quote(where, "largest eta, Jupiter", eta[1], "1.2e-10")
    quote(where, "q_0, Sun-Jupiter-Hektor", q0, "0.03852090")
    decrease = eta @ oblate_weight(fractions(q0, h))
    quote(where, "decrease of f_c, Sun-Jupiter-Hektor", decrease, "7.94e-12")
    quote(where, "27 f, Sun-Jupiter-Hektor", 27 * mass_parameter(m), "0.0257")
    return results


def check_common_laws():
    """Sect. 5.3. Closed forms of the bound for the laws of Manev and Schwarzschild type."""
    d = sp.Symbol("d", positive=True)
    for b, expected in (
        (2, d**2 / (3 * (3 * d + 8) ** 2)),
        (3, (d**2 - 3) ** 2 / (27 * (d**2 + 5) ** 2)),
    ):
        psi = -sp.diff(1 / d + d**-b, d) / d
        kappa = sp.simplify(-d * sp.diff(psi, d) / psi)
        require(sp.cancel((4 - kappa) ** 2 / (3 * kappa**2) - expected) == 0, "Closed form")
        require(sp.limit(expected, d, sp.oo) == sp.Rational(1, 27), "Newtonian limit")
        if b == 3:
            require(sp.simplify(kappa.subs(d, sp.sqrt(3))) == 4, "Smallest stable size")
    return dict(closed_forms_verified=True)


def check_manev():
    """Appendix F and Fig. F.1. Manev law with mass-dependent coefficients."""
    where = "Appendix F"
    results = {}
    for masses in (np.array([0.98, 0.015, 0.005]), np.array([0.90, 0.07, 0.03])):
        sides, k = manev_triangle(masses, 12)
        z = np.sort_complex(np.roots([1, *cubic(masses, sides, k)]))
        eigenvalues = np.linalg.eigvals(linearization(masses, sides, k)) ** 2
        require(max(min(abs(v - eigenvalues)) for v in z) < 1e-10, "Roots and linearization")
        if classify(masses, sides, k) == "linearly stable":
            for i, text in enumerate(("11.419", "12.250", "12.258")):
                quote(where, f"stable example, side r_{i + 1}", sides[i], text)
            for i, text in enumerate(("-0.805", "-0.529", "-0.280")):
                quote(where, f"stable example, root {i + 1}", z[i].real, text)
        else:
            pair = z[z.imag.argmax()]
            quote(where, "unstable example, real part", pair.real, "-0.412")
            quote(where, "unstable example, imaginary part", pair.imag, "0.722")
    for r0, dependent, common in ((5, "0.0125", "0.0159"), (12, "0.0221", "0.0253"), (40, "0.0318", "0.0334")):
        q = ray_boundary(lambda m: cubic(m, *manev_triangle(m, r0)), 0.5)
        quote(where, f"critical fraction, mass-dependent law, r_0 = {r0}", q, dependent)
        q = critical_q(0.5, manev_bound(r0))
        quote(where, f"critical fraction, common law, r_0 = {r0}", q, common)
    quote(where, "Newtonian critical fraction on m2 = m3", critical_q(0.5), "0.03813")
    return results


def check_isosceles():
    """Appendix D. Isosceles coefficients and existence of the triangle."""
    rng = rng_from_seed(20261210)
    worst = 0.0
    for _ in range(450):
        m1, m = rng.uniform(0.02, 2, 2)
        chi = rng.uniform(0.05, 1.99)
        base, legs = rng.uniform(-5, 5, 2)
        mu = m1 + 2 * m
        mean = (m * base + (m1 + m) * legs) / mu
        D = m * (4 - chi**2) / (4 * mu**2)
        closed = [
            8 - 2 * mean,
            16 - 8 * mean + (m1 * legs**2 + 2 * m * legs * base) / mu
            + D * legs * (m * chi**2 * legs + 2 * m1 * base),
            D * legs * (m * chi**2 * legs * (4 - base) + 2 * m1 * base * (4 - legs)),
        ]
        worst = max(worst, max(abs(cubic([m1, m, m], [chi, 1, 1], [base, legs, legs]) - closed)))
    require(worst < 1e-11, "Isosceles coefficients")
    # Existence for coefficients that satisfy the weak triangle inequalities.
    for beta in ([0, 0, 0], [0, 1, 1], [1, 2, 3], [0, 200, 200]):
        for a, b in ((0.1, 0.4), (1, 2), (1, 3), (2, 9)):
            sides = [
                brentq(lambda r: a * r ** (-a - 2) + v * b * r ** (-b - 2) - 1, 0.1, 1000)
                for v in beta
            ]
            require(2 * max(sides) < sum(sides), "Existence of the triangle")
    return dict(largest_coefficient_error=worst)


def sign_pattern(expression, x, left):
    """Exact zeros and signs of a rational function on (left, 1) by Sturm sequences."""
    numerator, denominator = (sp.Poly(part, x) for part in sp.fraction(sp.factor(expression)))

    def zeros_inside(poly):
        (degree,), reduced = poly.deflate()
        count = reduced.count_roots(left**degree, 1)
        return int(count) - int(poly.eval(left) == 0) - int(poly.eval(1) == 0)

    require(zeros_inside(denominator) == 0, "Pole on a branch")
    boxes = [
        box
        for box, _ in numerator.intervals(inf=left, sup=1, eps=sp.Rational(1, 10**14))
        if box[0] > left and box[1] < 1
    ]
    require(len(boxes) == zeros_inside(numerator), "Zeros not isolated")
    signs, last = [], left
    for low, high in [*boxes, (sp.Integer(1), sp.Integer(1))]:
        t = (last + low) / 2
        signs.append(int(sp.sign(numerator.eval(t) * denominator.eval(t))))
        last = high
    return [float((low + high) / 2) for low, high in boxes], signs


def check_two_distances():
    """Sect. 5.4 and Appendix E. Stable intervals of the isosceles branches, equal masses."""
    x = sp.Symbol("x")
    unit = (sp.Integer(1),) * 3
    half = sp.Rational(1, 2)  # I1 is collinear at d1/d2 = 1/2
    results = {}
    for b, printed in ((2, ("0.51392", "0.68713")), (3, ("0.44686", "0.47854"))):
        law = (3, b + 2)
        zeros, signs = sign_pattern(cubic_sin2(unit, *isosceles_branch(x, *law, "I1"))[2], x, half)
        require(signs == [1, -1], "c0 on the short-leg branch")
        _, signs = sign_pattern(cubic_sin2(unit, *isosceles_branch(x, *law, "I2"))[2], x, 0)
        require(signs == [-1], "c0 on the long-leg branch")
        for end, position, text in zip(("lower", "upper"), (0.5, zeros[0]), printed):
            name = f"1/r - 1/r^{b}: {end} end of stability, psi/psi_max"
            quote("Appendix E", name, force_ratio(position, *law), text)
    # Lennard-Jones: I1 is never stable. On I2 all four inequalities matter.
    _, signs = sign_pattern(cubic_sin2(unit, *isosceles_branch(x, *LJ, "I1"))[2], x, half)
    require(signs == [-1], "Lennard-Jones I1")
    c = [sp.factor(a) for a in cubic_sin2(unit, *isosceles_branch(x, *LJ, "I2"))]
    require(sign_pattern(c[0], x, 0)[1] == [1], "c2 on I2")
    (x1,), signs1 = sign_pattern(c[1], x, 0)
    (x0,), signs0 = sign_pattern(c[2], x, 0)
    (xa, xb), signs_disc = sign_pattern(discriminant(*c), x, 0)
    require(signs1 == [-1, 1] and signs0 == [1, -1] and signs_disc == [1, -1, 1], "Signs on I2")
    require(xa < x1 < xb < x0, "Order of the zeros on I2")
    where = "Appendix E"
    for name, position, level, inertia in (
        ("I2 stability ends (Disc = 0)", xb, "0.9557", "0.61864"),
        ("I2 stability ends (c0 = 0)", x0, "0.9826", "0.61144"),
    ):
        ratio = force_ratio(position, *LJ)
        quote(where, f"{name}, psi/psi_max", ratio, level)
        value = half_inertia(lj_triangle("I2", ratio)[0])
        results[name] = quote(where, f"{name}, half-inertia", value, inertia)
    # Window obtained numerically by Corbera, Llibre and Perez-Chavela, Theorem 11(e*).
    require(0 < 0.6115 - results["I2 stability ends (c0 = 0)"] < 2e-4, "Published window")
    require(0 < results["I2 stability ends (Disc = 0)"] - 0.6185 < 2e-4, "Published window")
    quote(where, "half-inertia at the fold", LJ_PEAK**2 / 2, "0.602536")
    # E2 is stable down to kappa = 2, where r^6 = 2 and the half-inertia is 2^(-2/3).
    require(abs(lj_kappa(2 ** (1 / 6)) - 2) < 1e-12, "End of stability on E2")
    sides, k = lj_triangle("I2", 0.99)
    z = np.sort(np.roots([1, *cubic([0.1, 0.45, 0.45], sides, k)]).real)
    for i, text in enumerate(("-5.391", "-2.519", "-0.0833")):
        quote(where, f"I2 with masses (0.1, 0.45, 0.45), root {i + 1}", z[i], text)
    return results


def check_fold_fractions(draws=2_000_000):
    """Appendix E. Fraction of all mass triples for which each isosceles branch is stable."""
    where = "Appendix E, fold"
    u = sp.Symbol("u")
    limit = float(sp.Integral(1 - (1 + u * (1 - u)) ** -2, (u, 0, 1)).evalf())
    quote(where, "stable fraction in the limit of the fold", limit, "0.25567")
    results = dict(draws_per_branch=draws)
    rng = rng_from_seed(12345)
    for branch, printed in (("I1", "0.246"), ("I2", "0.266")):
        shape = isosceles_branch(lj_x(1 - 1e-4), *LJ, branch)
        stable = 0
        for _ in range(draws // 50_000):
            # The gaps between two sorted uniform numbers are uniform in area on the simplex.
            a, b = np.sort(rng.random((50_000, 2)), axis=1).T
            stable += np.count_nonzero(strict(*cubic_sin2((a, b - a, 1 - b), *shape)))
        fraction = stable / draws
        quote(where, f"stable fraction of {branch} at y = 1e-4", fraction, printed)
        error = np.sqrt(fraction * (1 - fraction) / draws)
        results[branch] = dict(fraction=fraction, standard_error=error)
        quote(where, f"standard error of {branch}", error, "3e-4")
    return results


CHECKS = (
    check_cubic,
    check_boundary,
    check_resonance_sample,
    check_energy,
    check_modes,
    check_radiation,
    check_oblateness,
    check_prolate,
    check_oblate_resonances,
    check_solar_system,
    check_common_laws,
    check_manev,
    check_isosceles,
    check_two_distances,
    check_fold_fractions,
)


# =============================================================================
# 4. Figures
# =============================================================================

MM = 1 / 25.4
ONE_COLUMN, TWO_COLUMNS = 88 * MM, 180 * MM  # A&A widths, inches
BLUE, VERMILION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GRAY, INK = "#8c8c8c", "#222222"
BLUES = ["#519ced", "#2370cd", "#0f4a96", "#082a5c"]
OBLATE_BLUES = ["#6aabf1", "#2370cd", "#0e3d7e"]

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.2,
    "legend.frameon": False,
    "legend.handlelength": 2.6,
    "pdf.fonttype": 42,
    "figure.dpi": 110,
}


def _figure(width, height_mm):
    plt.rcParams.update(STYLE)
    return plt.figure(figsize=(width, height_mm * MM), layout="constrained")


def _reference_lines(ax, x=(), y=()):
    for value in x:
        ax.axvline(value, color=GRAY, linewidth=0.5, zorder=0)
    for value in y:
        ax.axhline(value, color=GRAY, linewidth=0.5, zorder=0)


def _letter(ax, text, x=0.03, y=0.95):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, ha="left", va="top")


def _ticks(axis, values, labels=None):
    if labels is None:
        labels = [f"{value:g}".replace("-", "\N{MINUS SIGN}") for value in values]
    axis.set_ticks(values, labels)


def save_figure(fig, name, folder="figures"):
    """Write folder/name.pdf after enlarging labels with sub- or superscripts to 10 pt."""
    texts = list(fig.texts)
    for legend in fig.legends:
        texts += legend.get_texts()
    for ax in fig.axes:
        texts += [ax.xaxis.label, ax.yaxis.label, *ax.texts]
        texts += ax.get_xticklabels() + ax.get_yticklabels()
        if ax.get_legend():
            texts += ax.get_legend().get_texts()
    for text in texts:
        content = text.get_text()
        if "$" in content and ("_" in content or "^" in content):
            text.set_fontsize(max(10.0, text.get_fontsize()))
    fig.canvas.draw()  # the constrained layout settles in two passes
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".pdf")
    fig.savefig(path, metadata={"CreationDate": None})
    return path


def figure_notation():
    """Fig. 1. Bodies, sides and interior angles."""
    fig = _figure(ONE_COLUMN, 58)
    ax = fig.add_subplot()
    corners = np.array([[1.2, 2.5], [-1.6, 0.0], [2.4, 0.0]])
    closed = np.vstack([corners, corners[0]])
    ax.plot(closed[:, 0], closed[:, 1], color="black", linewidth=1.0)
    ax.plot(corners[:, 0], corners[:, 1], "o", color="black", markersize=4)
    label = dict(ha="center", va="center", fontsize=9)
    for k, offset in enumerate([(0.0, 0.26), (-0.36, -0.16), (0.36, -0.16)]):
        i, j = (k + 1) % 3, (k + 2) % 3
        ax.text(*(corners[k] + offset), f"$m_{k + 1}$", **label)
        middle = (corners[i] + corners[j]) / 2
        outward = middle - corners.mean(axis=0)
        ax.text(*(middle + 0.27 * outward / np.linalg.norm(outward)), f"$r_{k + 1}$", **label)
        to_i, to_j = corners[i] - corners[k], corners[j] - corners[k]
        start = np.arctan2(to_i[1], to_i[0])
        sweep = (np.arctan2(to_j[1], to_j[0]) - start) % (2 * np.pi)
        arc = start + np.linspace(0, sweep, 40)
        ax.plot(
            corners[k, 0] + 0.48 * np.cos(arc),
            corners[k, 1] + 0.48 * np.sin(arc),
            color="black",
            linewidth=0.6,
        )
        middle_angle = start + sweep / 2
        position = corners[k] + 0.82 * np.array([np.cos(middle_angle), np.sin(middle_angle)])
        ax.text(*position, f"$A_{k + 1}$", **label)
    ax.set(xlim=(-2.3, 3.1), ylim=(-0.6, 3.0), aspect="equal")
    ax.axis("off")
    return fig


def figure_oblate():
    """Fig. 2. Stable regions with one oblate body: restricted limit and three finite masses."""
    eta = np.linspace(0, 0.1, 101)
    larger = np.array([restricted_boundary(e, True) for e in eta])
    smaller = np.array([restricted_boundary(e, False) for e in eta])
    fig = _figure(TWO_COLUMNS, 72)
    left, right = fig.subplots(1, 2)

    _reference_lines(left, y=[U_NEWTON])
    left.fill_between(eta, 0, larger, color=BLUE, alpha=0.14, linewidth=0, zorder=0)
    left.fill_between(eta, larger, smaller, color=VERMILION, alpha=0.14, linewidth=0, zorder=0)
    left.text(0.094, 0.0045, "stable", ha="right", va="center", color=BLUE)
    left.text(0.094, 0.0415, "unstable", ha="right", va="center", color=INK)
    left.plot(eta, larger, color=BLUE, ls="-", label=r"$\eta_1$, double root of $P_2$")
    left.plot(eta, U_NEWTON + SLOPE_LARGER * eta, color=BLUE, ls="--", label=r"$\eta_1$, first order")
    left.plot(eta, smaller, color=VERMILION, ls="-.", label=r"$\eta_2$, double root of $P_2$")
    left.plot(eta, U_NEWTON + SLOPE_SMALLER * eta, color=VERMILION, ls=":", label=r"$\eta_2$, first order")
    left.set(xlim=(0, 0.1), ylim=(0, 0.045))
    _ticks(left.xaxis, [0, 0.02, 0.04, 0.06, 0.08, 0.1])
    _ticks(left.yaxis, [0, 0.01, 0.02, 0.03, U_NEWTON], ["0", "0.01", "0.02", "0.03", "0.0385"])
    left.set_xlabel(r"oblateness $\eta_1$ (larger primary) or $\eta_2$ (smaller primary)")
    left.set_ylabel(r"critical $m_2/(m_1+m_2)$")
    left.legend(loc="lower left", borderaxespad=0.6)
    _letter(left, "(a)")

    for n, value in enumerate((0.0, 0.01, 0.03)):
        sides, k = one_oblate_body(1.5 * value)
        q = [ray_boundary(lambda m: cubic(m, sides, k), h) for h in np.linspace(1, 0, 81)]
        curve = np.array([fractions(q_c, h)[1:] for q_c, h in zip(q, np.linspace(1, 0, 81))])
        closed = np.vstack([[0, 0], curve, [0, 0]])
        right.fill(closed[:, 0], closed[:, 1], color=BLUE, alpha=0.10, linewidth=0, zorder=0)
        right.plot(
            curve[:, 0], curve[:, 1], color=OBLATE_BLUES[n], ls=["-", "--", "-."][n],
            label=rf"$\eta_1={value:g}$",
        )
    right.text(0.006, 0.006, "stable", ha="left", va="center", color=BLUE)
    right.text(0.030, 0.022, "unstable", ha="left", va="center", color=INK)
    right.set(xlim=(0, 0.045), ylim=(0, 0.045), xlabel=r"$m_2/\mu$", ylabel=r"$m_3/\mu$")
    _ticks(right.xaxis, [0, 0.01, 0.02, 0.03, 0.04])
    _ticks(right.yaxis, [0, 0.01, 0.02, 0.03, 0.04])
    right.legend(loc="upper right", borderaxespad=0.6)
    _letter(right, "(b)")
    return fig


def figure_common_law():
    """Fig. 3. Largest stable mass parameter for a law common to the three pairs."""
    fig = _figure(TWO_COLUMNS, 78)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 4.2])
    strip = fig.add_subplot(grid[0, 0])
    left = fig.add_subplot(grid[1, 0], sharex=strip)
    right = fig.add_subplot(grid[:, 1])

    kappa = np.r_[np.linspace(0, 2, 5), np.linspace(2, 4, 401), np.linspace(4, 5.5, 5)]
    _reference_lines(left, x=[2, 3, 4], y=[1 / 27, 1 / 3])
    left.plot(kappa, [common_law_bound(k) for k in kappa], color=BLUE)
    left.set(xlim=(0, 5.5), ylim=(-0.012, 0.4))
    _ticks(left.xaxis, [0, 1, 2, 3, 4, 5])
    _ticks(left.yaxis, [0, 1 / 27, 0.1, 0.2, 1 / 3], ["0", "1/27", "0.1", "0.2", "1/3"])
    left.set_xlabel(r"stiffness $\kappa$")
    left.set_ylabel(r"largest stable $f$")
    _letter(left, "(a)")

    _reference_lines(strip, x=[2, 3, 4])
    strip.plot([3], [2], "o", markersize=4, color=INK)
    strip.plot([3, 4], [1, 1], color=INK)
    strip.plot([3, 5], [0, 0], color=INK)
    strip.plot([3, 4, 3, 5], [1, 1, 0, 0], "o", markersize=4, mfc="white", mec=INK, mew=0.9)
    strip.set_ylim(-0.6, 2.6)
    _ticks(strip.yaxis, [0, 1, 2], [r"$1/r+1/r^3$", r"$1/r+1/r^2$", r"$1/r$"])
    strip.tick_params(axis="x", labelbottom=False)
    strip.tick_params(axis="y", length=0, labelsize=10)

    d = np.logspace(-1, 3, 801)
    _reference_lines(right, x=[np.sqrt(3)], y=[1 / 27])
    right.plot(d, manev_bound(d), color=BLUE, ls="-", label=r"$g=1/r+1/r^2$")
    right.plot(d, schwarzschild_bound(d), color=VERMILION, ls="--", label=r"$g=1/r+1/r^3$")
    right.set_xscale("log")
    right.set(xlim=(0.1, 1000), ylim=(-0.0013, 0.043))
    _ticks(right.xaxis, [0.1, 1, np.sqrt(3), 10, 100, 1000], ["0.1", "1", r"$\sqrt{3}$", "10", "100", "1000"])
    _ticks(right.yaxis, [0, 0.01, 0.02, 0.03, 1 / 27], ["0", "0.01", "0.02", "0.03", "1/27"])
    right.set_xlabel(r"side $d$")
    right.set_ylabel(r"largest stable $f$")
    right.legend(loc="lower right", borderaxespad=0.6)
    _letter(right, "(b)")
    return fig


def figure_manev():
    """Fig. F.1. Manev law: common coefficient against mass-dependent coefficients."""

    def common(r0, h):
        return critical_q(h, manev_bound(r0))

    def dependent(r0, h, scan=True):
        return ray_boundary(lambda m: cubic(m, *manev_triangle(m, r0)), h, scan)

    fig = _figure(TWO_COLUMNS, 74)
    left, right = fig.subplots(1, 2)
    sizes, rays = (2, 5, 12, 40), np.linspace(1, 0, 41)
    for r0, color in zip(sizes, BLUES):
        for boundary, style in ((common, "-"), (dependent, "--")):
            curve = np.array([fractions(boundary(r0, h), h)[1:] for h in rays])
            left.plot(curve[:, 0], curve[:, 1], color=color, ls=style)
    left.set(xlim=(0, 0.042), ylim=(0, 0.042), xlabel=r"$m_2/\mu$", ylabel=r"$m_3/\mu$")
    _ticks(left.xaxis, [0, 0.01, 0.02, 0.03, 0.04])
    _ticks(left.yaxis, [0, 0.01, 0.02, 0.03, 0.04])
    handles = [Line2D([], [], color=c, label=rf"$r_0={r0}$") for r0, c in zip(sizes, BLUES)]
    handles.append(Line2D([], [], color=GRAY, ls="-", label="common law"))
    handles.append(Line2D([], [], color=GRAY, ls="--", label="mass-dependent law"))
    left.legend(handles=handles, loc="upper right", borderaxespad=0.6)
    _letter(left, "(a)", y=0.97)

    grid = np.logspace(0, 3, 61)
    newton = critical_q(0.5)
    _reference_lines(right, y=[newton])
    right.plot(grid, [common(r0, 0.5) for r0 in grid], color=INK, ls="-", label="common law")
    values = [dependent(r0, 0.5, scan=False) for r0 in grid]
    right.plot(grid, values, color=INK, ls="--", label="mass-dependent law")
    for r0, color in zip(sizes, BLUES):
        marker = dict(markersize=4.5, color=color, mec=INK, mew=0.5)
        right.plot([r0], [common(r0, 0.5)], "o", **marker)
        right.plot([r0], [dependent(r0, 0.5)], "s", **marker)
    right.set_xscale("log")
    right.set(xlim=(1, 1000), ylim=(0, 0.047))
    _ticks(right.xaxis, [1, 10, 100, 1000])
    _ticks(right.yaxis, [0, 0.01, 0.02, 0.03, newton], ["0", "0.01", "0.02", "0.03", "0.0381"])
    right.set_xlabel(r"size $r_0$")
    right.set_ylabel(r"largest stable $(m_2+m_3)/\mu$")
    right.legend(loc="lower right", borderaxespad=0.6)
    _letter(right, "(b)", y=0.97)
    return fig


def figure_krein():
    """Fig. C.1. Eigenvalues of the pencil; the slope at each zero is the sign of the mode energy."""
    colors, styles = [BLUE, VERMILION, GREEN, PURPLE], ["-", "--", "-.", ":"]

    def zero(sign):
        face = INK if sign > 0 else "white"
        return dict(marker="o", markersize=4.5, mfc=face, mec=INK, mew=0.9, ls="none")

    fig = _figure(TWO_COLUMNS, 73)
    axes = fig.subplots(1, 3, width_ratios=[1.12, 1.12, 0.84])
    panels = (
        ("Newtonian", 1.25, (-0.09, 0.12), [0, 0.4, 0.8, 1.2], [-0.05, 0, 0.05, 0.1], "(a)"),
        ("Lennard-Jones I1", 2.6, (-2.6, 2.6), [0, 1, 2], [-2, -1, 0, 1, 2], "(b)"),
    )
    for ax, (name, top, y_range, x_ticks, y_ticks, letter) in zip(axes, panels):
        m, r, k, signs = MODE_EXAMPLES[name]
        Omega = np.linspace(0, top, 1001)
        branches = pencil_branches(m, r, k, Omega)
        _reference_lines(ax, y=[0])
        for n in range(4):
            ax.plot(Omega, branches[:, n], color=colors[n], ls=styles[n])
        frequencies = mode_frequencies(m, r, k)
        for value, sign in zip(frequencies, signs):
            ax.plot([value], [0], zorder=5, **zero(sign))
        ax.set(xlim=(0, top), ylim=y_range)
        _ticks(ax.xaxis, x_ticks)
        _ticks(ax.yaxis, y_ticks)
        _letter(ax, letter)
    axes[0].set_ylabel(r"eigenvalues of $\mathrm{\mathsf{L}}^{\!\prime}_{\Omega}$")
    axes[1].set_xlabel(r"frequency $\Omega$ (units of $\omega$)")

    detail, first = axes[2], frequencies[0]
    Omega = np.linspace(0, 0.2, 401)
    _letter(detail, "detail of (b)")
    _reference_lines(detail, y=[0])
    detail.plot(Omega, pencil_branches(m, r, k, Omega)[:, 2], color=colors[2], ls=styles[2])
    detail.plot([first], [0], zorder=5, **zero(signs[0]))
    detail.set(xlim=(0, 0.2), ylim=(-0.0025, 0.0025))
    _ticks(detail.xaxis, [0, first], ["0", f"{first:.3f}"])
    _ticks(detail.yaxis, [-0.0015, 0])
    names = ("lowest", "second", "third", "highest")
    handles = [Line2D([], [], color=c, ls=s, label=n) for c, s, n in zip(colors, styles, names)]
    handles.append(Line2D([], [], label=r"zero, $\varsigma=+1$", **zero(1)))
    handles.append(Line2D([], [], label=r"zero, $\varsigma=-1$", **zero(-1)))
    fig.legend(handles=handles, loc="outside lower center", ncols=6, columnspacing=1.2)
    return fig


def figure_lennard_jones():
    """Fig. E.1. The four Lennard-Jones branches of three unit masses and where they are stable."""
    unit = (1.0, 1.0, 1.0)

    def inertia(branch, level):
        return LJ_PEAK**2 / 2 if level == 1 else half_inertia(lj_triangle(branch, level)[0])

    def margin(branch, level):
        c = cubic(unit, *lj_triangle(branch, level))
        return min(discriminant(*c), *c)

    # Ends of the stable segments, as levels psi/psi_max.
    disc_zero = brentq(lambda y: margin("I2", y), 0.90, 0.97, xtol=1e-15)
    c0_zero = brentq(lambda y: margin("I2", y), 0.97, 0.995, xtol=1e-15)
    kappa_two = (2 ** (-4 / 3) - 2 ** (-7 / 3)) / (LJ_PEAK**-8 - LJ_PEAK**-14)
    # name: (lowest level, ends, color, line style). I1 starts at its collinear limit.
    branches = {
        "E1": (1e-4, [], BLUE, "-"),
        "E2": (1e-4, [kappa_two], VERMILION, "--"),
        "I1": (force_ratio(0.5, *LJ) + 1e-9, [], GREEN, ":"),
        "I2": (1e-4, [disc_zero, c0_zero], PURPLE, "-."),
    }
    fig = _figure(ONE_COLUMN, 110)
    overview, detail = fig.subplots(2, 1, height_ratios=[1, 1.12])
    zoom_x, zoom_y = (0.590, 0.637), (0.938, 1.006)
    thick, thin, upper = 2, 0.8, 1 - 1e-9
    keys = []
    for name, (lowest, ends, color, style) in branches.items():
        levels = np.sort(upper - (upper - lowest) * np.linspace(0, 1, 700) ** 2)
        limits, widths = [lowest, *ends, 1.0], set()
        for low, high in zip(limits, limits[1:]):
            part = np.r_[low, levels[(levels > low) & (levels < high)], high]
            width = thick if margin(name, (low + high) / 2) > 0 else thin
            widths.add(width)
            for ax in (overview, detail):
                ax.plot([inertia(name, y) for y in part], part, color=color, ls=style, linewidth=width)
        keys.append(
            tuple(Line2D([], [], color=color, ls=style, linewidth=w) for w in sorted(widths, reverse=True))
        )
    overview.set(xlim=(0.49, 0.68), ylim=(0, 1.065))
    _ticks(overview.xaxis, [0.50, 0.55, 0.60, 0.65])
    _ticks(overview.yaxis, [0, 0.25, 0.5, 0.75, 1])
    overview.add_patch(
        Rectangle((zoom_x[0], zoom_y[0]), np.ptp(zoom_x), np.ptp(zoom_y), fc="none", ec=GRAY, lw=0.7)
    )
    detail.set(xlim=zoom_x, ylim=zoom_y)
    _ticks(detail.yaxis, [0.94, 0.96, 0.98, 1])
    marks = [(inertia("I2", c0_zero), c0_zero), (inertia("I2", disc_zero), disc_zero)]
    marks.append((inertia("E2", kappa_two), kappa_two))
    fold = LJ_PEAK**2 / 2
    positions = [fold, *(mark[0] for mark in marks)]
    _ticks(detail.xaxis, positions, [f"{value:.4f}" for value in positions])
    open_marker = dict(mfc="white", mec=INK, mew=0.7, ls="none")
    for ax in (overview, detail):
        ax.plot(fold, 1, marker="D", markersize=4, zorder=5, **open_marker)
        ax.set_ylabel(r"$\psi_*/\psi_{\max}$")
    detail.plot(*zip(*marks), marker="o", markersize=3.4, zorder=5, **open_marker)
    detail.set_xlabel(r"half-inertia $I_{\mathrm{CLP}}$")
    names = [rf"$\mathrm{{{name[0]}}}_{name[1]}$" for name in branches]
    fig.legend(
        keys, names, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)},
        loc="outside upper center", ncols=4, columnspacing=0.9, handlelength=3.4, handletextpad=0.4,
    )
    state = [
        Line2D([], [], color=INK, linewidth=thick, label="linearly stable"),
        Line2D([], [], color=INK, linewidth=thin, ls="--", label="not linearly stable"),
        Line2D([], [], marker="D", markersize=4, label="fold", **{**open_marker, "mew": 1.0}),
        Line2D([], [], marker="o", markersize=3.4, label="stability boundary", **{**open_marker, "mew": 1.0}),
    ]
    fig.legend(handles=state, loc="outside lower center", ncols=2)
    return fig


if __name__ == "__main__":
    for check in CHECKS:
        check()
        print(f"[ok] {check.__name__}: {check.__doc__.splitlines()[0]}")
    print(f"\n{len(QUOTED)} numbers of the paper reproduced at their printed precision.")
