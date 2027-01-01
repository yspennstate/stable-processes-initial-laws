"""Numerical checks for main.tex.  requires NumPy and SciPy.

F1  free stable density (mu = delta_0): the angle parametrisation, one mode, sin(chi) >= |alpha-1| sin(theta)
F2  free case, failure above the threshold: one far atom of mass m with m a^{3 alpha} large gives a
    second local maximum of the density of mu [+] T_1 next to the atom
F3  free case, below the threshold: m a^{3 alpha} small gives no second maximum there
F4  free case, one-sided: H is real on the gap, H' > 1/2 at its midpoint
C1  classical: rotated-contour formula for g', tail constant -(1+alpha) c_+ x^{-alpha-2}
C2  classical, one-sided, alpha > 1: the far side of g' is exponentially small
C3  classical, two-sided: one far atom, derivative of the mixture above and below the threshold
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

FAILED = []


def report(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + info if info else ""))
    if not ok:
        FAILED.append(name)


# ---------------------------------------------------------------- free side
def bconst(alpha, rho):
    """phi(z) = b z^{1-alpha}, b = -exp(i pi alpha rho)."""
    return -np.exp(1j * np.pi * alpha * rho)


def G(w, atoms):
    return sum(m / (w - a) for a, m in atoms)


def dG(w, atoms):
    return -sum(m / (w - a) ** 2 for a, m in atoms)


def f_of_u(u, alpha, b, atoms):
    """the unique v>0 with Im H(u+iv)=0 (Im H(u+iv)/v is increasing in v)."""
    imH = lambda v: v + (b * G(u + 1j * v, atoms) ** (alpha - 1)).imag
    lo, hi = 1e-12, 1.0
    while imH(hi) <= 0:
        hi *= 2
    if imH(lo) >= 0:
        return 0.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if imH(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def density_curve(us, alpha, b, atoms):
    xs, ps = [], []
    for u in us:
        v = f_of_u(u, alpha, b, atoms)
        w = u + 1j * v
        g = G(w, atoms)
        xs.append((w + b * g ** (alpha - 1)).real)
        ps.append(-g.imag / np.pi)
    return np.array(xs), np.array(ps)


def sign_changes(ps):
    d = np.diff(ps)
    s = np.sign(d[np.abs(d) > 0])
    return int(np.sum(s[1:] != s[:-1]))


# F1
for alpha, rho in [(0.3, 0.5), (0.5, 0.9), (1.5, 0.5), (1.8, 0.47), (1.2, 0.2), (0.7, 0.05)]:
    psi = np.pi * (1 - alpha * rho)
    th = np.linspace(1e-4, np.pi - 1e-4, 20001)
    chi = psi + (alpha - 1) * th
    k = abs(alpha - 1)
    r = (np.sin(chi) / np.sin(th)) ** (1 / alpha)
    w = r * np.exp(1j * th)
    b = bconst(alpha, rho)
    x = w + b * w ** (1 - alpha)
    p = -(1 / w).imag / np.pi
    ok = (np.all(chi > 0) and np.all(chi < np.pi) and np.all(np.sin(chi) >= k * np.sin(th) - 1e-12)
          and np.max(np.abs(x.imag) / (1 + np.abs(x))) < 1e-9 and np.all(np.diff(x.real) < 0)
          and sign_changes(p) == 1)
    report("F1 alpha=%g rho=%g" % (alpha, rho), ok, "max|Im H|/(1+|H|)=%.1e" % np.max(np.abs(x.imag) / (1 + np.abs(x))))

# F2, F3
for alpha, rho, a, beta_fail, beta_ok in [(1.5, 0.5, 100.0, 3.5, 5.5), (1.5, 1 - 1 / 1.5, 100.0, 3.5, 5.5),
                                          (1.8, 0.5, 60.0, 4.2, 6.2), (0.6, 0.5, 1.0e5, 1.45, 2.3)]:
    b = bconst(alpha, rho)
    eta = -b.imag * a ** (1 - alpha)
    for label, beta, want in [("F2 bump", beta_fail, True), ("F3 no bump", beta_ok, False)]:
        m = a ** (-beta)
        atoms = [(0.0, 1 - m), (a, m)]
        us = a + eta * np.linspace(-25, 25, 1001)
        xs, ps = density_curve(us, alpha, b, atoms)
        has = bool(np.any(np.diff(ps) > 0))
        report("%s alpha=%g rho=%.3f a=%g m=a^-%g" % (label, alpha, rho, a, beta), has == want and np.all(np.diff(xs) > 0),
               "m a^{3 alpha}=%.2e, x increasing=%s, mode changes=%d" % (m * a ** (3 * alpha), np.all(np.diff(xs) > 0), sign_changes(ps)))

# F5: a spread initial law below the threshold, whole line
for alpha, rho in [(1.5, 0.45), (0.6, 0.7)]:
    atoms = [(s * a, 0.02 * a ** (-3 * alpha - 0.5)) for a in [2.0, 5.0, 12.0, 30.0, 80.0] for s in (1, -1)]
    atoms.append((0.0, 1 - sum(m for _, m in atoms)))
    us = np.concatenate([-np.geomspace(300, 6, 500), np.linspace(-6, 6, 601)[1:-1], np.geomspace(6, 300, 500)])
    xs, ps = density_curve(us, alpha, bconst(alpha, rho), atoms)
    report("F5 spread law alpha=%g rho=%g" % (alpha, rho), np.all(np.diff(xs) > 0) and sign_changes(ps) == 1,
           "mode changes=%d" % sign_changes(ps))

# F4: four-atom truncation plus zero. Weights below machine range round to zero.
for alpha in [1.1, 1.5, 1.9]:
    b = bconst(alpha, 1 - 1 / alpha)
    A = [2.0 ** (2 ** n) for n in range(1, 5)]
    w = [2.0 ** (-n - 2) * np.exp(-a * a) for n, a in enumerate(A, 1)]
    atoms = [(0.0, 1 - sum(w))] + [(-a, m) for a, m in zip(A, w)]
    t = 0.99 * A[1] ** alpha / (18 * (alpha - 1))
    c = -A[1] / 2
    g = G(c + 0j, atoms).real
    boundary = t * b * (abs(g) * np.exp(-1j * np.pi)) ** (alpha - 1)
    hp = 1 - (alpha - 1) * t * (-g) ** (alpha - 2) * (-dG(c + 0j, atoms).real)
    report("F4 alpha=%g" % alpha, g < 0 and abs(boundary.imag) < 1e-9 * abs(boundary) and hp >= 0.5,
           "H'(c)=%.4f, A G(c)=%.3f" % (hp, A[1] * g))


# ---------------------------------------------------------------- classical side
def a_const(alpha, cp, cm):
    """E exp(iuS) = exp(-a u^alpha), u>0, Levy density cp x^{-1-alpha} (x>0), cm |x|^{-1-alpha} (x<0)."""
    return -gamma(-alpha) * (cp * np.exp(-1j * np.pi * alpha / 2) + cm * np.exp(1j * np.pi * alpha / 2))


def gprime(x, alpha, cp, cm):
    """g'(x), x>0, along the ray u = v e^{-i phi}."""
    a = a_const(alpha, cp, cm)
    th = -np.angle(a)
    phi = 0.5 * min(np.pi / 2, (np.pi / 2 - th) / alpha)
    e = np.exp(-1j * phi)

    def f(v):
        u = v * e
        # The bare linear term has purely imaginary integral. Remove it
        # before quadrature so the tail is not a small cancellation.
        return -1j * u * np.exp(-1j * u * x) * np.expm1(-a * u ** alpha) * e

    top = 60.0 / (x * np.sin(phi))
    re = quad(lambda v: f(v).real, 0, top, limit=400, epsabs=0, epsrel=1e-10)[0]
    return re / np.pi


def gprime_line(x, alpha, cp, cm):
    """g'(x) from the integral along the real axis."""
    a = a_const(alpha, cp, cm)
    top = (50.0 / a.real) ** (1 / alpha)
    return quad(lambda u: (-1j * u * np.exp(-1j * u * x - a * u ** alpha)).real, 0, top,
                limit=800, epsabs=1e-13)[0] / np.pi


for alpha, cp, cm in [(0.5, 0.4, 0.4), (0.8, 0.6, 0.1), (1.4, 0.3, 0.7), (1.7, 0.5, 0.5)]:
    agree = max(abs(gprime(x, alpha, cp, cm) - gprime_line(x, alpha, cp, cm)) for x in [1.0, 3.0])
    x = 4000.0 if alpha < 1 else 300.0
    ratio = gprime(x, alpha, cp, cm) / (-(1 + alpha) * cp * x ** (-alpha - 2))
    report("C1 alpha=%g c+=%g c-=%g" % (alpha, cp, cm), agree < 1e-7 and abs(ratio - 1) < 0.1,
           "ray/line diff=%.1e, tail ratio at x=%g: %.4f" % (agree, x, ratio))

for alpha in [1.3, 1.6]:
    # positive jumps only: the left side of g' (x<0) is exponentially small; -x>0 with c+, c- swapped
    vals = [abs(gprime_line(-x, alpha, 0.5, 0.0)) for x in [2.0, 4.0, 6.0]]
    kappa = (1 - 1 / alpha) * (0.5 * gamma(-alpha) * alpha) ** (-1 / (alpha - 1))
    bound = [np.exp(-kappa * x ** (alpha / (alpha - 1))) for x in [2.0, 4.0, 6.0]]
    report("C2 alpha=%g" % alpha, vals[0] > vals[1] > vals[2] and vals[2] < 50 * bound[2] + 1e-10,
           "|g'(-x)| = %s ; exp(-kappa x^b) = %s" % (["%.1e" % v for v in vals], ["%.1e" % v for v in bound]))

# C3: (1-m) g'(x) + m g'(x-a) just left of the atom (x = a-1), symmetric kernel
for alpha in [0.7, 1.5]:
    c = 0.5
    one = gprime(1.0, alpha, c, c)
    slope = -one            # g'(-1) = -g'(1) for the symmetric law
    for beta, want in [(alpha + 1.5, True), (alpha + 2.5, False)]:
        a = 1.0e5
        m = a ** (-beta)
        val = (1 - m) * gprime(a - 1.0, alpha, c, c) + m * slope
        report("C3 alpha=%g m=a^-%g" % (alpha, beta), (val > 0) == want, "q'(a-1)=%.2e" % val)

if FAILED:
    raise AssertionError(FAILED)
print("ALL PASS")
