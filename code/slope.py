"""Numerical examples of the right-tail derivative bounds.

The free calculation solves H(z)=x in the complex plane at five physical x
values. It then differences the densities. The classical example uses
Fourier inversion and a stationary point of the kernel's derivative.
"""
from cmath import exp
from math import cos, gamma, pi, sin, sqrt
from scipy.integrate import quad
from scipy.optimize import brentq


def atoms(a, exponent, coefficient):
    """a is the second large atom. Put the remaining tail at the third."""
    r = sqrt(a)
    p = coefficient * r**(-exponent)
    q = coefficient * a**(-exponent)
    t = coefficient * (a*a)**(-exponent)
    if not 0 < t < q < p < 1:
        raise ValueError("increase a")
    return ((0., 1-p), (r, p-q), (a, q-t), (a*a, t))


def free_slope(alpha, rho, time, delta, ratio):
    # In z=a+eta*w and x=a+eta*v coordinates, delta=eta/a.
    theta = pi*alpha*rho
    B = time*sin(theta)
    a = (B/delta)**(1/alpha)
    L = ratio*8*(1+alpha)*B**3/(3*sqrt(3))
    points = atoms(a, 3*alpha, L)
    c = -time*exp(1j*theta)/B

    def scaled_density(v):
        # Return pi*a*p(x) by iteration, without differentiating the inverse.
        w = v - c
        for _ in range(50):
            g = sum(m/((1-s/a)+delta*w) for s, m in points)
            nxt = v - c*g**(alpha-1)
            if not nxt.imag > 0:
                raise ArithmeticError("root left upper half plane")
            if abs(nxt-w) < 2e-15*(1+abs(w)):
                return -g.imag
            w = nxt
        raise ArithmeticError("no convergence")

    v = c.real - 1/sqrt(3)
    h = 0.003
    f = scaled_density
    derivative = (f(v-2*h)-8*f(v-h)+8*f(v+h)-f(v+2*h))/(12*h)
    x_over_a = 1 + delta*v
    slope = (B/delta**2)*derivative*x_over_a**(2+alpha)
    target = -(1+alpha)*B + 3*sqrt(3)*L/(8*B**2)
    return slope, target


def classical_example():
    # Symmetric kernel with characteristic function exp(-|u|^alpha).
    alpha = 1.5
    cp = -1/(2*gamma(-alpha)*cos(pi*alpha/2))

    def second(x):
        return -quad(lambda u: u*u*exp(-u**alpha).real*cos(x*u),
                     0, 16, epsabs=1e-12)[0]/pi

    def first(x):
        if abs(x) < 5:
            return -quad(lambda u: u*exp(-u**alpha).real*sin(x*u),
                         0, 16, epsabs=1e-12)[0]/pi
        # Turn and scale the ray. Subtract the integral of the bare linear
        # term, whose real part is zero, to keep relative accuracy in the tail.
        from numpy import expm1
        z = exp(-1j*pi/6)
        def integrand(v):
            u = z*v
            return (-1j*u*z*exp(-1j*u)*expm1(-(u/abs(x))**alpha)).real
        v = quad(integrand, 0, 145, epsabs=1e-13*abs(x)**(-alpha), epsrel=2e-10)[0]
        return (1 if x > 0 else -1)*v/(pi*x**2)

    shift = brentq(second, -3, -0.01)
    M = first(shift)
    a = 1e5
    for factor in (.6, 1.4):
        L = factor*(1+alpha)*cp/M
        x = a + shift
        law = atoms(a, 2+alpha, L)
        slope = x**(2+alpha)*sum(m*first(x-s) for s,m in law)
        target = -(1+alpha)*cp + M*L
        if abs(slope-target) > .001:
            raise AssertionError((slope, target))
        print(f"classical  ratio={factor:.1f}  scaled={slope:.7f}  limit={target:.7f}")


def main():
    classical_example()
    for alpha, rho, time in ((.55,.2,1.3), (.8,.65,1.), (1.3,.6,.8), (1.5,.5,1.), (1.85,.48,1.2)):
        for ratio in (.75, 1.25):
            s1, limit = free_slope(alpha, rho, time, .001, ratio)
            s2, _ = free_slope(alpha, rho, time, .00001, ratio)
            if abs(s2-limit) > .002*(1+abs(limit)) or s2*limit <= 0:
                raise AssertionError((alpha, rho, time, ratio, s1, s2, limit))
            print(f"free  alpha={alpha:.2f} rho={rho:.2f} t={time:.1f} ratio={ratio:.2f}"
                  f"  scaled={s1:.7f}, {s2:.7f}  limit={limit:.7f}")


if __name__ == "__main__":
    main()
