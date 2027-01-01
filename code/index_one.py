"""Index one. Compare two inversion contours and check the free logarithmic boundary."""
from cmath import exp, log
from math import atan, cos, log as ln, pi, sin, sqrt
from scipy.integrate import quad
from scipy.optimize import brentq
from slope import atoms


def direct(x, cp, cm):
    a = pi*(cp+cm)/2
    d = cp-cm
    def integrand(u):
        return -u*sin(x*u+d*u*ln(u))*exp(-a*u).real
    return quad(integrand, 0, 45/a, epsabs=2e-12, epsrel=2e-11, limit=400)[0]/pi


def shifted(x, cp, cm):
    a = pi*(cp+cm)/2
    d = cp-cm
    def down(v):
        s = v/x
        return -s*exp(-v-d*s*ln(s)).real*sin(pi*cp*s)/x
    def across(v):
        z = v-1j
        return (-1j*z*exp(-1j*x*z-a*z-1j*d*z*log(z))).real
    vertical = quad(down, 0, min(x, 75.), epsabs=1e-12/x**3, epsrel=2e-10)[0]
    horizontal = 0. if x > 100 else quad(across, 0, 55/a, epsabs=1e-13, limit=400)[0]
    return (vertical+horizontal)/pi


def light(x, c):
    # The saddle is on a vertical line in the Laplace variable.
    r = exp(x/c-1).real
    def kernel(v):
        z = r*(1-1j*v)
        return (r*z*exp(c*z*log(z)-x*z)).real
    return quad(kernel, 0, 55/(c*r), epsabs=1e-14, epsrel=1e-10, limit=300)[0]/pi


def free_mode(bp,bm):
    ell = (bp-bm)/pi
    def y(theta):
        return bp-ell*theta
    def slope(theta):
        return 2*cos(theta)/sin(theta)+ell/y(theta)
    theta = brentq(slope, 1e-8, pi-1e-8)
    curvature = -2/sin(theta)**2+(ell/y(theta))**2
    if curvature >= 0:
        raise AssertionError("degenerate mode")
    last_x = float('inf')
    for j in range(1, 300):
        angle = j*pi/300
        z = y(angle)/sin(angle)*exp(1j*angle)
        x = z+ell*log(z)-1j*bp
        if not (abs(x.imag)<1e-12 and x.real<last_x):
            raise AssertionError("boundary")
        last_x = x.real
    return theta


def free_slope(bp,bm,t,a,ratio):
    # Solve at fixed x, then finite-difference the density. No slope formula used.
    B = t*bp
    ell = (bp-bm)/pi
    m = ratio*16*B**3/(3*sqrt(3))
    law = atoms(a,3,m)
    def density(q):
        w = q+1j
        for _ in range(60):
            g = sum(m/((1-s/a)+(B/a)*w) for s,m in law)
            new = q+1j+t*ell*log(g)/B
            if abs(new-w)<5e-15 and new.imag>0:
                return -g.imag
            w = new
        raise ArithmeticError("no convergence")
    q = -1/sqrt(3)
    x = a+t*ell*ln(a)+B*q
    h = .002
    f = density
    slope = (f(q-2*h)-8*f(q-h)+8*f(q+h)-f(q+2*h))/(12*h)
    return slope*(x/a)**3*a*a/B, -2*B + 3*sqrt(3)*m/(8*B*B)


def main():
    for cp,cm in ((.1,1.),(.65,.35),(.5,.5),(1.,0.),(0.,1.)):
        error=max(abs(shifted(x,cp,cm)-direct(x,cp,cm)) for x in (1.,2.,5.,8.))
        limit=shifted(30000.,cp,cm)*30000.**3
        if error>1e-9 or abs(limit+2*cp)>.005:
            raise AssertionError((cp,cm,error,limit))
        print(f"c+={cp} c-={cm}  contour error={error:.3g}  scaled slope={limit:.7g}")
    for x in (1.,2.,3.5):
        tail=light(x,1.)
        if tail<=0 or abs(tail-direct(-x,1.,0.))>1e-10:
            raise AssertionError((x,tail))
        print(f"tilted derivative at {-x} = {tail:.8g}")
    for bp,bm in ((.2,1.),(1.,1.),(1.5,.2)):
        print(f"B+={bp} B-={bm} mode angle={free_mode(bp,bm):.8f}")
        for ratio in (.8,1.2):
            val,limit=free_slope(bp,bm,1.25,1e5,ratio)
            if abs(val-limit)>.004 or val*limit<=0:
                raise AssertionError((bp,bm,ratio,val,limit))
            print(f"  ratio={ratio}  scaled={val:.8f}  limit={limit:.8f}")


if __name__ == "__main__":
    main()
