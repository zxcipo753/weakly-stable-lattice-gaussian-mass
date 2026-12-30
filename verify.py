#!/usr/bin/env python3
"""Finite certificates for Gaussian mass on weakly stable lattices.
Single process, no data files. Exact rationals and directed integer
intervals only. A failed assertion raises even under optimized Python.
The optional second-moment table is attributed at its point of use.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product, combinations
from math import isqrt, comb, factorial

# Endpoints in I are integers in units of 10**(-32).
S = 10**32


def check(ok, *args):
    if not ok:
        raise ArithmeticError(args)


def up(num, den):
    return -((-num)//den)


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, a, b=None):
        if b is None:
            check(isinstance(a, (int, str, Q)))
            a = Q(a)
            self.lo = a.numerator*S//a.denominator
            self.hi = up(a.numerator*S, a.denominator)
        else:
            check(type(a) is int and type(b) is int and a <= b, a, b)
            self.lo, self.hi = a, b

    def __add__(self, y):
        y = box(y)
        return I(self.lo+y.lo, self.hi+y.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, y):
        return self + (-box(y))

    def __rsub__(self, y):
        return box(y) + (-self)

    def __mul__(self, y):
        if type(y) is int:
            return I(self.lo*y, self.hi*y) if y >= 0 else -self*(-y)
        y = box(y)
        a, b, c, d = self.lo, self.hi, y.lo, y.hi
        vals = (a*c, a*d, b*c, b*d)
        return I(min(vals)//S, up(max(vals), S))

    __rmul__ = __mul__

    def __truediv__(self, y):
        if type(y) is int and y > 0:
            return I(self.lo//y, up(self.hi, y))
        y = box(y)
        check(y.lo > 0, "division", y)
        return self * I(S*S//y.hi, up(S*S, y.lo))

    def __rtruediv__(self, y):
        return box(y) / self

    def __pow__(self, n):
        check(type(n) is int and n >= 0)
        if not n:
            return I(1)
        if n == 1:
            return self
        if n == 2:
            a, b = self.lo, self.hi
            lo = 0 if a <= 0 <= b else min(a*a, b*b)
            return I(lo//S, up(max(a*a, b*b), S))
        return (self**(n//2))**2 * (self if n % 2 else 1)

    def __lt__(self, y):
        return self.hi < box(y).lo

    def __gt__(self, y):
        return self.lo > box(y).hi

    def __repr__(self):
        return '[%s, %s]' % (Q(self.lo, S), Q(self.hi, S))


def box(x):
    return x if isinstance(x, I) else I(x)


def span(a, b):
    return I(box(a).lo, box(b).hi)


def lower(x, places=7):
    y = box(x).lo * 10**places // S
    sign = '-' if y < 0 else ''
    k, f = divmod(abs(y), 10**places)
    return sign + str(k) + '.' + str(f).zfill(places)


def upper(x, places=7):
    y = up(box(x).hi * 10**places, S)
    sign = '-' if y < 0 else ''
    k, f = divmod(abs(y), 10**places)
    return sign + str(k) + '.' + str(f).zfill(places)


@lru_cache(maxsize=16384)
def exp_point(t):
    # Taylor remainder after degree 24 on [-1/4,1/4] is below one grid unit.
    k = 0
    while 4*abs(t) > S*(1 << k):
        k += 1
    x = I(t, t)/(1 << k)
    y = I(1)
    for i in range(24, 0, -1):
        y = 1+x*y/i
    y = y + I(-1, 1)
    for _ in range(k):
        y = y**2
    return y


def exp(x):
    x = box(x)
    return I(exp_point(x.lo).lo, exp_point(x.hi).hi)


def log_unit(t):
    # 1 <= t <= 2, use 2 atanh((t-1)/(t+1)).
    check(t.lo >= S and t.hi <= 2*S)
    x = (t-1)/(t+1)
    y, z = I(0), x*x
    for i in range(79, 0, -2):
        y = 1/I(i) + z*y
    return 2*x*y + I(0, 1)


check(3*S < factorial(25)*4**25)
check(18*S < 8*81*3**81)
L2 = log_unit(I(2))


@lru_cache(maxsize=4096)
def log_point(t):
    check(t > 0)
    k = t.bit_length()-S.bit_length()
    if (t << max(0, -k)) < (S << max(0, k)):
        k -= 1
    return k*L2 + log_unit(I(Q(t << max(0, -k), S << max(0, k))))


def log(x):
    x = box(x)
    return I(log_point(x.lo).lo, log_point(x.hi).hi)


def atan_inv(m):
    s = sum(Q((-1)**i, (2*i+1)*m**(2*i+1)) for i in range(32))
    return span(s, s+Q(1, 65*m**65))


PI = 16*atan_inv(5)-4*atan_inv(239)
E = exp(1)


def short_transport():
    a, b, l, d, c = map(I, ['.2582', '.3506', '.288', '.1782', '.2005'])
    check(l**2 < 1/I(12))
    # F(exp(u)) = p u^2+q u+r+(s u+v) exp(u)+w exp(2u).
    p = 2*a*a
    q = 1-4*a*b+d*a
    r = c-a*a+2*b*b-d*(b+l)+I(5)/6
    s = 4*a*b
    v = -a*b-4*b*b+d*(b+l)-I(2)/3
    w = 5*b*b/3-I(1)/6
    check(min(x.lo for x in (p, q, r, s, w, 4*s+v)) > 0)
    check(q-8*p < 0 and v-3*s < 0)
    check(16*p-4*q+r+(v-4*s)*exp(-4) > 0)

    def value(u):
        t = exp(u)
        return p*u**2+q*u+r+(s*u+v)*t+w*t**2

    def derivative(u):
        t = exp(u)
        return 2*p*u+q+(s*u+v+s)*t+2*w*t**2

    def cover(x, y, depth=0):
        check(depth < 22)
        deriv = derivative(span(x, y))
        edge = min(value(x).lo, value(y).lo)
        check(edge > 0)
        gap = edge-up((y-x).hi*max(abs(deriv.lo), abs(deriv.hi)), 2*S)
        if gap > 0:
            return 1, depth, gap
        m = (x+y)/2
        left, right = cover(x, m, depth+1), cover(m, y, depth+1)
        return left[0]+right[0], max(left[1], right[1]), min(left[2], right[2])

    n, depth, gap = cover(I(-4), I(4))
    check(n == 80 and I(gap, gap) > ".0000949853")
    check(PI*exp(2*c-1) < '1.726')
    print('Short transport inequality:', n, 'intervals, depth', depth,
          'certified margin >=', lower(I(gap, gap), 10))


# Factual tables from T. Laarhoven, The integer lattice maximizes the
# covering radius, https://hexagonmath.org/2612.01886v3, section 6.4,
# CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
# Converted to integers. This is a separate implementation.
def long_transport():
    rows = [tuple(Q(int(z), 10**7) for z in line.split()) for line in """
9000000 0 12285740 -7962760 90000
9300000 -5531069 10953895 -1094923 11631
9400000 -6036340 10563228 -586029 2938
9500000 -6400139 10236035 -244661 65
9525000 -6449214 10187289 -200868 31
9550000 -6458551 10177179 -192912 33
9600000 -6479538 10153443 -175428 33
9650000 -6495286 10134457 -162935 33
9700000 -6518964 10102123 -145791 33
9750000 -6537102 10075442 -133566 33
9800000 -6550331 10054170 -125527 33
9850000 -6571400 10016340 -114434 31
9900000 -6589378 9978213 -107187 31
9937500 -6596769 9961103 -105014 22
9975000 -6631252 9881827 -94825 138
10050000 -6704172 9721977 -72603 1073
10200000 -6852120 9412176 -26218 5800
12000000 -8670109 6582571 654266 345807
16000000 -15432910 3449352 4694941 3096563
""".strip().splitlines()]
    steps = [Q(4, 5)]*5+[Q(2, 5)]*5+[Q(1, 5)]*5+[Q(1, 10)]*10+[Q(9, 100)]*5
    knots = [Q(-8)]
    for step in steps:
        knots.append(knots[-1]+step)
    b = [Q(i, 10**7) for i in (
        1311740, 1429650, 1512010, 1634248, 1783575, 1988688, 2114203,
        2260159, 2436705, 2646162, 2912454, 3068318, 3241467, 3439985,
        3663375, 3924751, 4069430, 4224070, 4391313, 4572042, 4767569,
        4979691, 5209772, 5460135, 5731214, 6027352, 6320779, 6638921,
        6985472, 7359994, 7768442)]
    ell, c = Q('.1154824'), Q('.688279')
    check(len(rows) == 19 and len(knots) == len(b) == 31)
    check(knots[-1] == Q(9, 20) and knots[25] == 0)
    # J is the exponential average of past b^2. Since b increases, J increases.
    # Primitive and exponentially weighted square of b on the linear pieces.
    H = [Q(0)]
    J = [I(b[0]**2)]
    rates = []
    for i, du in enumerate(steps):
        r = (b[i+1]-b[i])/du
        check(0 <= r <= b[i])
        rates.append(r)
        H.append(H[i]+du*(b[i]+b[i+1])/2)
        J.append((b[i+1]-r)**2+r*r+(J[i]-(b[i]-r)**2-r*r)*exp(-du))
    H = [v-H[25]+Q('.068722') for v in H]
    check(H[24]+ell*(exp(knots[24])-1) < 0 and J[24] > '.1813')

    @lru_cache(maxsize=None)
    def curve(u):
        if u <= knots[0]:
            return I(H[0]+(u-knots[0])*b[0]), exp(u), I(b[0]), J[0]
        if u >= knots[-1]:
            w = b[-1]*exp(u-knots[-1])
            v = w**2/3+(J[-1]-b[-1]**2/3)*exp(knots[-1]-u)
            return H[-1]+w-b[-1], exp(u), w, v
        i = next(j for j in range(30) if u <= knots[j+1])
        s, r = u-knots[i], rates[i]
        w = b[i]+r*s
        v = (w-r)**2+r*r+(J[i]-(b[i]-r)**2-r*r)*exp(-s)
        return I(H[i]+s*(b[i]+w)/2), exp(u), I(w), v

    # Interpolate the scalar certificates in the directional mean m.
    m, a, p, d, v = rows[0]
    check(m == Q(9, 10) and 2*ell**2*((m-1)**2-1)+a*m+p*m*m/3 > 0)
    check(rows[-1][0] == Q(8, 5))
    for row0, row1 in zip(rows, rows[1:]):
        m, a, p, d, v = row0
        M, A, P, D, V = row1
        dm, da, dp = M-m, A-a, P-p
        check(dm > 0 and min(v, V, p, P) > 0)
        K = (-(4*ell**2+2*min(p, P)/3)*dm**2-2*da*dm
             -4*min(m*dp, M*dp)*dm/3-dp**2/(2*max(p, P)**2))
        if K > 0:
            vertex = Q(1, 2)+(v-V)/K
            if 0 < vertex < 1:
                check((1-vertex)*v+vertex*V-K*vertex*(1-vertex)/2 > 0)
    # The row polynomial is u-J+D+P(H,exp(u),1), where P is homogeneous.
    polys = []
    for m, a, p, d, v in rows:
        const = c-2*ell**2*(m-1)**2-a*m-d*ell-p*m*m/3+log(p)/2-v
        polys.append((const, I(2), I(0), I(d), I(-p/6), I(a+d*ell), I(0)))
    p, M, q = Q(7, 10), Q(8, 5), 1+6*ell**2
    const = c+(1-p)*M*M/3+log(p)/2
    polys.append((const, I(2/q), I(4*ell/q), I(-4*ell/q),
                  I(2*ell**2/q-(2+p)/6), I(-4*ell**2/q), I(2*ell**2/q)))
    # Algebraic control of the completed square used for all m >= 8/5.
    for x, t, m in product(map(Q, [-1, 0, 1]), map(Q, [0, 1, 2]), map(Q, [2, 3, 4])):
        g = x+ell*(t-1)
        a = -2*m/3-4*ell**2*(m-1)
        d = 4*ell*(m-1)
        lhs = 2*x*x-2*ell**2*(m-1)**2+a*(t-m)+d*g-p*(2*m*m+t*t)/6
        rhs = 2*g*g/q-t*t/2+(1-p)*(2*m*m+t*t)/6+q*(t-m-6*ell*g/q)**2/3
        check(lhs == rhs)
    check(exp(knots[-1]-2) < I(1)/4)
    counts = [0, 0]
    for const, A, B, C, D, E1, F in polys:
        def rem(x, y, z, w):
            return -w**2+w*(2*A*x+B*y+C*z)+y*(B*x+2*D*y+E1*z)

        def value(u):
            x, y, w, j = curve(u)
            return const+u-j+A*x**2+B*x*y+C*x+D*y**2+E1*y+F

        # Check the two semi-infinite intervals by monotonicity and rescaling.
        x, y, w, j = curve(Q(-10))
        check(A > 0 and B.lo >= 0 and 1+j+rem(x, span(0, y), 1, w) < 0)
        z = span(0, Q(1, 4))
        check(rem(b[-1]+(H[-1]-b[-1])*z, exp(knots[-1]), z, I(b[-1])) > 0)

        def visit(l, r, left, right, depth):
            check(depth < 22 and left > 0 and right > 0, l, r, depth)
            x, y, w, j = (span(i, k) for i, k in zip(curve(l), curve(r)))
            der = 1+j+rem(x, y, 1, w)
            if (der > 0 or der < 0 or
                    2*min(left.lo, right.lo)*(r-l).denominator >
                    (r-l).numerator*max(abs(der.lo), abs(der.hi))):
                counts[0] += 1
                counts[1] = max(counts[1], depth)
                return
            mid = (l+r)/2
            center = value(mid)
            visit(l, mid, left, center, depth+1)
            visit(mid, r, center, right, depth+1)

        points = [Q(-10)]+knots+[Q(2)]
        for l, r in zip(points, points[1:]):
            visit(l, r, value(l), value(r), 0)
    check(counts[0] == 11842)
    print('Laarhoven section 6.4:', counts[0], 'intervals, depth', counts[1],
          'and 18 parameter interpolations')


def determinant(A):
    if not A:
        return 1
    return sum((-1)**j*A[0][j]*determinant([a[:j]+a[j+1:] for a in A[1:]])
               for j in range(len(A)))


def spectral_identity():
    # For the cyclic identity, after multiplying by xyz and the Vandermonde, the
    # two sides are linear in the three independent function values
    # and polynomial of degree at most three in each node. Test a
    # full interpolation grid with pairwise distinct coordinates.
    count = 0
    for xs in product(range(1, 5), range(5, 9), range(9, 13)):
        x, y, z = map(Q, xs)
        for i in range(3):
            f = {u: Q(int(u == xs[i])) for u in (x, y, z)}

            def divided(u, v):
                return (f[u]-f[v])/(u-v)

            def term(u, v, w):
                return (f[w]/(w*u*v)+(f[u]/u-f[v]/v)/((u-v)*w)
                        -divided(u, v)/(u*v))

            lhs = x*y*z*(term(x, y, z)+term(y, z, x)+term(z, x, y))
            rhs = (x*x+y*y+z*z-x*y-y*z-z*x)*(divided(x, y)-divided(y, z))/(x-z)
            check(lhs == rhs)
            count += 1
    print('Spectral coefficient identity:', count, 'rational interpolation tests passed')


def root(x):
    x = box(x)
    check(x.lo >= 0)
    return I(isqrt(S*x.lo), isqrt(S*x.hi)+1)


def constants():
    a, d = root(I(15)/16), I('0.98')
    check((d-3*a/4)*(2+a) > I(3)/4)
    # A specialization checks the difference between the tangent and the scalar test,
    # after multiplying by p^2. Polynomial identity in p, degree four.
    for i in range(1, 6):
        p = Q(i, 6)
        u = Q(7, 8)
        v = Q(49, 50)
        c0 = Q(3, 4)
        tangent = u**3*(v-c0*u)
        lhs = p*p*(c0*(u*u-p*p)+2*v*(p-u))+tangent*(1-p*p/u**2)
        rhs = (p-u)**2*((v-c0*u)*(2*p+u)-c0*p*p)
        check(lhs == rhs)
    check(PI**2/6 > '1.6449')
    check(PI*exp('-.623442') < '1.6842' and PI*exp('-.599') < '1.726')
    for b,k,t,margin,pmax,gmin in [
            ('1.6842','1.5859','.568','.0000629','.840521020','.098403976'),
            ('1.726','1.6255','.582','.0002730','.840565631','.100815698')]:
        B,K,t = map(I,(b,k,t))
        c = root(2*t/B)
        D = a-c
        R = root(D**2 + I(1)/64)
        p = K*(1-exp(-t/K))/(t*(1-t/100000))
        check(0 < c < a and D > 0 and 0 < p < 1 and d-c < R)
        gain = 2*t*(1-p)+2*root(2*t*B)*(D-R*root(p))
        gap = K*(1-I(1)/100000)/(1+K/100000) + gain - B
        check(gap > margin and p < pmax and gain > gmin)
        check(K*100000*B/200000 < 2)
        check(K*(exp(8/K)-1) > 2 and K*(1-exp(-2/K)) > I(1)/2)
        print('B',b,'K',k,'t',lower(t,3),'p <=', upper(p,10),
              'gain >=',lower(gain,10),'margin >=',lower(gap,10))
    check(E/(2*PI)<1 and PI**2/6>I("1.6444"))
    # T increases and the coefficient decreases for ell >= 210.
    check(PI*E*2 > 17 and 2*PI**2*(3+2*PI) < 200)
    check(200/(17*root(17)*root(210)) < I(1)/2)
    check(120010*10-100008*11-11 > 1)
    for k,L,threshold in [('1.5859',210,'1.6444'),('1.5859',768,'1.60'),
                          ('1.6255',625,'1.6444'), ('1.6255',22000,'1.625987'),
                          ('1.5859',110000,'1.585992')]:
        K = I(k)
        T = (I(L)/2-2*log(L))/(PI*E)
        coefficient = K+(K-1)/(T-1)+120010*exp(-L)
        check(T>11 and coefficient < threshold)
        print('K',k,'ell',L,'coefficient <=',upper(coefficient,10))
    print('Scalar coupling identity and eventual comparison margins passed')


def hermite_midpoint():
    # Probabilists' Hermite polynomials. For independent standard G,H,
    # condition on G and average He_k((G+H)/sqrt(2)). Clear sqrt(2)^k.
    # Check every coefficient, including every lower degree cancellation.
    def normal(j):
        if j % 2:
            return 0
        return factorial(j)//(2**(j//2)*factorial(j//2))

    def he(k):
        return {k-2*i: (-1)**i*comb(k,2*i)*normal(2*i) for i in range(k//2+1)}

    for k in range(1,16,2):
        a = he(k)
        for j in range(k+1):
            lhs = sum(b*2**((k-r)//2)*comb(r,j)*normal(r-j)
                      for r,b in a.items() if r>=j)
            check(lhs == a.get(j,0))
        check(sum(b*c*normal(i+j) for i,b in a.items() for j,c in a.items())
              == factorial(k))
        check(k==1 or Q(1,2**k)<=Q(1,8))

    # Example with unequal linear coefficients. Use identity covariance
    # and allocate the leftover variance to distinct degrees.
    P = [Q(19,20),Q(49,50),Q(99,100)]
    n = len(P)
    check(sum(1/x**2 for x in P) <= Q(16*n,15))
    for B,t in [(Q('1.6842'),Q('.568')),(Q('1.726'),Q('.582'))]:
        a,d,c = root(I(15)/16),I('.98'),root(2*t/B)
        m = sum(P)/n
        m2 = sum(x*x for x in P)/n
        conditional = sum((x-c)**2/2+(1-x*x)/2**k for x,k in zip(P,[3,5,7]))/n
        intermediate = (m2-2*c*m+c**2+(1-m2)/4)/2
        upper = ((a-c)**2+I(1)/64+2*(d-c)*(m-a))/2
        check(conditional < intermediate < upper)
    print('Hermite conditioning through odd degree 15 and two matrix checks passed')


def integrated_weights():
    # Exact integrals for decreasing exponentials at two choices of K.
    # For h(s)=exp(-r(s-s0)), J=1/(r-1/K) and H=s0*J+J^2.
    count=0
    for K,t in [(Q('1.5859'),Q('.568')),(Q('1.6255'),Q('.582'))]:
        s0 = 100000
        for r in [Q(1),Q(6,5),Q(2),Q(7,2),Q(9)]:
            J = 1/(r-1/K)
            H = s0*J+J**2
            V = r*H
            check(V==s0+J+H/K)
            check((1-exp(-r*t))*H < K*(1-exp(-t/K))*V)
            count+=1
    print('Integrated shape weight and shift tests:',count)


def shifted_products():
    # A shear with columns (1,0), (1/2,1) and shifts Bu/4, Bv/4 in basis coordinates.
    # A=64 log(2) I gives Q weights 2^(-R(4i+u,4j+v)).
    # Retain the exact image of the two boxes for shifted products.
    def R(z):
        x,y=z
        return (2*x+y)**2+4*y*y

    def combine(x,y,r=1):
        return tuple(i+r*j for i,j in zip(x,y))

    def scale(x,k):
        return tuple(k*i for i in x)

    grid=list(product(range(-2,3),repeat=2))
    wide=list(product(range(-4,5),repeat=2))
    shifts=[((1,0),(0,1)),((1,1),(-1,1)),((2,-1),(0,1)),((1,0),(1,0))]
    for u,v in shifts:
        def q(w):
            return sum(Q(1,2**R(combine(scale(x,4),w))) for x in grid)
        lhs=q(combine(u,v))*q(combine(u,v,-1))
        rhs=Q(0)
        for z,w in product(wide,repeat=2):
            if all((i-j)%2==0 and abs(i+j)<=4 and abs(i-j)<=4
                   for i,j in zip(z,w)):
                k=2*R(combine(u,scale(z,2)))+2*R(combine(v,scale(w,2)))
                rhs+=Q(1,2**k)
        check(lhs==rhs)
    print('Shifted sum-and-difference identity on four exact box images passed')


def cutoff(B, C, A):
    B, C, A = map(I, (B, C, A))
    check(B*exp(PI/B)/(4*PI) < A)
    check(1-C+E*(C-B) > 0)
    for n in range(2, 21):
        a = PI if n <= 4 else C*log(n)
        check(a > 1)
        check((C*log(n) < PI) if n <= 4 else (C*log(n) > PI))
        det_bound = I(1)
        for i in range(1, n+1):
            det_bound *= (i+(n-i)/a)/n
        check((2*a/(n+2))**n > det_bound, 'radial', n)
    check(log(21) > 3)
    check(B*(3-log(3)) > PI and B*(4-log(4)) > PI)
    check((C-B)*3 > 1)

    def loss(t):
        return log(C*t)*(1/(C*t-1)+exp(-t)/2)

    def scale(t, k):
        return (C-B)*t+B*log(k)

    def penalty(t):
        return E*scale(t, 4)*(1/(C*t-1)+exp(-t)/2)

    margins = []
    for i in range(16):
        x = 3+I(i)/16
        y = x+I(1)/16
        margins.append(L2+(1-C)*y+scale(x, 3)*exp(1-loss(x))-3*A)
    k0, slope = L2+E*B*log(4)-4*A, 1-C+E*(C-B)
    for j in range(4, 64):
        for i in range(10):
            x = j+I(i)/10
            y = x+I(1)/10
            margins.append(k0+slope*x-penalty(x)*log(C*y))
    p = penalty(I(64))
    margins.append(k0+p*(1-log(C*p/slope)))
    gap = min(x.lo for x in margins)
    check(len(margins) == 617)
    check(I(gap, gap) > ('.12236' if B < '1.7' else '.41109'),
          'cutoff', C, gap)
    print('Comparison C =', lower(C, 3), 'B =', lower(B, 4),
          '19 small ranks and', len(margins), 'bounds, margin >=', lower(I(gap, gap)))


def series_controls():
    # A small noncubic stable lattice with basis (1,0),(1/3,1).
    # Lambda^2 >= 1 follows from the y coordinate, det=1. Its dual is
    # isometric by rotation. A scalar dilation tests weak stability.
    # The max-norm shell j has 8j points and norm squared in [j^2/2,3j^2].
    def moments(a, scale):
        result = [I(0) for _ in range(3)]
        for i, j in product(range(-6, 7), repeat=2):
            r = scale*(Q((3*i+j)**2, 9)+j*j)
            weight = exp(-a*r)
            for k in range(3):
                result[k] += r**k*weight
        for k in range(3):
            ratio = I(Q(8, 7)**(1+2*k))*exp(-15*a*scale/2)
            check(ratio < 1)
            tail = 56*(147*scale)**k*exp(-49*a*scale/2)/(1-ratio)
            result[k] += span(0, tail)
        Z, M, S2 = result
        v = M/(2*Z)
        check(S2/Z-(M/Z)**2 > 4*v*v, 'strict parity', a)
        return Z, v
    for scale in (Q(1), Q(9, 8)):
        for a in (PI, I(4), I(5), I(8)):
            Z, v = moments(a, scale)
            W, u = moments(PI**2/a, 1/scale)
            check((a*v+PI**2/a*u-I(1)/2).lo <= 0 <= (a*v+PI**2/a*u-I(1)/2).hi)
            diff = W-Z*a*scale/PI
            check(diff.lo <= 0 <= diff.hi and diff.hi-diff.lo < S//10**8)
            check(log(Z) < 2*I('1.6842')*v)
            check(log(Z) < 2*I('.866')*exp(-a/I('1.6842')))
            for h in (Q(1, 4), Q(1), Q(3)):
                W, _ = moments(a+h, scale)
                check(1/(1+2*h*v) < W/Z < 1/Z+exp(-I(h)*scale))
    # A test of the lossless transfer using a nonconstant size bias.
    count = 0
    for lengths in [(1, 2, 3), (1, Q(5, 4), 8), (2, 4, 9)]:
        for weights in [(Q(1, 3),)*3, (Q(1, 5), Q(1, 2), Q(3, 10))]:
            D = sum(w*log(x) for w, x in zip(weights, lengths))
            for d in (1, Q(11, 10), 2, 5):
                R = exp(D)
                check(sum(w*(exp(d*(x-R))-1)/x for w, x in zip(weights, lengths)) > 0)
                count += 1
    print('8 primal-dual shear pairs, 24 width shifts and', count, 'transfer tests passed')


def sample_identities():
    # Exact tests of the volume tilt with nonconstant lengths on an isotropic frame.
    frame = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
             (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
    weights = [Q(1, 9)]*3+[Q(1, 6)]*4
    lengths = [sum(t*t for t in x) for x in frame]
    for k in (1, 2, 3):
        total = 0
        marginals = [[0]*len(frame) for _ in range(k)]
        for indices in product(range(len(frame)), repeat=k):
            w, sq = Q(1), 1
            for i in indices:
                w *= weights[i]
                sq *= lengths[i]
            gram = [[sum(x*y for x, y in zip(frame[i], frame[j]))
                     for j in indices] for i in indices]
            vol = determinant(gram)
            check(vol == 0 or 1 <= vol <= sq)
            w *= Q(vol, sq)
            total += w
            for j, i in enumerate(indices):
                marginals[j][i] += w
        check(total == Q(factorial(3), factorial(3-k)*3**k))
        check(all(row == [total*w for w in weights] for row in marginals))
    # Parity identity on an exact finite law. The parallelogram expansion
    # needs only independence and centering, not the Gaussian hypothesis.
    pts = list(product(range(-1, 2), repeat=2))
    w = [Q(1, 2**(x*x+y*y)) for x, y in pts]
    w = [x/sum(w) for x in w]
    def energy(x):
        return sum(t*t for t in x)
    m = sum(p*energy(x) for p, x in zip(w, pts))
    m2 = sum(p*energy(x)**2 for p, x in zip(w, pts))
    z = 0
    for i, j in product(range(len(pts)), repeat=2):
        x, y = pts[i], pts[j]
        plus = tuple(a+b for a, b in zip(x, y))
        minus = tuple(a-b for a, b in zip(x, y))
        check(all((a-b) % 2 == 0 for a, b in zip(plus, minus)))
        z += w[i]*w[j]*energy(plus)*energy(minus)
    check(z-4*m*m == 2*(m2-m*m)-4*(m*m/2))
    # Test all minors of a rational shear and its inverse transpose.
    V = [[Q(1), Q(1, 3), Q(2, 7)], [0, 1, Q(1, 5)], [0, 0, 1]]
    W = [[1, 0, 0], [-Q(1, 3), 1, 0], [Q(1, 15)-Q(2, 7), -Q(1, 5), 1]]
    indices = set(range(3))
    cnt = 0
    for k in range(4):
        for a, b in product(combinations(range(3), k), repeat=2):
            u = determinant([[V[i][j] for j in b] for i in a])
            v = determinant([[W[i][j] for j in sorted(indices-set(b))]
                             for i in sorted(indices-set(a))])
            check(u == (-1)**(sum(a)+sum(b))*v)
            cnt += 1
    print('Frame tilt through rank 3, parity expansion and', cnt, 'complementary minors passed')


def cap_constants(g):
    z = I(227)/500
    x = (1/root(1-z*z)-1)/2
    D = (1+x)*log(1+x)-x*log(x)+log(2*(1-z))/2
    check('.27791336491' < D < '.27791336492')


    T = PI*(2*exp(2*g)-1)
    s = 1/(2*(T+PI))
    cap = s*exp(2*(D-T*s))
    check(D < T*s and cap < s)
    check('.06604664693' < cap < '.06604664695')
    print('Spherical cap threshold in (0.06604664693,0.06604664695)')
    check(T > '3.8' and '.06605' > cap > '.066')


def endpoints():
    check('3.14159265358979' < PI < '3.14159265358980')
    check(PI*exp(2*I('.688279')-2) < '1.6842')
    q = 1 + 2*sum(exp(-j*j*PI) for j in range(1, 6))
    q += span(0, 2*exp(-36*PI)/(1-exp(-13*PI)))
    g = log(q)
    cap_constants(g)
    check('.08290152003105' < g < '.08290152003106')
    r = 1/(4*PI*q**2)
    check('.06741907514854' < r < '.06741907514855')
    for c, limit in [('.07316', '2.546'), ('.06742', '11.2')]:
        C = I(c)
        check(C > r and log(C/(C-r)) < limit)
    print('Finite-rank threshold in (0.06741907514854,0.06741907514855)')
    # A nonnegative maximum and its reflected exponent must both be below T.
    T = I('3.8')
    check(50*I('.066') > 1)
    check(2*exp(-T)/(1-exp(-3*T)) < '.045')
    check(1/(1-4*exp(-3*T)) < '1.001')
    check(I('1.001')*(I('.045')+I(1)/50) < '.066')
    delta = g-log((T+PI)/(2*PI))/2
    check(delta > '.033')
    gap = I('.07316')*(1-exp(-127*delta))-1/(2*(T+PI))
    check(gap > '.00003384')
    print('Strict comparison at c >= 0.07316, N >= 127, margin >=', lower(gap, 10))


# Modular forms, integral gluings and prime neighbours.
F = Q
require = check
def atan_bounds(n):
    a = sum(F((-1)**j, (2*j+1)*n**(2*j+1)) for j in range(26))
    return a, a+F(1, 53*n**53)

def exp_bounds(x):
    # Positive series with the rest bounded by a geometric progression.
    require(0 <= x <= 7)
    t = s = F(1)
    for i in range(1, 61):
        t *= F(x, i)
        s += t
    return s, s+t*x/(61-x)

PL, PU = F(3141592653589793238,10**18), F(3141592653589793239,10**18)
a,b = atan_bounds(5)
c,d = atan_bounds(239)
require(PL < 16*a-4*d < 16*b-4*c < PU)
ql,qu = 1/exp_bounds(PU)[1], 1/exp_bounds(PL)[0]
require(F(43213,10**6) < ql < qu < F(43214,10**6))
TL = 1+2*sum(ql**(i*i) for i in range(1,5))
TU = 1+2*sum(qu**(i*i) for i in range(1,5))+2*qu**25/(1-qu)
require(F(10864,10000)<TL<TU<F(10865,10000))

def mul(a,b):
    return [sum(a[j]*b[i-j] for j in range(i+1)) for i in range(min(len(a),len(b)))]

def power(a,n):
    r = [1]+[0]*(len(a)-1)
    while n:
        if n&1:
            r = mul(r,a)
        n //= 2
        if n:
            a = mul(a,a)
    return r

def inv(a):
    require(a[0]==1)
    b = [1]
    for i in range(1,len(a)):
        b.append(-sum(a[j]*b[i-j] for j in range(1,i+1)))
    return b

def sig(j,s=1):
    return sum(t**s for t in range(1,j+1) if j%t==0)

def eta(m,u,v=0):
    # P(Q)^(-u) P(Q^2)^(-v) from the logarithmic derivative.
    b = [0]+[u*sig(i)+(0 if i%2 else 2*v*sig(i//2)) for i in range(1,m+1)]
    h = [1]
    for i in range(1,m+1):
        term = sum(b[j]*h[i-j] for j in range(1,i+1))
        require(term%i==0)
        h.append(term//i)
    return h

def A(m):
    return [1]+[24*sum(j for j in range(1,i+1,2) if i%j==0) for i in range(1,m+1)]

def even_theta(k,r,res):
    """Classical E4 and Delta expansion. Independent of the two-cusp formula."""
    m = k+res
    e = [1]+[240*sig(i,3) for i in range(1,m+1)]
    delta = [0]+eta(m,-24)[:-1]
    coeff, theta = [], [0]*(m+1)
    for j in range(k+1):
        base = mul(power(e,3*(k-j)+r),power(delta,j))
        w = int(j==0)-theta[j]
        coeff.append(w)
        theta = [x+w*y for x,y in zip(theta,base)]
    require(theta[:k+1]==[1]+[0]*k)
    return F(3,4)**(3*k+r)*sum(F(w,1728**i) for i,w in enumerate(coeff)), theta

def root_counts():
    # Total rank at most 16, allowing a root system of smaller rank.
    components = [(r, r*(r+1), 'A'+str(r)) for r in range(1, 17)]
    components += [(r, 2*r*(r-1), 'D'+str(r)) for r in range(4, 17)]
    components += [(6, 72, 'E6'), (7, 126, 'E7'), (8, 240, 'E8')]
    found = set()

    def visit(i, free, count, labels):
        if count == 480:
            found.add(labels)
            return
        for j in range(i, len(components)):
            d, w, name = components[j]
            if free >= d and count+w <= 480:
                visit(j, free-d, count+w, labels+(name,))
    visit(0, 16, 0, ())
    require(found == {('D16',), ('E8', 'E8')})
    require(even_theta(0, 2, 1)[1][1] == 480)
    print("rank 16: ADE root counts give exactly D16 and E8 + E8")


def cusp_coefficients():
    # First two Laurent differences. Only the first 16 cases require direct checks.
    for k in range(1,17):
        S = A(k)
        val = 2*mul(eta(k,24*k),S)[k]-mul(eta(k,24*k-16,8),inv(S))[k]
        require(val>0 and (mul(eta(k,24*k),inv(S))[k]>0)==(k>1))
    require(24*(1-F(1,21)-sum(F(i*i,21**(i-1)) for i in range(4,40,2))-F(1,10**30))>=21)
    require(24*(F(1,21)-sum(F(i*i,21**(i-1)) for i in range(3,40,2))-F(1,10**30))>0)
    require(2*F(40**2,21**39) < F(1,10**30))
    data = [(2,39007332000,2256,F(4832,19467),F(1606,6489)),
            (3,6218175600,127800,F(171343,685881),F(56906,228627))]
    for k,n8,last,cap,exact in data:
        ratio,th = even_theta(k,0,2)
        require(th[4]==n8)
        # q denotes exp(pi i tau) at the other cusp.
        m = 2*k
        x = mul(A(k),eta(k,24*k))
        u = [0]+eta(m,24,-24)[:-1]
        a = mul(A(m),eta(m,0,24*k))
        f = [0]*(m+1)
        f[2] = 2
        f[m] = x[k]-mul(f,a)[m]
        require(f[m]==last)
        h = inv([1]+[-8*w for w in u[1:]])
        h[0]=0
        X = mul(x,inv([1]+[-512*w for w in u[1:k+1]]))[k]
        y = mul(a,h)
        P = X-y[m]
        require(P == {2: 4448, 3: 260608}[k] and 0 < exact < cap < F(1,4))
        require(P==2*x[k]-mul(eta(k,24*k-16,8),inv(A(k)))[k])
        require(X+y[m]==ratio*4096**k)
        for d,expected in [(P,cap),(P+2*mul(f,y)[m],exact)]:
            require(F(1,4)-F(d,4*4096**k)/ratio==expected)
        require(shadow(k,last)==exact)
        print("rank",24*k,"norm-8 count",n8,"all p_odd <=",cap,"norm-8 p_odd =",exact)
    require(even_theta(1,1,1)[1][2]==146880)
    require(even_theta(0,2,2)[1][2]==61920)
    print("two cusps and shadow cross-check with shared short coefficients passed")

def shadow(k,last):
    n,m = 24*k,2*k
    z = [1]+[0]*m
    two = [0]*(m+1)
    g = z[:]
    for i in range(1,m+2):
        if i*i<=m:
            z[i*i]=2
        if i*(i-1)<=m:
            two[i*(i-1)]=2
        if 2*i*i<=m:
            g[2*i*i]=2*(-1)**i
    four = [(-1)**j*x for j,x in enumerate(z)]
    d8 = [0]+[F(x,16) for x in mul(power(two,4),power(four,4))[:-1]]
    co = []
    for j in range(m+1):
        basis = mul(power(z,n-8*j),power(d8,j))
        if j==0:
            cur = [1]+[0]*m
        require(basis[j]==1)
        co.append(cur[j])
        cur = [x-co[-1]*y for x,y in zip(cur,basis)]
    target = [0]*(m+1)
    target[2],target[m] = 2,last
    for j in range(3*k,m-1,-1):
        ell = 6*k-2*j
        s = [0]*ell+[F((-1)**j*v,16**j) for v in mul(power(two,n-8*j),power(g,8*j))]
        y = F(target[ell],s[ell])
        if j==m:
            require(y==co[j])
        else:
            co.insert(m+1,y)
        target = [x-y*v for x,v in zip(target,s)]
    require(not any(target))
    R = even_theta(k,0,0)[0]
    E = [1]+[240*sig(i,3) for i in range(1,k+1)]
    D = [0]+eta(k,-24)[:-1]
    ev = 0
    for j in range(k+1):
        w = 1 if j==0 else 2 if j==1 else last if j==k else 0
        if not j:
            t = [0]*(k+1)
        base = mul(power(E,3*(k-j)),power(D,j))
        c = w-t[j]
        t = [x+c*y for x,y in zip(t,base)]
        ev += F(3,4)**(3*k)*F(c,1728**j)
    odd = sum(F(v,64**j) for j,v in enumerate(co))
    return F(1,4)-(ev+odd-2*R)/(4*R)

def contour():
    def hiatan(n):
        s = sum(F((-1)**i,(2*i+1)*n**(2*i+1)) for i in range(100))
        return s,s+F(1,201*n**201)
    pi0 = 16*hiatan(5)[0]-4*hiatan(239)[1]
    B = 10**124
    pi0 = F(int(B*pi0),B)
    low = sum(pi0**i/factorial(i) for i in range(141))
    q = F(int(B/low)+1,B)
    theta = F(int(B*(1+2*sum(q**(j*j) for j in range(1,10))+2*q**100/(1-q)))+1,B)
    E6i = inv([1]+[-504*sig(j,5) for j in range(1,100)])
    base = E6i
    upper = B
    prev = 0
    for k in range(1,100):
        C = sum(a*b for a,b in zip(eta(k,24*k),base[k::-1]))
        n = 24*k+16
        rat = F(9*C,16*4096**k)
        if k<=5:
            require(rat==even_theta(k,2,0)[0])
        for _ in range(n-prev):
            upper = (upper*theta.numerator+theta.denominator-1)//theta.denominator
        prev = n
        require(0 < rat*F(upper,B) < 2-F(4,2**(n//2)),k)
    lo,hi = F(3727681,10**8),F(3727682,10**8)
    def moment(x,c,p,j,N=24):
        return c*sum(i**j*sig(i,p)*x**i for i in range(1,N+1))
    # sigma_s(m) <= m^(s+1). For i>=25 the ratios are below 1/10.
    def tail(x,c,p,j):
        require(x*F(26,25)**(p+j+1)<F(1,10))
        return F(10,9)*c*25**(p+j+1)*x**25
    require(moment(lo,24,1,0)+tail(lo,24,1,0)<1<moment(hi,24,1,0))
    for c,p,j,cap in [(24,1,1,F(112,100)),(24,1,2,F(135,100)),
                      (504,5,0,50),(504,5,1,89)]:
        require(moment(hi,c,p,j)+tail(hi,c,p,j)<cap)
    require(moment(lo,504,5,0)>49)
    # Cubic truncation of E6 on the saddle circle.
    require(moment(hi,504,5,0)+tail(hi,504,5,0)-moment(lo,504,5,0,3)<F(6,5))
    require(moment(hi,504,5,0,3)-moment(lo,504,5,0,3)<F(1,1000))
    poly = [[1,0,0,0],[-1,2,0,0],[1,-8,8,0],[-1,18,-48,32]]
    a = [1]+[-504*sig(i,5)*lo**i for i in range(1,4)]
    powerc = [sum(a[i]*a[j]*poly[abs(i-j)][l] for i in range(4) for j in range(4)) for l in range(4)]
    require(all(sum(powerc[l]*F(comb(j,l),comb(3,l)) for l in range(j+1))>9 for j in range(4)))
    require(24*lo*F(11,24)>F(2,5))
    require(89*F(31,100)/48 < F(63,100)-F(63,100)**3/6)
    require(89*F(1,10)/48 < F(19,100)-F(19,100)**3/6)
    require(F(63,100)+F(135,100)*F(31,10)**3/60<PL/2)
    require(F(19,100)+F(135,100)/60<F(22,100))
    require(2*(1-F(22,100)**2/2)/exp_bounds(F(56,100))[1]/51>F(21,1000))
    require(2/exp_bounds(F(2,5)*F(31,10)**2)[0]/(F(4,5)*F(31,10))<F(18,1000))
    require(20*PU/exp_bounds(F(4))[0]**10<F(1,10**12))
    require(ql**2>F(1,600) and F(1,600)/hi>F(1,24))
    require(F(1,10000)*2**(12*100+8)>40*24**100)
    print("rank 24k+16: 99 finite comparisons and saddle constants passed")


def ade():
    # h^2 | N. Entries in the vector y are upper bounds in units 10^(-120).
    require(16*ql/TU > F(3,5))
    require(2*ql/TU**2 > F(73,1000))
    require((1+PL**2/2)**2*ql>1)
    require(PU*TU**2 < F(26,10)**2*8*F(73,1000))
    require(PU < F(23,10)**2*F(3,5))
    require(all(F(26,10)**2*(1+F(23,10)*x)**2 < 121*x*F(94,100)
                for x in [F(1,11),F(1)]))
    require(TU**4*9<16)
    q0,q1 = F(43213,10**6),F(43214,10**6)
    B = 10**120
    def ceilB(r):
        return up(r.numerator*B,r.denominator)
    # Unnormalized integer Gaussian, restricted to [-8,8].
    tab = [ceilB(q1**(j*j)) for j in range(-8,9)]
    y = [B]
    tail = ceilB(240*q1**81/(1-q1)*F(1087,1000)**119)
    count=0
    for N in range(1,121):
        z = [0]*(len(y)+16)
        for j,w in enumerate(tab):
            for i,c in enumerate(y):
                z[i+j]+=w*c
        y = [up(c,B) for c in z]
        if N<3:
            continue
        m = []
        norm = (1+2*q0)**(N-1)
        # Round exp(pi c^2/N) upward using full and fractional parts.
        for c in range(N//2+1):
            j,l = divmod(c*c,N)
            x = F(31416*l,10000*N)
            # e^x <= (1-x/2^20)^(-2^20) by log(1-s) <= -s.
            g = ceilB(1/(1-x/2**20))
            for _ in range(20):
                g = up(g*g,B)
            m.append(ceilB(F((y[8*N+c]+tail)*g,B*B)/q0**j/norm))
        m += [m[min(i,N-i)] for i in range(len(m),N)]
        for h in range(1,isqrt(N)+1):
            if N%(h*h) or (N,h)==(4,2):
                continue
            w = sum(sum(m[i*h+j*(N//h)] for j in range(h))**2
                    for i in range(N//(h*h)))
            require(100*w < 94*B*B,N,h)
            count+=1
    require(count==179)
    print("A-series finite strict cases",count,"and large-rank constants passed")

def frame_constants():
    # c_4 of the entire function. Bound the fourth moment by a geometric tail.
    moment = 2*sum(j**4*qu**(j*j) for j in range(1,5))+4*5**4*qu**25
    require((F(6,5)**4)*qu**11<F(1,2))
    require(16*PU**4*moment/(24*TL)-PL**2/8 < 4 and PU**2/8<4)
    require(exp_bounds(PU/2)[1]*F(256,255)<5)
    require(4+F(5,256)<F(402,100))
    require(PL/2-F(402,1600)>F(13,10))
    require(F(5,401)+F(402,100)**2/2<10)
    require((4/(F(104,100)*exp_bounds(F(1))[0]))**4<F(41,10))
    require(PU/F(26,100)*F(1001,1000)<F(122,10))
    require(PU/F(8,100)*F(1001,1000)<40)
    require(exp_bounds(F(49,16)*2)[0]**2>200000)
    require(40*200/exp_bounds(F(49,8))[0]**2<F(4,100))
    require(F(10*41*122,100*8*200)<F(32,100))
    require(PL*F(400,401)>3)
    require(100*200**3 < exp_bounds(F(3))[0]**200/F(10**6))
    require(F(200,401)>F(49,100))
    require(8*F(73,1000)>F(57,100))
    # Neighbor hypotheses for the high-minimum example, p>=101.
    require(F(11*12*13,10**3*6*10)<F(1,7))  # b/p^2
    require(2*F(1,7)<F(9,10))


def primes():
    """Split W into real and imaginary intervals on one octant."""
    def trig(h,p,even):
        u = 2*(h % p)
        if u>p:
            u -= 2*p
        x = u*PI/p
        first = 0 if even else 1
        y = I(0)
        for i in reversed(range(24)):
            y = I(Q((-1)**i, factorial(first+2*i))) + x**2*y
        return (y if even else y*x) + I(-1,1)
    check(S*4**48 < factorial(48))
    # |s|<=1/2. Terms with |j|>=6 start at distance >=11/2.
    check(2*S < exp(121*PI/4)*(1-exp(-12*PI)))
    t = 1+2*sum(exp(-j*j*PI) for j in range(1,6)) + I(0,1)
    cases=pairs=0
    for p in range(5,200,2):
        if any(p%i==0 for i in range(2,isqrt(p)+1)):
            continue
        unit = [(trig(h,p,True),trig(h,p,False)) for h in range(p)]
        phases = [[unit[(j*h)%p] for j in range(-5,6)] for h in range(1+p//2)]
        total = I(0)
        control = I(0)
        for a in range(p//2+1):
            weights=[exp(-PI*(p*j+a)**2/(p*p)) for j in range(-5,6)]
            for b in range(a+1):
                x,y = I(-1,1),I(-1,1)
                for w,(co,si) in zip(weights,phases[b]):
                    x += w*co
                    y += w*si
                sq=(x**2+y**2)/(t**2)
                multiplicity=1 if a==0 else 4 if a==b or b==0 else 8
                total += multiplicity*(sq**p)*root(sq)
                if p==5:
                    control += multiplicity*(sq**5)
                pairs+=1
        check(total<p,p,total)
        if p==5:
            check(control>'5.249')
        cases+=1
    check(cases==44 and pairs==72759)
    check(exp(-PI/9)>2*exp(-4*PI/9)/(1-exp(-7*PI/3)))
    print('Sampled moments:',cases,'primes,',pairs,'representatives and S_5(10)>5.249')


def subtraction():
    # Multiply the rational identity by (x-1)(x+2)(2x+1)^2.
    # Both sides then have degree at most five, including the x^r factor.
    for r in range(3):
        def z(x):
            return F((x+2)*(x+1)*x**r, (2*x+1)*(2*x*x-x-1))
        for x in range(2, 8):
            left = F(x*(x+1), x*(x+1)-2)-z(x)-z(-1-x)
            w = F(x*(x+1), (2*x+1)**2)
            require(left == [1+F(1, (2*x+1)**2), 2*w, -w][r])
    # Compare both cusps with the subtraction formula through k=12.
    for k in range(13):
        for r in range(3):
            if k+r==0:
                continue
            m=2*k+r
            a=A(m)
            u=[0]+eta(m,24,-24)[:-1]
            X=mul(mul(eta(m,24*k+16*r,-8*r),a),inv([1]+[-512*v for v in u[1:]]))[k]
            h=inv([1]+[-8*v for v in u[1:]])
            h[0]=0
            y=mul(mul(eta(m,-8*r,24*k+16*r),a),h)
            Y=F(y[m],16**r)
            if r==0:
                diff=2*mul(eta(k,24*k),a)[k]-mul(eta(k,24*k-16,8),inv(a))[k]
            elif r==1:
                diff=F(mul(eta(k,24*k),inv(a))[k],2)
            else:
                diff=-F(mul(eta(k,24*k+16,-8),inv(a))[k],4)
            require(X-Y==diff,k,r)
            require(X+Y==even_theta(k,r,0)[0]*4096**k*2**r,k,r)
            if k==0 and r==2:
                for size,prob in [(2,F(19,72)),(8,F(2,9))]:
                    u1=F(size*y[1],16**r)
                    require(F(1,4)-(diff+2*u1)/(4*(X+Y))==prob)
    print("Laurent subtraction in 38 ranks and both rank-16 directions passed")

def rank32():
    # All 2^16 evaluations, generated by adding one basis vector per step.
    def words(m):
        pts=range(1<<m)
        basis=[(1<<(1<<m))-1]
        xs=[sum(1<<x for x in pts if (x>>j)&1) for j in range(m)]
        basis+=xs+[xs[i]&xs[j] for i in range(m) for j in range(i)]
        C={0}
        for v in basis:
            C|={v^w for w in C}
        require(len(C)==1<<len(basis))
        return C
    C=words(5)
    halves=words(4)
    require(min(bin(c).count("1") for c in C if c)==8)
    require(all(bin(c).count("1")%4==0 for c in C))
    require(min(bin(c).count("1") for c in halves if c)==4)
    raw=[2,2]+[0]*14+[-1,-1]+[1]*14
    require(sum(raw)==16 and sum(j*j for j in raw)==24)
    require(sum(1<<i for i,x in enumerate(raw) if x%2) in C)
    require(3 not in halves)
    require(all((c&65535) in halves and (c>>16) in halves for c in C))
    require(min(bin((c&65535)^3).count("1") for c in C)==2)
    require(min(bin((c>>16)^3).count("1") for c in C)==2)
    print("rank 32: 65536 words, two half restrictions and minimum-12 class passed")

def finite_controls():
    # Squared polynomials in sqrt(2) are represented in the basis (1,sqrt(2)).
    def prod(x,y):
        a,b=x
        c,d=y
        return a*c+2*b*d,a*d+b*c
    def add(x,y):
        return x[0]+y[0],x[1]+y[1]
    r=(-1,1)
    shift=add(r,r)
    central=add((1,0),prod(r,r))
    require(prod((2,0),prod(shift,shift))==prod(central,central))
    # Non-field gluing: a self-dual subgroup of (Z/4)^4 generated by
    # the all-ones word and twice the even binary words.
    C={tuple((a+2*x)%4 for x in z) for a in range(4)
       for z in product(range(2),repeat=4) if sum(z)%2==0}
    require(len(C)==16 and all(sum(a*b for a,b in zip(x,y))%4==0 for x in C for y in C))
    groups=[]
    for i in range(4):
        H={w[i] for w in C if not any(w[:i])}
        K={w[i] for w in C if not any(w[i+1:])}
        require(K=={i for i in range(4) if all((i*j)%4==0 for j in H)})
        groups.append(len(H&K))
    require(groups==[1,2,2,1])
    # Check a p^2 lift of two disjoint isotropic triples at p=3.
    U=[[1,1,1,0,0,0],[0,0,0,1,1,1]]
    V=[[1,0,0,0,0,0],[0,0,0,1,0,0]]
    Z=[[x+3*y for x,y in zip(u,v)] for u,v in zip(U,V)]
    require(all(sum(a*b for a,b in zip(x,y))%9==0 for x in Z for y in Z))
    require(F(1,16)+2*PU/50 < F(1,4) and L2 > F(1,2))
    print("root projection, composite glue and mod-nine lift controls passed")


def main():
    check(3*S < 4**25*factorial(25))
    check(2*S*9 < 81*3**81*8)
    spectral_identity()
    short_transport()
    cutoff('1.726', '2.150', '.848')
    sample_identities()
    shifted_products()
    hermite_midpoint()
    integrated_weights()
    endpoints()
    rank32()
    subtraction()
    root_counts()
    cusp_coefficients()
    contour()
    ade()
    finite_controls()
    frame_constants()
    primes()
    print("Checking the optional numerical input and the constants for both rows.")
    long_transport()
    cutoff('1.6842', '2.083', '.866')
    constants()
    series_controls()
    print("PASS. Finite calculations only.")


if __name__ == '__main__':
    main()
