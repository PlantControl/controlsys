package controlsys

import (
	"math"
	"math/big"
	"math/bits"
)

// marginCountMaxOrder caps the order whose gain crossings exactCrossings
// counts on the stored model's exact crossing polynomial (a cost cap).
const marginCountMaxOrder = 24

// ipoly is an integer polynomial, ascending coefficients.
type ipoly []*big.Int

func newIpoly(n int) ipoly {
	p := make(ipoly, n)
	slab := make([]big.Int, n)
	for i := range p {
		p[i] = &slab[i]
	}
	return p
}

func (p ipoly) trim() ipoly {
	for len(p) > 0 && p[len(p)-1].Sign() == 0 {
		p = p[:len(p)-1]
	}
	return p
}

func (p ipoly) clone() ipoly {
	q := newIpoly(len(p))
	for i, v := range p {
		q[i].Set(v)
	}
	return q
}

func ipolyMul(a, b ipoly) ipoly {
	if len(a) == 0 || len(b) == 0 {
		return nil
	}
	o := newIpoly(len(a) + len(b) - 1)
	t := new(big.Int)
	for i, x := range a {
		if x.Sign() == 0 {
			continue
		}
		for j, y := range b {
			if y.Sign() != 0 {
				o[i+j].Add(o[i+j], t.Mul(x, y))
			}
		}
	}
	return o.trim()
}

// ipolyAxpy is a·x + b·y.
func ipolyAxpy(a *big.Int, x ipoly, b *big.Int, y ipoly) ipoly {
	o := newIpoly(max(len(x), len(y)))
	t := new(big.Int)
	for i := range o {
		if i < len(x) {
			o[i].Add(o[i], t.Mul(a, x[i]))
		}
		if i < len(y) {
			o[i].Add(o[i], t.Mul(b, y[i]))
		}
	}
	return o.trim()
}

func ipolyDeriv(p ipoly) ipoly {
	if len(p) <= 1 {
		return nil
	}
	o := newIpoly(len(p) - 1)
	for i := 1; i < len(p); i++ {
		o[i-1].Mul(p[i], big.NewInt(int64(i)))
	}
	return o.trim()
}

func ipolyContent(p ipoly) *big.Int {
	g := new(big.Int)
	for _, v := range p {
		g.GCD(nil, nil, g, v)
		if g.BitLen() == 1 {
			break
		}
	}
	return g
}

func ipolyPrimitive(p ipoly) ipoly {
	g := ipolyContent(p)
	if g.Sign() == 0 || g.Cmp(big.NewInt(1)) == 0 {
		return p
	}
	o := newIpoly(len(p))
	for i, v := range p {
		o[i].Quo(v, g)
	}
	return o
}

// ipolyPseudoRem is the pseudo-remainder of a by b.
func ipolyPseudoRem(a, b ipoly) ipoly {
	r := a.clone()
	lb := b[len(b)-1]
	t := new(big.Int)
	for len(r) >= len(b) && len(r) > 0 {
		lr := r[len(r)-1]
		sh := len(r) - len(b)
		for _, c := range r[:len(r)-1] {
			c.Mul(c, lb)
		}
		for i, v := range b[:len(b)-1] {
			r[sh+i].Sub(r[sh+i], t.Mul(lr, v))
		}
		r = r[:len(r)-1].trim()
	}
	return r
}

// ipolyGCD is the primitive gcd of a and b (primitive PRS).
func ipolyGCD(a, b ipoly) ipoly {
	a, b = ipolyPrimitive(a.trim()), ipolyPrimitive(b.trim())
	if len(a) < len(b) {
		a, b = b, a
	}
	for len(b) > 0 {
		r := ipolyPrimitive(ipolyPseudoRem(a, b))
		a, b = b, r
	}
	return a
}

// ipolyExactQuo divides a by b, which divides it exactly over the rationals;
// the quotient is scaled to a primitive integer polynomial.
func ipolyExactQuo(a, b ipoly) ipoly {
	n := len(a) - len(b) + 1
	if n <= 0 {
		return nil
	}
	// By Gauss's lemma the primitive divisor gives an integer quotient.
	b = ipolyPrimitive(b)
	d := len(b) - 1
	r := a.clone()
	q := make(ipoly, n)
	t := new(big.Int)
	for k := n - 1; k >= 0; k-- {
		q[k] = r[k+d].Quo(r[k+d], b[d])
		for i, v := range b[:d] {
			r[k+i].Sub(r[k+i], t.Mul(q[k], v))
		}
	}
	return ipolyPrimitive(q.trim())
}

func signVariations(p ipoly) int {
	v, prev := 0, 0
	for _, c := range p {
		s := c.Sign()
		if s == 0 {
			continue
		}
		if prev != 0 && s != prev {
			v++
		}
		prev = s
	}
	return v
}

func ipolyReverse(p ipoly) ipoly {
	q := make(ipoly, len(p))
	for i, v := range p {
		q[len(p)-1-i] = v
	}
	return q
}

// floatScale is the least k ≥ 0 with v·2^k an integer for every v.
func floatScale(vs ...[]float64) int {
	k := 0
	for _, s := range vs {
		for _, v := range s {
			if v == 0 {
				continue
			}
			m, e := math.Frexp(math.Abs(v))
			mi := uint64(m * (1 << 53))
			tz := 0
			for mi&1 == 0 {
				mi >>= 1
				tz++
			}
			k = max(k, 53-e-tz)
		}
	}
	return k
}

// scaledInt is v·2^k, an integer by floatScale's choice of k.
func scaledInt(v float64, k int) *big.Int {
	if v == 0 {
		return new(big.Int)
	}
	m, e := math.Frexp(math.Abs(v))
	z := new(big.Int).SetUint64(uint64(m * (1 << 53)))
	if sh := e - 53 + k; sh >= 0 {
		z.Lsh(z, uint(sh))
	} else {
		z.Rsh(z, uint(-sh))
	}
	if v < 0 {
		z.Neg(z)
	}
	return z
}

// charpolyLeading is det(tI − M) and det(tI − M₁₁) of its leading block of
// order n−1, from one Berkowitz pass.
func charpolyLeading(n int, M []*big.Int) (lead, full ipoly) {
	asc := func(c []*big.Int) ipoly {
		o := make(ipoly, len(c))
		for i := range o {
			o[i] = c[len(c)-1-i]
		}
		return o
	}
	c := []*big.Int{big.NewInt(1), new(big.Int).Neg(M[0])}
	if n == 1 {
		return ipoly{big.NewInt(1)}, asc(c)
	}
	t := new(big.Int)
	for r := 1; r < n; r++ {
		if r == n-1 {
			lead = asc(c)
		}
		tcol := berkowitzColumn(n, r, M)
		nc := make([]*big.Int, r+2)
		for i := range nc {
			nc[i] = new(big.Int)
			for j := 0; j <= min(i, len(c)-1); j++ {
				nc[i].Add(nc[i], t.Mul(tcol[i-j], c[j]))
			}
		}
		c = nc
	}
	return lead, asc(c)
}

// berkowitzColumn is the first column [1, −a, −R·S, −R·M·S, …] of order
// r+1 of Berkowitz's Toeplitz factor for the leading (r+1)×(r+1) block.
func berkowitzColumn(n, r int, M []*big.Int) []*big.Int {
	out := newIpoly(r + 2)
	out[0].SetInt64(1)
	out[1].Neg(M[r*n+r])
	t := new(big.Int)
	v, nv := newIpoly(r), newIpoly(r)
	for i := range r {
		v[i].Set(M[i*n+r])
	}
	for k := 2; k <= r+1; k++ {
		s := out[k]
		row := M[r*n : r*n+r]
		for i, m := range row {
			if m.Sign() != 0 && v[i].Sign() != 0 {
				s.Add(s, t.Mul(m, v[i]))
			}
		}
		s.Neg(s)
		if k == r+1 {
			break
		}
		for i := range r {
			acc := nv[i].SetInt64(0)
			mi := M[i*n : i*n+r]
			for l, m := range mi {
				if m.Sign() != 0 && v[l].Sign() != 0 {
					acc.Add(acc, t.Mul(m, v[l]))
				}
			}
		}
		v, nv = nv, v
	}
	return out
}

// ipolySplit is p(jw) = re(X) + j·w·im(X) in X = w², sharing the entries
// of p it does not negate.
func ipolySplit(p ipoly) (re, im ipoly) {
	re, im = make(ipoly, (len(p)+1)/2), make(ipoly, len(p)/2)
	var neg []big.Int
	for i, v := range p {
		o := re
		if i%2 == 1 {
			o = im
		}
		if (i/2)%2 == 0 {
			o[i/2] = v
			continue
		}
		if neg == nil {
			neg = make([]big.Int, (len(p)+1)/2)
		}
		o[i/2] = neg[i/4*2+i%2].Neg(v)
	}
	return re, im
}

// ipolyShift is X·p.
func ipolyShift(p ipoly) ipoly {
	if len(p) == 0 {
		return p
	}
	return append(ipoly{new(big.Int)}, p...)
}

// absSqIm is |p(jw)|² as a polynomial in X = w².
func absSqIm(p ipoly) ipoly {
	re, im := ipolySplit(p)
	one := big.NewInt(1)
	return ipolyAxpy(one, ipolyMul(re, re), one, ipolyShift(ipolyMul(im, im)))
}

// ipolyBilinear is Σ p_i (1+v)^i (1−v)^{n−i}: p(z)·(1−v)^n at z = (1+v)/(1−v).
func ipolyBilinear(p ipoly, n int) ipoly {
	plus := []ipoly{{big.NewInt(1)}}
	minus := []ipoly{{big.NewInt(1)}}
	for i := 1; i <= n; i++ {
		plus = append(plus, ipolyMul(plus[i-1], ipoly{big.NewInt(1), big.NewInt(1)}))
		minus = append(minus, ipolyMul(minus[i-1], ipoly{big.NewInt(1), big.NewInt(-1)}))
	}
	var o ipoly
	one := big.NewInt(1)
	for i, c := range p {
		if c.Sign() == 0 {
			continue
		}
		o = ipolyAxpy(one, o, c, ipolyMul(plus[i], minus[n-i]))
	}
	return o
}

// loopPolys is the explicit SISO loop (a, b, c, d) as N/D of integer
// polynomials, exactly: in t = 2^k·s (continuous) or in the bilinear v,
// z = (1+v)/(1−v) (discrete), with numZ, denZ in z. num2 and den2 are
// |N|² and |D|² on the boundary, in X = x², x = 2^k·ω or tan(ωΔt/2).
type loopPolys struct {
	num, den, numZ, denZ ipoly
	num2, den2           ipoly
	k                    int
	dt                   float64
}

func newLoopPolys(n int, a, b, c []float64, d, dt float64) (*loopPolys, bool) {
	if n == 0 || n > marginCountMaxOrder {
		return nil, false
	}
	kb, kc, kd := floatScale(b), floatScale(c), floatScale([]float64{d})
	K := floatScale(a)
	if K > 4000 || kb > 4000 || kc > 4000 || kd > 4000 {
		return nil, false
	}
	N1 := n + 1
	M := make([]*big.Int, N1*N1)
	for i := range n {
		for j := range n {
			M[i*N1+j] = scaledInt(a[i*n+j], K)
		}
		M[i*N1+n] = scaledInt(b[i], kb)
		M[n*N1+i] = scaledInt(c[i], kc)
	}
	M[n*N1+n] = new(big.Int)
	q1, qf := charpolyLeading(N1, M)
	R := ipolyAxpy(big.NewInt(1), append(ipoly{new(big.Int)}, q1...), big.NewInt(-1), qf)
	if dt > 0 {
		for i := range q1 {
			q1[i].Lsh(q1[i], uint(K*i))
		}
		for i := range R {
			R[i].Lsh(R[i], uint(K*i))
		}
	}
	p2kd := new(big.Int).Lsh(big.NewInt(1), uint(kd))
	dh := scaledInt(d, kd)
	if e := K - kb - kc; e >= 0 {
		R = ipolyAxpy(new(big.Int).Lsh(p2kd, uint(e)), R, new(big.Int), nil)
	} else {
		sh := new(big.Int).Lsh(big.NewInt(1), uint(-e))
		dh.Mul(dh, sh)
		p2kd.Mul(p2kd, sh)
		R = ipolyAxpy(new(big.Int).Lsh(big.NewInt(1), uint(kd)), R, new(big.Int), nil)
	}
	lp := &loopPolys{k: K, dt: dt}
	lp.num = ipolyAxpy(big.NewInt(1), R, dh, q1)
	lp.den = ipolyAxpy(p2kd, q1, new(big.Int), nil)
	lp.numZ, lp.denZ = lp.num, lp.den
	if dt > 0 {
		lp.num, lp.den = ipolyBilinear(lp.num, n), ipolyBilinear(lp.den, n)
	}
	lp.num2, lp.den2 = absSqIm(lp.num), absSqIm(lp.den)
	return lp, true
}

// structuralCore is the SISO explicit sys restricted to the states that
// the input reaches and that reach the output through the exact nonzero
// pattern of A: the other states enter the transfer function through
// exactly zero blocks only, so it is the same exactly. It is sys itself
// where every state is kept, and nil where none is.
func structuralCore(sys *System) *System {
	n, _, _ := sys.Dims()
	ar, br, cr := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	reach, obs := make([]bool, n), make([]bool, n)
	var stack []int
	for i := range n {
		if br.Data[i*br.Stride] != 0 {
			reach[i] = true
			stack = append(stack, i)
		}
	}
	for len(stack) > 0 {
		j := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for i := range n {
			if !reach[i] && ar.Data[i*ar.Stride+j] != 0 {
				reach[i] = true
				stack = append(stack, i)
			}
		}
	}
	for j := range n {
		if cr.Data[j] != 0 {
			obs[j] = true
			stack = append(stack, j)
		}
	}
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for j := range n {
			if !obs[j] && ar.Data[i*ar.Stride+j] != 0 {
				obs[j] = true
				stack = append(stack, j)
			}
		}
	}
	var keep []int
	for i := range n {
		if reach[i] && obs[i] {
			keep = append(keep, i)
		}
	}
	if len(keep) == n {
		return sys
	}
	k := len(keep)
	if k == 0 {
		return nil
	}
	a, b, c := make([]float64, k*k), make([]float64, k), make([]float64, k)
	for ii, i := range keep {
		for jj, j := range keep {
			a[ii*k+jj] = ar.Data[i*ar.Stride+j]
		}
		b[ii], c[ii] = br.Data[i*br.Stride], cr.Data[i]
	}
	core, err := NewFromSlices(k, 1, 1, a, b, c, []float64{sys.D.At(0, 0)}, sys.Dt)
	if err != nil {
		return nil
	}
	return core
}

func (sys *System) n() int {
	n, _, _ := sys.Dims()
	return n
}

// taylorShiftBy is p(y + a).
func taylorShiftBy(p ipoly, a *big.Int) ipoly {
	q := p.clone()
	n := len(q)
	t := new(big.Int)
	for i := range n {
		for j := n - 2; j >= i; j-- {
			q[j].Add(q[j], t.Mul(a, q[j+1]))
		}
	}
	return q
}

// squarefreePrime is the Mersenne prime 2^61 − 1.
const squarefreePrime = 1<<61 - 1

func mulMod(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	_, r := bits.Div64(hi, lo, squarefreePrime)
	return r
}

func powMod(a, e uint64) uint64 {
	r := uint64(1)
	for ; e > 0; e >>= 1 {
		if e&1 == 1 {
			r = mulMod(r, a)
		}
		a = mulMod(a, a)
	}
	return r
}

// squarefreeModPrime reports a proof that p is squarefree over the
// rationals: modulo the prime, which does not divide its leading
// coefficient, gcd(p, p′) is a constant. False proves nothing.
func squarefreeModPrime(p ipoly) bool {
	dp := ipolyDeriv(p)
	return len(reduceModPrime(dp)) == len(dp) && coprimeModPrime(p, dp)
}

// coprimeModPrime reports a proof that p and q have no common factor over
// the rationals: modulo the prime, which does not divide p's leading
// coefficient, gcd(p, q) is a constant. A common factor g of degree ≥ 1
// keeps its degree modulo the prime (its leading coefficient divides
// p's) and divides both. False proves nothing.
func coprimeModPrime(p, q ipoly) bool {
	a := reduceModPrime(p)
	if len(a) != len(p) || len(a) == 0 {
		return false
	}
	b := reduceModPrime(q)
	for len(b) > 0 {
		inv := powMod(b[len(b)-1], squarefreePrime-2)
		for len(a) >= len(b) {
			q := mulMod(a[len(a)-1], inv)
			sh := len(a) - len(b)
			for i, c := range b {
				a[sh+i] = (a[sh+i] + squarefreePrime - mulMod(q, c)) % squarefreePrime
			}
			for len(a) > 0 && a[len(a)-1] == 0 {
				a = a[:len(a)-1]
			}
			if len(a) == 0 {
				break
			}
		}
		a, b = b, a
	}
	return len(a) == 1
}

func reduceModPrime(q ipoly) []uint64 {
	m := big.NewInt(squarefreePrime)
	o := make([]uint64, len(q))
	t := new(big.Int)
	for i, c := range q {
		o[i] = t.Mod(c, m).Uint64()
	}
	for len(o) > 0 && o[len(o)-1] == 0 {
		o = o[:len(o)-1]
	}
	return o
}

// exactLoopPolys is the loopPolys of the structural core of the explicit
// SISO sys, or with descriptor set of the descriptor SISO sys itself; nil
// outside the exact scope.
func exactLoopPolys(sys *System, descriptor bool) *loopPolys {
	if _, m, p := sys.Dims(); m != 1 || p != 1 || sys.internalDelayCount() != 0 {
		return nil
	}
	if newDescriptorPolicy(sys).isDescriptor() {
		if !descriptor {
			return nil
		}
		return loopPolysOf(sys)
	}
	if core := structuralCore(sys); core != nil {
		return loopPolysOf(core)
	}
	return nil
}

func loopPolysOf(sys *System) *loopPolys {
	n := sys.n()
	if n > marginCountMaxOrder {
		return nil
	}
	ar, br, cr := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range n {
		copy(a[i*n:(i+1)*n], ar.Data[i*ar.Stride:i*ar.Stride+n])
		b[i], c[i] = br.Data[i*br.Stride], cr.Data[i]
	}
	var lp *loopPolys
	ok := false
	if newDescriptorPolicy(sys).isDescriptor() {
		er := sys.E.RawMatrix()
		e := make([]float64, n*n)
		for i := range n {
			copy(e[i*n:(i+1)*n], er.Data[i*er.Stride:i*er.Stride+n])
		}
		lp, ok = newDescriptorLoopPolys(n, e, a, b, c, sys.D.At(0, 0), sys.Dt)
	} else {
		lp, ok = newLoopPolys(n, a, b, c, sys.D.At(0, 0), sys.Dt)
	}
	if !ok {
		return nil
	}
	return lp
}
