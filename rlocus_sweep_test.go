package controlsys

import (
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
	"slices"
)

// Each case is a SISO loop k·Z(s)/P(s) (+D) with dyadic poles, zeros and
// gain, realized as a companion form, a Givens-rotated companion or a
// power-of-two-scaled companion, optionally discrete with an input delay.
// The exact oracles give the break points of the intended loop and of its
// rounded realization.

const (
	rlswCases = 2000
	rlswSeed1 = 0x5eed19
	rlswSeed2 = 0x0c0ffee
)

type rlswCase struct {
	n, L         int
	dt           float64
	a, b, c      []float64
	d            float64
	num, den     []*big.Rat // intended, descending; den monic without z^L
	poles, zeros []complex128
	desc         string
}

func (c *rlswCase) String() string {
	return fmt.Sprintf("%s n=%d L=%d dt=%g\nA=%v\nB=%v\nC=%v\nD=%v", c.desc, c.n, c.L, c.dt, c.a, c.b, c.c, c.d)
}

func rlswPolyFromRoots(roots []complex128) []*big.Rat {
	p := []*big.Rat{big.NewRat(1, 1)}
	for i := 0; i < len(roots); i++ {
		r := roots[i]
		if imag(r) == 0 {
			p = fzRatPolyMul(p, []*big.Rat{big.NewRat(1, 1), new(big.Rat).Neg(fzRat(real(r)))})
			continue
		}
		re, im := fzRat(real(r)), fzRat(imag(r))
		sum := new(big.Rat).Mul(re, big.NewRat(-2, 1))
		prod := new(big.Rat).Add(new(big.Rat).Mul(re, re), new(big.Rat).Mul(im, im))
		p = fzRatPolyMul(p, []*big.Rat{big.NewRat(1, 1), sum, prod})
		i++
	}
	return p
}

func rlswF(x *big.Rat) float64 {
	f, _ := x.Float64()
	return f
}

func rlswGenRoots(r *rand.Rand, cnt int, sc float64, allowSpecial bool) []complex128 {
	var out []complex128
	real1 := func() float64 { return float64(r.IntN(97)-64) / 32 * sc }
	pair := func(re, im float64) { out = append(out, complex(re, im), complex(re, -im)) }
	if allowSpecial && cnt >= 2 {
		switch r.IntN(10) {
		case 0:
			p := real1()
			m := 2
			if cnt >= 3 && r.IntN(2) == 0 {
				m = 3
			}
			for range m {
				out = append(out, complex(p, 0))
			}
		case 1:
			p := -float64(8+r.IntN(40)) / 32 * sc
			delta := math.Ldexp(1, -(8 + r.IntN(8)))
			out = append(out, complex(p, 0))
			if cnt >= 3 && r.IntN(2) == 0 {
				pair(p*(1+delta), math.Abs(p)*delta*float64(1+r.IntN(3))/4)
			} else {
				out = append(out, complex(p*(1+delta), 0))
			}
		case 2:
			re := -float64(8+r.IntN(40)) / 32 * sc
			pair(re, math.Abs(re)*math.Ldexp(1, -(6+r.IntN(14))))
		case 3:
			out = append(out, 0)
			if r.IntN(2) == 0 {
				out = append(out, 0)
			}
		}
	}
	for len(out) < cnt {
		if cnt-len(out) >= 2 && r.IntN(3) == 0 {
			pair(float64(r.IntN(65)-48)/32*sc, float64(1+r.IntN(48))/32*sc)
			continue
		}
		out = append(out, complex(real1(), 0))
	}
	return out
}

func rlswRotate(r *rand.Rand, n int, a, b, c []float64) {
	for range n + 1 {
		i, j := r.IntN(n), r.IntN(n)
		if i == j {
			continue
		}
		p, q := float64(1+r.IntN(7)), float64(1+r.IntN(7))
		h := p*p + q*q
		cs, sn := (p*p-q*q)/h, 2*p*q/h
		rot := func(x, y float64) (float64, float64) {
			return float64(cs*x) - float64(sn*y), float64(sn*x) + float64(cs*y)
		}
		for k := range n {
			a[i*n+k], a[j*n+k] = rot(a[i*n+k], a[j*n+k])
		}
		for k := range n {
			a[k*n+i], a[k*n+j] = rot(a[k*n+i], a[k*n+j])
		}
		b[i], b[j] = rot(b[i], b[j])
		c[i], c[j] = rot(c[i], c[j])
	}
}

func rlswGenerate() []rlswCase {
	r := rand.New(rand.NewPCG(rlswSeed1, rlswSeed2))
	var cases []rlswCase
	for len(cases) < rlswCases {
		n := 2 + r.IntN(4)
		e := -16 + r.IntN(27)
		sc := math.Ldexp(1, e)
		poles := rlswGenRoots(r, n, sc, true)
		nz := r.IntN(n)
		zeros := rlswGenRoots(r, nz, sc, r.IntN(4) == 0)
		if len(zeros) > nz {
			zeros = zeros[:nz]
			if nz > 0 && imag(zeros[nz-1]) > 0 {
				zeros[nz-1] = complex(real(zeros[nz-1]), 0)
			}
		}
		sign := 1.0
		if r.IntN(2) == 0 {
			sign = -1
		}
		k := sign * float64(1+r.IntN(15)) / 4 * math.Ldexp(1, e*(n-nz))
		d := 0.0
		if r.IntN(10) == 0 {
			d = float64(r.IntN(2)*2-1) * float64(1+r.IntN(8)) / 4
		}
		den := rlswPolyFromRoots(poles)
		zp := rlswPolyFromRoots(zeros)
		num := make([]*big.Rat, n+1)
		for i := range num {
			num[i] = new(big.Rat).Mul(fzRat(d), den[i])
			if j := i - (n - nz); j >= 0 {
				num[i].Add(num[i], new(big.Rat).Mul(fzRat(k), zp[j]))
			}
		}
		if len(fzTrimRat(num)) == 0 {
			continue
		}
		a := make([]float64, n*n)
		b := make([]float64, n)
		c := make([]float64, n)
		for i := 0; i < n-1; i++ {
			a[i*n+i+1] = 1
		}
		for j := range n {
			a[(n-1)*n+j] = -rlswF(den[n-j])
			c[j] = rlswF(new(big.Rat).Sub(num[n-j], new(big.Rat).Mul(fzRat(d), den[n-j])))
		}
		b[n-1] = 1
		desc := "companion"
		switch kind := r.IntN(20); {
		case kind >= 7 && kind < 16:
			rlswRotate(r, n, a, b, c)
			desc = "rotated"
		case kind >= 16:
			ks := make([]int, n)
			for i := range ks {
				ks[i] = r.IntN(9) - 4
			}
			for i := range n {
				for j := range n {
					a[i*n+j] = math.Ldexp(a[i*n+j], ks[i]-ks[j])
				}
				b[i] = math.Ldexp(b[i], ks[i])
				c[i] = math.Ldexp(c[i], -ks[i])
			}
			desc = "scaled"
		}
		cs := rlswCase{n: n, a: a, b: b, c: c, d: d, num: num, den: den, poles: poles, zeros: zeros, desc: desc}
		if r.IntN(5) == 0 {
			cs.dt, cs.L = 1, 1+r.IntN(3)
		}
		cases = append(cases, cs)
	}
	return cases
}

func (c *rlswCase) system() (*System, error) {
	sys, err := NewFromSlices(c.n, 1, 1, c.a, c.b, c.c, []float64{c.d}, c.dt)
	if err != nil {
		return nil, err
	}
	if c.L > 0 {
		if err := sys.SetInputDelay([]float64{float64(c.L)}); err != nil {
			return nil, err
		}
	}
	return sys, nil
}

// rlswOracle is the exact breakaway answer of one TF N/D (D including z^L).
// With exact set (the float-realization oracle of rlswCase.oracles), the
// answer is exact's accepted set: every distinct real root of N'D − ND' of
// the float realization's exact TF with K ≥ 0 (RootLocus semantics,
// c = 0), the numerator of C(sI−A)⁻¹B cut to the intended degree. RootLocus
// cuts it by a float Markov resolution test instead, which may keep
// rounding-level coefficients; the exact sets of the cuts at the degrees
// alt covers (intended+1 … n−1) are accepted too.
type rlswOracle struct {
	posed    bool
	required []float64
	scale    float64
	exact    *rvOracle
	alt      func(deg int) rvOracle
	altDeg   [2]int
}

// rlswExactOracle returns the float-realization oracle of c with the
// numerator of C(sI−A)⁻¹B cut to degree spDeg.
func rlswExactOracle(c *rlswCase, spDeg int) rlswOracle {
	mk := func(deg int) rvOracle { return rvBreakOracle(rvTrimmedTF(c.a, c.b, c.c, c.d, c.n, c.L, deg)) }
	o := mk(spDeg)
	r := rlswOracle{posed: !o.Cancel, scale: o.R, exact: &o, alt: mk, altDeg: [2]int{spDeg + 1, c.n - 1}}
	for _, p := range o.Pts {
		r.required = append(r.required, p.X)
	}
	return r
}

func rlswRatDeriv(p []*big.Rat) []*big.Rat {
	if len(p) <= 1 {
		return nil
	}
	out := make([]*big.Rat, len(p)-1)
	for i := range out {
		out[i] = new(big.Rat).Mul(p[i], big.NewRat(int64(len(p)-1-i), 1))
	}
	return out
}

func rlswRatSub(a, b []*big.Rat) []*big.Rat {
	out := make([]*big.Rat, max(len(a), len(b)))
	for i := range out {
		out[i] = new(big.Rat)
		if j := i - (len(out) - len(a)); j >= 0 {
			out[i].Add(out[i], a[j])
		}
		if j := i - (len(out) - len(b)); j >= 0 {
			out[i].Sub(out[i], b[j])
		}
	}
	return fzTrimRat(out)
}

func rlswRatQuo(a, b []*big.Rat) []*big.Rat {
	r := make([]*big.Rat, len(a))
	for i, x := range a {
		r[i] = new(big.Rat).Set(x)
	}
	q := make([]*big.Rat, len(a)-len(b)+1)
	var t big.Rat
	for i := range q {
		q[i] = new(big.Rat).Quo(r[i], b[0])
		for j := range b {
			r[i+j].Sub(r[i+j], t.Mul(q[i], b[j]))
		}
	}
	return q
}

// rlswRealRoots isolates the distinct real roots of the descending p.
func rlswRealRoots(p []*big.Rat) (roots []float64, ok bool) {
	p = fzTrimRat(p)
	asc := make(fzMgPoly, len(p))
	for i, x := range p {
		asc[len(p)-1-i] = x
	}
	if len(asc) > 0 && asc[0].Sign() == 0 {
		roots = append(roots, 0)
	}
	pos, _, ok1 := fzMgPositiveRoots(asc)
	neg := make(fzMgPoly, len(asc))
	for i, x := range asc {
		neg[i] = new(big.Rat).Set(x)
		if i%2 == 1 {
			neg[i].Neg(neg[i])
		}
	}
	negr, _, ok2 := fzMgPositiveRoots(neg)
	for _, x := range pos {
		if x.cluster {
			return nil, false
		}
		roots = append(roots, fzMgMid(x.lo, x.hi))
	}
	for _, x := range negr {
		if x.cluster {
			return nil, false
		}
		roots = append(roots, -fzMgMid(x.lo, x.hi))
	}
	return roots, ok1 && ok2
}

func rlswFloatRoots(p []*big.Rat) []complex128 {
	p = fzTrimRat(p)
	if len(p) <= 1 {
		return nil
	}
	f := make(Poly, len(p))
	for i, x := range p {
		f[i] = rlswF(x)
	}
	r, err := f.Roots()
	if err != nil {
		return nil
	}
	return r
}

func rlswSquareFree(p []*big.Rat) []*big.Rat {
	p = fzTrimRat(p)
	if len(p) <= 2 {
		return p
	}
	g := fzPolyGcdRat(p, rlswRatDeriv(p))
	if len(g) <= 1 {
		return p
	}
	return rlswRatQuo(p, g)
}

func newRlswOracle(num, den []*big.Rat) rlswOracle {
	num, den = fzTrimRat(num), fzTrimRat(den)
	o := rlswOracle{}
	if len(num) == 0 || len(den) == 0 {
		return o
	}
	if g := fzPolyGcdRat(den, num); len(g) > 1 {
		return o
	}
	pr := rlswFloatRoots(den)
	R := 0.0
	for _, x := range pr {
		R = math.Max(R, cmplx.Abs(x))
	}
	if R == 0 || math.IsNaN(R) {
		R = 1
	}
	o.scale = R
	S := func(x complex128) float64 { return math.Max(cmplx.Abs(x), 1e-3*R) }
	dsf, nsf := rlswFloatRoots(rlswSquareFree(den)), rlswFloatRoots(rlswSquareFree(num))
	all := slices.Concat(dsf, nsf)
	for i, x := range all {
		for _, y := range all[i+1:] {
			if cmplx.Abs(x-y) < 1e-5*S(x) {
				return o
			}
		}
	}
	q := rlswRatSub(fzRatPolyMul(rlswRatDeriv(num), den), fzRatPolyMul(num, rlswRatDeriv(den)))
	if len(q) == 0 {
		o.posed = true
		return o
	}
	gD := fzPolyGcdRat(q, den)
	qr := rlswRatQuo(q, gD)
	var gN []*big.Rat
	if len(num) > 1 {
		gN = fzPolyGcdRat(qr, num)
		qr = rlswRatQuo(qr, gN)
	}
	for _, x := range rlswFloatRoots(qr) {
		if imag(x) != 0 && math.Abs(imag(x)) < 1e-6*S(x) {
			return o
		}
	}
	cand, ok := rlswRealRoots(qr)
	if !ok {
		return o
	}
	slices.Sort(cand)
	for i := 1; i < len(cand); i++ {
		if cand[i]-cand[i-1] < 1e-6*S(complex(cand[i], 0)) {
			return o
		}
	}
	for _, g := range [][]*big.Rat{gD, gN} {
		if len(g) <= 1 {
			continue
		}
		rs, ok := rlswRealRoots(g)
		if !ok {
			return o
		}
		o.required = append(o.required, rs...)
	}
	for _, x := range cand {
		for _, y := range all {
			if cmplx.Abs(complex(x, 0)-y) < 1e-6*S(y) {
				return o
			}
		}
		xr := fzRat(x)
		dv, nv := fzPolyEvalRat(den, xr), fzPolyEvalRat(num, xr)
		if dv.Sign()*nv.Sign() < 0 {
			o.required = append(o.required, x)
		}
	}
	slices.Sort(o.required)
	o.required = slices.CompactFunc(o.required, func(x, y float64) bool { return rlswSamePoint(complex(x, 0), complex(y, 0)) })
	o.posed = true
	return o
}

// rlswSamePoint reports whether x and y are one break point listed twice.
func rlswSamePoint(x, y complex128) bool {
	return x == y || cmplx.Abs(x-y) <= 1e-6*math.Max(cmplx.Abs(x), 1e-300)
}

// rlswDuplicate returns a break point bp lists twice.
func rlswDuplicate(bp []complex128) (complex128, bool) {
	for i, x := range bp {
		if slices.ContainsFunc(bp[i+1:], func(y complex128) bool { return rlswSamePoint(x, y) }) {
			return x, true
		}
	}
	return 0, false
}

// accepts reports whether bp is the required set, each point listed once.
func (o rlswOracle) accepts(bp []complex128) bool {
	if o.exact != nil {
		if !o.posed {
			return false
		}
		if ok, _, _ := o.exact.match(bp); ok {
			return true
		}
		for deg := o.altDeg[0]; o.alt != nil && deg <= o.altDeg[1]; deg++ {
			if a := o.alt(deg); !a.Cancel {
				if ok, _, _ := a.match(bp); ok {
					return true
				}
			}
		}
		return false
	}
	if _, dup := rlswDuplicate(bp); !o.posed || dup {
		return false
	}
	tol := func(x float64) float64 { return 1e-4 * math.Max(math.Abs(x), 1e-3*o.scale) }
	for _, z := range bp {
		if imag(z) != 0 || !slices.ContainsFunc(o.required, func(x float64) bool { return math.Abs(real(z)-x) <= tol(x) }) {
			return false
		}
	}
	for _, x := range o.required {
		if !slices.ContainsFunc(bp, func(z complex128) bool { return math.Abs(real(z)-x) <= tol(x) }) {
			return false
		}
	}
	return true
}

// rlswGains is the sweep's gain grid for feedthrough d: {0, 1}, or {0, 1/2}
// when 1+d = 0 would make K = 1 an algebraic loop.
func rlswGains(d float64) []float64 {
	if 1+d == 0 {
		return []float64{0, 0.5}
	}
	return []float64{0, 1}
}

func (c *rlswCase) oracles() (oInt, oFlt rlswOracle) {
	lag := func(p []*big.Rat) []*big.Rat {
		out := slices.Clone(p)
		for range c.L {
			out = append(out, new(big.Rat))
		}
		return out
	}
	oInt = newRlswOracle(c.num, lag(c.den))
	spDeg := c.n
	if c.num != nil {
		spDeg = len(rlswRatSub(c.num, fzRatPolyMul([]*big.Rat{fzRat(c.d)}, c.den))) - 1
	}
	oFlt = rlswExactOracle(c, spDeg)
	return oInt, oFlt
}
