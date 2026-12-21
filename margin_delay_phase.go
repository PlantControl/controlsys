package controlsys

import (
	"cmp"
	"math"
	"math/big"
	"slices"
)

type delayedPhase struct {
	*phaseCounter
	tau      dd
	dc       ipoly
	kt       int
	reverses bool
}

type phasePoint struct {
	w float64
	x *big.Int
	q int
}

func (pc *delayedPhase) coordinates(a phasePoint) (*big.Int, int) {
	if a.x != nil {
		return a.x, a.q
	}
	return pc.cc.point(a.w)
}

func (pc *delayedPhase) compare(a, b phasePoint) int {
	if c := cmp.Compare(a.w, b.w); c != 0 || a.x == nil && b.x == nil {
		return c
	}
	m, q := pc.coordinates(a)
	n, r := pc.coordinates(b)
	return cmpScaled(m, q, n, r)
}

// The frequency sent to the caller can lie outside the entire resonance.
// Keep X for each root until both the frequency and the phase have settled.
func (pc *delayedPhase) root(s ipoly, r rootInterval) (phasePoint, bool) {
	point := func(x *big.Int, q int) phasePoint { return phasePoint{pc.cc.omegaOf(x, q), x, q} }
	if r.exact {
		return point(r.lo, r.q), true
	}
	lo, hi, q, exact, ok := interior(s, r)
	if !ok {
		return phasePoint{}, false
	}
	if exact {
		return point(lo, q), true
	}
	sl := s.signAtScratch(lo, q, &pc.cc.s)
	m := new(big.Int)
	// The ends of the bracket can have the same phase on opposite
	// sides of an arbitrarily narrow resonance. Resolve the two squared
	// magnitudes separately so cancellation in their ratio cannot hide it.
	settled := func(p ipoly) bool {
		a, i, sa := p.mantAt(lo, q, &pc.lp.sc)
		b, j, sb := p.mantAt(hi, q, &pc.lp.sc)
		return sa > 0 && sb > 0 && math.Abs(a-math.Ldexp(b, j-i)) <= 0x1p-44*a
	}
	for i := range 4096 {
		if i%8 == 0 && lo.BitLen()-m.Sub(hi, lo).BitLen() >= 64 && settled(pc.lp.num2) && settled(pc.lp.den2) {
			a, b := point(lo, q), point(hi, q)
			if math.IsInf(a.w, 1) {
				return a, true
			}
			if a.w == b.w && math.Abs(wrapDegrees(pc.at(a)-pc.at(b))) <= 1e-11 {
				return a, true
			}
		}
		m.Add(lo, hi)
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		switch s.signAtScratch(m, q, &pc.cc.s) {
		case 0:
			return point(m, q), true
		case sl:
			lo, m = m, lo
		default:
			hi, m = m, hi
		}
	}
	return phasePoint{}, false
}

func (pc *delayedPhase) roots(p ipoly) ([]phasePoint, bool) {
	for len(p) > 0 && p[0].Sign() == 0 {
		p = p[1:]
	}
	if len(p) <= 1 || signVariations(p) == 0 {
		return nil, true
	}
	p = ipolyPrimitive(p)
	s := p
	if !squarefreeModPrime(p) {
		if g := ipolyGCD(p, ipolyDeriv(p)); len(g) > 1 {
			s = ipolyExactQuo(p, g)
		}
	}
	roots, ok := isolatePositive(s)
	if !ok {
		return nil, false
	}
	cc := crossingCounter{p: p}
	points := make([]phasePoint, 0, len(roots))
	for _, r := range roots {
		if r.exact {
			if !cc.oddMultiplicityAt(r.lo, r.q) {
				continue
			}
		} else if p.signAtScratch(r.lo, r.q, &pc.cc.s) == p.signAtScratch(r.hi, r.q, &pc.cc.s) {
			continue
		}
		a, ok := pc.root(s, r)
		if !ok || a.w < 0x1p-1022 {
			return nil, false
		}
		if !math.IsInf(a.w, 1) {
			points = append(points, a)
		}
	}
	slices.SortFunc(points, pc.compare)
	return points, true
}

// Between consecutive axes of the rational part its phase stays in one
// quadrant. Split also at reversals of the total phase, where two crossings
// can hide between samples with the same sign.
func (pc *delayedPhase) breaks() (ws []phasePoint, ok bool) {
	lp, tau := pc.lp, pc.tau
	r, q := pc.re, pc.im
	// With x=2^k ω and X=x², the phase is arg(R(X)+i x Q(X)) − τω.
	// The numerator of its derivative in x is
	// R(Q+2XQ')−2XR'Q−(τ/2^k)(R²+XQ²).
	dr := ipolyDeriv(r)
	dq := ipolyAxpy(big.NewInt(1), q, big.NewInt(2), ipolyShift(ipolyDeriv(q)))
	slope := ipolyAxpy(big.NewInt(1), ipolyMul(r, dq), big.NewInt(-2), ipolyShift(ipolyMul(dr, q)))
	k := floatScale([]float64{tau.hi, tau.lo})
	t := new(big.Int).Add(scaledInt(tau.hi, k), scaledInt(tau.lo, k))
	scale := new(big.Int).Lsh(big.NewInt(1), uint(k+lp.k))
	turn := ipolyAxpy(scale, slope, t.Neg(t), ipolyMul(lp.num2, lp.den2))
	pc.dc = ipolyAxpy(scale, q, t, r)
	pc.kt = k
	for i, p := range []ipoly{r, q, turn} {
		pc.reverses = i == 2
		roots, found := pc.roots(p)
		if !found {
			return ws, false
		}
		if i == 2 {
			pc.reverses = len(roots) > 0
		}
		for _, a := range roots {
			ws = append(ws, phasePoint{w: math.Nextafter(a.w, 0)}, a, phasePoint{w: math.Nextafter(a.w, math.Inf(1))})
		}
	}
	return ws, true
}

func (pc *delayedPhase) origin() float64 {
	for i := range max(len(pc.re), len(pc.im)) {
		if i < len(pc.re) && pc.re[i].Sign() != 0 {
			return phaseOffsetDeg(complex(float64(pc.re[i].Sign()), 0))
		}
		if i < len(pc.im) && pc.im[i].Sign() != 0 {
			return phaseOffsetDeg(complex(0, float64(pc.im[i].Sign())))
		}
	}
	return math.NaN()
}

func (pc *delayedPhase) at(a phasePoint) float64 {
	m, q := a.x, a.q
	if m == nil {
		m, q = pc.cc.pointInto(&pc.cc.s.mi, a.w)
	}
	return pc.offset(m, q, a.w)
}

func (pc *delayedPhase) offset(m *big.Int, q int, w float64) float64 {
	v := pc.vectorAt(m, q)
	if w*pc.tau.hi < 0.125 && real(v) < 0 && math.Abs(imag(v)) <= -real(v)/32 {
		return pc.lowOffset(m, q, w, imag(v)/real(v))
	}
	off := phaseOffsetDeg(v * delayFactorSum(complex(0, w), pc.tau))
	if pc.reverses && math.Abs(off) < 1e-9 && w*pc.tau.hi < 8192 {
		return pc.turnOffset(m, q)
	}
	return off
}

// Near DC, atan(y) and the delay phase cancel to first order. Evaluate
// y−τω from the exact polynomial difference before rounding either term.
func (pc *delayedPhase) lowOffset(m *big.Int, q int, w, y float64) float64 {
	fc, ec, sc := pc.dc.mantAt(m, q, &pc.lp.sc)
	var delta float64
	if sc != 0 {
		fr, er, sr := pc.re.mantAt(m, q, &pc.lp.sc)
		fw, ew := math.Frexp(w)
		delta = math.Ldexp(fw*fc/fr, ew+ec-er+q*(len(pc.re)-len(pc.dc))-pc.kt)
		if sc != sr {
			delta = -delta
		}
	}
	// |y| ≤ 1/32, so the discarded y^15/15 is below 2^-63 of y³.
	var p float64
	for k := 13; k >= 3; k -= 2 {
		p = 1/float64(k) - y*y*p
	}
	return (delta - y*y*y*p) * (180 / math.Pi)
}

func (pc *delayedPhase) crossing(a, b phasePoint, fa, fb float64) (w, gm float64, ok bool) {
	for fb != 0 && math.Float64bits(b.w)-math.Float64bits(a.w) > 1 {
		mid := phasePoint{w: math.Float64frombits((math.Float64bits(a.w) + math.Float64bits(b.w)) / 2)}
		if a.w == 0 {
			mid.w = b.w / 2
		}
		fm := pc.at(mid)
		if math.IsNaN(fm) {
			return 0, 0, false
		}
		if math.Signbit(fm) == math.Signbit(fa) && fm != 0 {
			a, fa = mid, fm
		} else {
			b, fb = mid, fm
		}
	}
	if fb == 0 {
		gm = pc.lp.gainMarginAt(pc.coordinates(b))
		return b.w, gm, !math.IsNaN(gm)
	}
	if a.w == 0 {
		return 0, 0, false
	}

	// Even coincident float frequencies can straddle a peak. Keep
	// bisecting X until the gain margin settles.
	x, l := pc.coordinates(a)
	y, h := pc.coordinates(b)
	q := max(l, h)
	lo := new(big.Int).Lsh(x, uint(q-l))
	hi := new(big.Int).Lsh(y, uint(q-h))
	mid := new(big.Int)
	gl, gh := pc.lp.gainMarginAt(lo, q), pc.lp.gainMarginAt(hi, q)
	for range 4096 {
		if math.Abs(gl-gh) <= 1e-11 && min(math.Abs(fa), math.Abs(fb)) <= 1e-8 {
			if math.Abs(fa) < math.Abs(fb) {
				return a.w, gl, true
			}
			return b.w, gh, true
		}
		mid.Add(lo, hi)
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		w = pc.cc.omegaOf(mid, q)
		fm := pc.offset(mid, q, w)
		gm = pc.lp.gainMarginAt(mid, q)
		if math.IsNaN(fm) || math.IsNaN(gm) {
			return 0, 0, false
		}
		if fm == 0 {
			return w, gm, true
		}
		if math.Signbit(fm) == math.Signbit(fa) {
			lo, mid = mid, lo
			a.w, fa, gl = w, fm, gm
		} else {
			hi, mid = mid, hi
			b.w, fb, gh = w, fm, gm
		}
	}
	return 0, 0, false
}
func (pc *delayedPhase) search(top float64, res *AllMarginResult) bool {
	if !isFinite(pc.tau.hi) || !isFinite(pc.tau.lo) || !(pc.tau.hi > 0 && top > 0) {
		return false
	}
	breaks, ok := pc.breaks()
	if len(res.GainCrossFreqs) > 0 {
		cc, _ := pc.lp.crossingCounter(1)
		roots, found := pc.roots(cc.p)
		if found && len(roots) == len(res.GainCrossFreqs) {
			phases := make([]float64, len(roots))
			for i, a := range roots {
				phases[i] = pc.at(a)
				if !isFinite(phases[i]) {
					found = false
					break
				}
				if i > 0 && a.w == roots[i-1].w {
					ok = false
				}
			}
			if found {
				res.PhaseMargins = phases
				for i, a := range roots {
					res.GainCrossFreqs[i] = a.w
				}
			}
		} else {
			found = false
		}
		ok = ok && found
	}
	step := (math.Pi / 8) / pc.tau.hi
	limit := step * marginMaxDelayPoints
	end := min(top, limit)
	if math.IsInf(end, 1) {
		return false
	}
	cuts := breaks[:0]
	for _, a := range breaks {
		if a.w > 0 && a.w < top {
			cuts = append(cuts, a)
		}
	}
	for i := 1; i < marginMaxDelayPoints; i++ {
		w := float64(i) * step
		if w >= end {
			break
		}
		cuts = append(cuts, phasePoint{w: w})
	}
	cuts = append(cuts, phasePoint{w: end})
	if top > limit {
		ok = false
		// Keep estimates on both sides of unity gain when a full sweep would
		// exceed the delay budget. Sixteen steps span one turn of the delay.
		for _, wc := range res.GainCrossFreqs {
			if !(wc > 0 && wc+step > wc) {
				continue
			}
			for i := -17; i <= 17; i++ {
				w := wc + float64(i)*step
				if w > end && w <= top {
					cuts = append(cuts, phasePoint{w: w})
				}
			}
		}
	}
	slices.SortFunc(cuts, pc.compare)
	a, fa := phasePoint{}, pc.origin()
	for _, b := range cuts {
		if pc.compare(a, b) == 0 {
			continue
		}
		fb := pc.at(b)
		if b.w-a.w <= 2*step && !math.IsNaN(fa) && !math.IsNaN(fb) && fa != 0 && (fb == 0 || math.Signbit(fa) != math.Signbit(fb)) && math.Abs(fa-fb) < 180 {
			w, gm, settled := pc.crossing(a, b, fa, fb)
			if settled {
				if n := len(res.PhaseCrossFreqs); n > 0 && w <= res.PhaseCrossFreqs[n-1] {
					ok = false
				}
				res.PhaseCrossFreqs = append(res.PhaseCrossFreqs, w)
				res.GainMargins = append(res.GainMargins, gm)
			} else {
				ok = false
			}
		}
		a, fa = b, fb
	}
	return ok
}

// Near a phase reversal, rounding either the rational phase or τω can
// change which side of −π the loop reaches. Keep the low parts of both
// and form the imaginary part of the rotated response before rounding.
func (pc *delayedPhase) turnOffset(m *big.Int, q int) float64 {
	var x, r, y big.Float
	x.SetPrec(144).SetInt(m)
	x.SetMantExp(&x, -q).Sqrt(&x)
	r.SetPrec(144).SetInt(pc.re.scaledValue(m, q, &pc.lp.sc))
	y.SetPrec(144).SetInt(pc.im.scaledValue(m, q, &pc.lp.sc))
	y.Mul(&y, &x).SetMantExp(&y, q*(len(pc.re)-len(pc.im)))
	scale := r.MantExp(nil)
	if r.Sign() == 0 || y.MantExp(nil) > scale {
		scale = y.MantExp(nil)
	}
	split := func(v *big.Float, k int) dd {
		v.SetMantExp(v, k)
		hi, _ := v.Float64()
		var h big.Float
		lo, _ := v.Sub(v, h.SetFloat64(hi)).Float64()
		return dd{hi, lo}
	}
	v := ddComplex{split(&r, -scale), split(&y, -scale)}
	var t, u big.Float
	t.SetPrec(144).SetFloat64(pc.tau.hi)
	t.Add(&t, u.SetFloat64(pc.tau.lo))
	x.Mul(&x, &t)
	z := split(&x, -pc.lp.k)
	// Scale to |z| ≤ 1/32. The first omitted cosine term is then
	// below 2^-140. Recover the rotation by repeated squaring.
	_, e := math.Frexp(z.hi)
	n := max(e+5, 0)
	z = z.ldexp(-n)
	z2 := z.mul(z).neg()
	c, s := dd{hi: 1}, z
	term := c
	for i := 2; i <= 16; i += 2 {
		term = term.mul(z2).div(dd{hi: float64(i * (i - 1))})
		c = c.add(term)
		s = s.add(term.mul(z).div(dd{hi: float64(i + 1)}))
	}
	rot := ddComplex{c, s.neg()}
	for range n {
		rot = rot.mul(rot)
	}
	f := v.mul(rot)
	return math.Atan(f.im.hi/f.re.hi) * (180 / math.Pi)
}
