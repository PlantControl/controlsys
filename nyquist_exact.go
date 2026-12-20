package controlsys

import (
	"math"
	"math/big"
	"slices"
)

// exactNyquistZeros counts unstable finite closed-loop poles of a small
// delay-free descriptor with exactly singular E. A zero Routh pivot leaves
// the verdict to the contour, including any actual boundary singularity.
func exactNyquistZeros(sys *System) (int, bool) {
	n, _, _ := sys.Dims()
	N := n + 2
	if N > exactPencilMaxStates+1 || sys.HasDelay() || sys.LFT != nil || !exactDetIsZero(sys.E.RawMatrix()) {
		return 0, false
	}
	cl, err := closedLoopPencil(sys)
	if err != nil {
		return 0, false
	}
	l, m, ok := integerPencil(cl.E.RawMatrix().Data, cl.A.RawMatrix().Data)
	if !ok || !exactPencilWithinBudget(l, m, N) {
		return 0, false
	}
	p := exactDetPoly(l, m, N, n)
	if len(p) == 0 {
		return 0, false
	}
	if sys.IsDiscrete() {
		q := make(ipoly, len(p))
		for i, c := range p {
			q[i] = c.Num()
		}
		q = ipolyBilinear(q, len(q)-1)
		if len(q) != len(p) { // z = −1 maps to infinity.
			return 0, false
		}
		for i, c := range q {
			p[i].SetInt(c)
		}
	}

	return nyquistRouth(p)
}

func nyquistRouth(p []*big.Rat) (int, bool) {
	// Interleave two consecutive Routh rows in the ascending coefficients.
	// Each elimination overwrites the older row and drops its first entry.
	var ratio, term big.Rat
	count := 0
	for i := len(p) - 1; i > 0; i-- {
		if p[i-1].Sign() == 0 {
			return 0, false
		}
		ratio.Quo(p[i], p[i-1])
		if ratio.Sign() < 0 {
			count++
		}
		for j := i - 2; j > 0; j -= 2 {
			p[j].Sub(p[j], term.Mul(&ratio, p[j-1]))
		}
	}
	return count, true
}

func nyquistClosedPoly(lp *loopPolys) ipoly {
	one := big.NewInt(1)
	return ipolyAxpy(one, lp.numZ, one, lp.denZ)
}

func nyquistStrictMatch(sys *System, p, z int) bool {
	lp := loopPolysOf(sys)
	if lp == nil {
		return false
	}
	if count, ok := nyquistStrictCount(lp.denZ, false); !ok || count != p {
		return false
	}
	closed := nyquistClosedPoly(lp)
	if len(closed) != len(lp.denZ) {
		return false
	}
	count, ok := nyquistStrictCount(closed, false)
	return ok && count == z
}

// A contour that clears the indentations can still leave a first-order
// error disk crossing one of them. For small explicit loops recount
// on the stored coefficients, including states hidden from the transfer.
func nyquistExplicitProof(sys *System, poles []complex128, bd nyquistBoundary, p, estimate int, verify bool) (openCount, z int, clear, ok bool) {
	limit := 10
	if sys.IsDiscrete() && len(bd.clusters) == 0 {
		limit = exactDetMaxOrder
	}
	if n := sys.n(); n == 0 || n > limit || sys.IsDescriptor() || sys.HasDelay() || sys.LFT != nil {
		return p, 0, false, false
	}
	lp := loopPolysOf(sys)
	if lp == nil {
		return p, 0, false, false
	}
	closed := nyquistClosedPoly(lp)
	discrete := sys.IsDiscrete()
	z, ok = nyquistStrictCount(closed, discrete)
	if !ok || !verify {
		return p, z, false, ok
	}
	// A strict open-loop count agrees with the band rule when no
	// unstable pole lies within even the largest possible band.
	open := lp.denZ
	strict, resolved := nyquistStrictCount(open, discrete)
	if !resolved {
		return p, z, false, true
	}
	if discrete && len(bd.clusters) == 0 {
		if strict == 0 || nyquistBeyond(open, true, rootBoundBits(open)-16, strict) {
			// The walk measures Z-P. A hidden mode can move both
			// estimates by one without changing that winding.
			return strict, z, z-strict == estimate-p, true
		}
		return p, z, false, true
	}
	if strict != p || z != estimate {
		return p, z, false, true
	}
	if p == 0 && z == 0 {
		return p, z, true, true
	}
	var radius float64
	for i := range bd.clusters {
		r, _ := bd.indentRadius(i, poles)
		radius = max(radius, r)
	}
	if !(radius > 0) || !isFinite(radius) {
		return p, z, false, true
	}
	// t = 2^k s for a continuous loop. An upper bound on the
	// displacement of the contour is one power of two above the radius.
	e := math.Ilogb(radius) + 1
	unit := 0
	if !discrete {
		unit = lp.k
		e += unit
	}
	if p > 0 {
		band := max(rootBoundBits(open), unit) - 16
		if !nyquistBeyond(open, discrete, max(e, band), p) {
			return p, z, false, true
		}
	}
	return p, z, z == 0 || nyquistBeyond(closed, discrete, e, z), true
}

// The response may round to −1 between roots on opposite sides of
// the axis. A pair of exact counts outside ±2⁻⁶⁴ proves that the strip
// is empty even when a symmetric polynomial gives a zero Routh pivot.
func nyquistSeparatedCount(sys *System) (int, bool) {
	if n := sys.n(); n < 1 || n > exactDetMaxOrder || sys.IsDescriptor() || sys.HasDelay() || sys.LFT != nil {
		return 0, false
	}
	lp := loopPolysOf(sys)
	if lp == nil {
		return 0, false
	}
	q := nyquistClosedPoly(lp)
	if len(q) < 2 || len(q) != len(lp.denZ) {
		return 0, false
	}
	d := len(q) - 1
	if sys.IsDiscrete() {
		q = ipolyBilinear(q, d)
		if len(q) != d+1 {
			return 0, false
		}
	}
	if q[0].Sign() == 0 {
		return 0, false
	}
	if z, ok := nyquistStrictCount(q, false); ok {
		return z, true
	}
	q = q.clone()
	for i, c := range q {
		c.Lsh(c, uint(64*(d-i)))
	}
	pos, ok := nyquistStrictCount(taylorShift1(q), false)
	if !ok {
		return 0, false
	}
	for i := 1; i <= d; i += 2 {
		q[i].Neg(q[i])
	}
	neg, ok := nyquistStrictCount(taylorShift1(q), false)
	return pos, ok && pos+neg == d
}

func nyquistStrictCount(p ipoly, discrete bool) (int, bool) {
	if len(p) == 0 {
		return 0, false
	}
	if discrete {
		// Use the actual degree. At D = −1 the closed loop can lose degree.
		q := ipolyBilinear(p, len(p)-1)
		if len(q) != len(p) {
			return 0, false
		}
		p = q
	}
	row := make([]*big.Rat, len(p))
	for i, c := range p {
		row[i] = new(big.Rat).SetInt(c)
	}
	return nyquistRouth(row)
}

// nyquistBeyond checks that all count unstable roots are farther
// than 2^e from the boundary. Translate the imaginary axis to the
// right, or dilate the unit circle, and require the same strict count.
func nyquistBeyond(p ipoly, discrete bool, e, count int) bool {
	d := len(p) - 1
	q := p.clone()
	if discrete {
		den := new(big.Int).Lsh(big.NewInt(1), uint(max(0, -e)))
		num := new(big.Int).Lsh(big.NewInt(1), uint(max(0, e)))
		num.Add(num, den)
		k := big.NewInt(1)
		for i, c := range q {
			c.Mul(c, k)
			c.Lsh(c, uint(max(0, -e)*(d-i)))
			k.Mul(k, num)
		}
	} else {
		for i, c := range q {
			c.Lsh(c, uint(max(0, -e)*d+e*i))
		}
		q = taylorShift1(q)
	}
	got, ok := nyquistStrictCount(q, discrete)
	return ok && got == count
}

// Parallel channels with the same delay also factor into one transport
// and a rational loop when H11 and H22 vanish. Keep each channel as an
// algebraic state to avoid rounding a sum of products before finding peaks.
func nyquistGainPlant(sys *System) *System {
	if plant, gain := nyquistTransportDelay(sys); gain != 0 {
		return plant
	}
	l := sys.LFT
	n := sys.n()
	if l == nil || n == 0 || n+len(l.Tau) > marginCountMaxOrder || !allZeroDense(sys.D) || !allZeroDense(l.D22) ||
		!(allZeroDense(sys.B) || allZeroDense(sys.C)) || !(allZeroDense(l.B2) || allZeroDense(l.C2)) {
		return nil
	}
	for _, d := range l.Tau {
		if d != l.Tau[0] {
			return nil
		}
	}
	plant, k := lftClosedPencil(sys)
	if k == 0 {
		return nil
	}
	if sys.IsContinuous() {
		setBlockOrIdentity(plant.E, 0, sys.E, n)
	}
	plant.Dt = sys.Dt
	for i := n; i < n+k; i++ {
		plant.A.Set(i, i, -1)
		plant.E.Set(i, i, 0)
	}
	return plant
}

// A single transport delay preserves |G|. Its phase can turn many times
// between samples below unit gain, hiding a narrow peak of |G| above one.
// Seed the extrema of |G|² = N(X)/D(X) from N′D−ND′, with X = (2^k ω)²
// or tan²(θ/2). A constant gain in the delay channel does not move them.
func nyquistGainExtrema(sys *System) []float64 {
	plant := nyquistGainPlant(sys)
	if plant == nil || plant.n() == 0 {
		return nil
	}
	lp := exactLoopPolys(plant, true)
	if lp == nil {
		return nil
	}
	n, d := lp.num2, lp.den2
	p := ipolyAxpy(big.NewInt(1), ipolyMul(ipolyDeriv(n), d), big.NewInt(-1), ipolyMul(n, ipolyDeriv(d)))
	if len(p) < 2 {
		return nil
	}
	cc := crossingCounter{p: p, k: lp.k}
	top := math.Inf(1)
	if sys.IsDiscrete() {
		cc.dt, top = 1, math.Pi
	}
	seeds, _ := cc.crossings(top, false)
	return seeds
}

// nyquistExactPoint evaluates the original discrete pencil at z = −p/q.
// Homogeneous Horner keeps the half-angle point exact. Both polynomials
// use the denominator's degree, even for a strictly proper transfer.
func nyquistExactPoint(lp *loopPolys, pt frequencyPoint) (complex128, bool) {
	if lp == nil || len(lp.denZ) == 0 {
		return 0, false
	}
	k := floatScale([]float64{real(pt.p), imag(pt.p), real(pt.q), imag(pt.q)})
	pr, pi := scaledInt(real(pt.p), k), scaledInt(imag(pt.p), k)
	qr, qi := scaledInt(-real(pt.q), k), scaledInt(-imag(pt.q), k)
	type pair struct{ r, i big.Int }
	var num, den, power pair
	var r, i, t big.Int
	step := func(z *pair, a, b, c *big.Int) {
		r.Sub(r.Mul(&z.r, a), t.Mul(&z.i, b))
		i.Add(i.Mul(&z.i, a), t.Mul(&z.r, b))
		if c != nil && c.Sign() != 0 {
			r.Add(&r, t.Mul(c, &power.r))
			i.Add(&i, t.Mul(c, &power.i))
		}
		z.r.Set(&r)
		z.i.Set(&i)
	}
	power.r.SetInt64(1)
	for j, coeff := range slices.Backward(lp.denZ) {
		if j < len(lp.numZ) {
			step(&num, pr, pi, lp.numZ[j])
		}
		step(&den, pr, pi, coeff)
		if j > 0 {
			step(&power, qr, qi, nil)
		}
	}
	var norm big.Int
	norm.Add(r.Mul(&den.r, &den.r), t.Mul(&den.i, &den.i))
	if norm.Sign() == 0 {
		return 0, false
	}
	r.Add(r.Mul(&num.r, &den.r), t.Mul(&num.i, &den.i))
	i.Sub(i.Mul(&num.i, &den.r), t.Mul(&num.r, &den.i))
	g := complex(dyadicQuoFloat64(&r, &norm, 0, 0), dyadicQuoFloat64(&i, &norm, 0, 0))
	return g, finiteComplex(g)
}
