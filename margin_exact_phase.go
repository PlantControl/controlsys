package controlsys

import (
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"slices"
)

// phaseCounter holds the stored loop's exact phase polynomials in X, as
// crossingCounter: Im(N·conj D) = x·Q(X) and R(X) = Re(N·conj D), with the
// factors Q shares with |D|² (boundary poles) and |N|² (boundary zeros)
// removed: L is infinite or 0 there, no crossing. The phase crossings
// below Nyquist are the positive roots of Q of odd multiplicity where
// R < 0; Q ≡ 0 is L real on the whole boundary, with no isolated crossing.
type phaseCounter struct {
	cc crossingCounter // p = Q
	re ipoly
	// im is Im(N·conj D)/x before the factors are removed; s is the
	// squarefree part of Q and roots its isolating intervals of the
	// crossings, set by crossings.
	im, s ipoly
	roots []rootInterval
	// gain1 is |N|² − |D|², set by phaseMargin.
	gain1 ipoly
	lp    *loopPolys
}

func (lp *loopPolys) phaseCounter() *phaseCounter {
	nr, ni := ipolySplit(lp.num)
	dr, di := ipolySplit(lp.den)
	one, mone := big.NewInt(1), big.NewInt(-1)
	im := ipolyAxpy(one, ipolyMul(ni, dr), mone, ipolyMul(nr, di))
	re := ipolyAxpy(one, ipolyMul(nr, dr), one, ipolyShift(ipolyMul(ni, di)))
	q := im
	for len(q) > 0 && q[0].Sign() == 0 {
		q = q[1:]
	}
	for _, b := range []ipoly{lp.den2, lp.num2} {
		for len(q) > 1 && len(b) > 1 && !coprimeModPrime(q, b) {
			g := ipolyGCD(q, b)
			if len(g) <= 1 {
				break
			}
			q = ipolyExactQuo(q, g)
		}
	}
	return &phaseCounter{cc: crossingCounter{p: q, k: lp.k, dt: lp.dt}, re: re, im: im, lp: lp}
}

// errPhaseUnresolved marks phase crossings the exact polynomial does not
// resolve in float64: the isolation or the side test does not converge, or
// a crossing is not a positive finite float.
var errPhaseUnresolved = fmt.Errorf("phase crossings: exact crossings not resolved in float64: %w", ErrAccuracyUnverified)

// crossings returns the phase crossings in (0, wTop), ascending, each the
// float ω its root rounds to (roundRoot). A discrete root rounding
// to the Nyquist frequency or higher is reported there.
// ok is false where they are not resolved.
func (pc *phaseCounter) crossings(wTop float64) ([]float64, bool) {
	pc.roots = pc.roots[:0]
	q := pc.cc.p
	if len(q) <= 1 {
		return nil, true
	}
	S := q
	if signVariations(q) == 0 {
		return nil, true
	}
	if !squarefreeModPrime(q) {
		if g := ipolyGCD(q, ipolyDeriv(q)); len(g) > 1 {
			S = ipolyExactQuo(q, g)
		}
	}
	pc.s = S
	roots, ok := isolatePositive(S)
	if !ok {
		return nil, false
	}
	slices.SortFunc(roots, func(a, b rootInterval) int {
		return new(big.Rat).SetFrac(a.lo, new(big.Int).Lsh(big.NewInt(1), uint(a.q))).Cmp(new(big.Rat).SetFrac(b.lo, new(big.Int).Lsh(big.NewInt(1), uint(b.q))))
	})
	var ws []float64
	for _, r := range roots {
		r, side, ok := pc.side(S, r)
		if !ok {
			return nil, false
		}
		if side >= 0 {
			continue
		}
		if r.exact {
			if !pc.cc.oddMultiplicityAt(r.lo, r.q) {
				continue
			}
		} else if q.signAtScratch(r.lo, r.q, &pc.cc.s) == q.signAtScratch(r.hi, r.q, &pc.cc.s) {
			continue
		}
		w, ok := pc.cc.roundRoot(S, r)
		if !ok || w == 0 || math.IsInf(w, 0) || len(ws) > 0 && w < ws[len(ws)-1] {
			return nil, false
		}
		if pc.cc.dt > 0 {
			w = min(w, wTop)
		} else if !(w < wTop) {
			continue
		}
		ws = append(ws, w)
		pc.roots = append(pc.roots, r)
	}
	return ws, true
}

// roundRoot is the float ω of the single root of the squarefree S in r:
// r is bisected until omegaOf rounds both ends to one float.
func (cc *crossingCounter) roundRoot(S ipoly, r rootInterval) (float64, bool) {
	if r.exact {
		return cc.omegaOf(r.lo, r.q), true
	}
	lo, hi, q := new(big.Int).Set(r.lo), new(big.Int).Set(r.hi), r.q
	sl := S.signAtScratch(lo, q, &cc.s)
	wl, wh := cc.omegaOf(lo, q), cc.omegaOf(hi, q)
	m := new(big.Int)
	for range 4096 {
		if wl == wh {
			return wl, true
		}
		m.Add(lo, hi)
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		switch sm := S.signAtScratch(m, q, &cc.s); {
		case sm == 0:
			return cc.omegaOf(m, q), true
		case sm == sl:
			lo, m = m, lo
			wl = cc.omegaOf(lo, q)
		default:
			hi, m = m, hi
			wh = cc.omegaOf(hi, q)
		}
	}
	return 0, false
}

// side is the sign of R at the root r of the squarefree S, on an interval
// bisected from r until Descartes' rule proves R root-free on it; r comes
// back narrowed. R vanishes at no root of Q, its common roots with Q, where
// N or D vanish, being removed.
func (pc *phaseCounter) side(S ipoly, r rootInterval) (rootInterval, int, bool) {
	if len(pc.re) == 0 {
		return r, 0, true
	}
	if r.exact {
		s := pc.re.signAtScratch(r.lo, r.q, &pc.cc.s)
		return r, s, s != 0
	}
	lo, hi, q, exact, ok := interior(S, r)
	if !ok {
		return r, 0, false
	}
	if exact {
		s := pc.re.signAtScratch(lo, q, &pc.cc.s)
		return rootInterval{lo: lo, q: q, exact: true}, s, s != 0
	}
	sl := S.signAtScratch(lo, q, &pc.cc.s)
	m := new(big.Int)
	for range 4096 {
		if descartesIn(pc.re, lo, q, hi, q) == 0 {
			m.Add(lo, hi)
			s := pc.re.signAtScratch(m, q+1, &pc.cc.s)
			return rootInterval{lo: lo, hi: hi, q: q}, s, s != 0
		}
		m.Add(lo, hi)
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		switch sm := S.signAtScratch(m, q, &pc.cc.s); {
		case sm == 0:
			x := rootInterval{lo: m, q: q, exact: true}
			s := pc.re.signAtScratch(m, q, &pc.cc.s)
			return x, s, s != 0
		case sm == sl:
			lo, m = m, lo
		default:
			hi, m = m, hi
		}
	}
	return r, 0, false
}

// interior narrows the isolating interval r of the single root of the
// squarefree S until S vanishes at neither end; exact where a midpoint is
// the root.
func interior(S ipoly, r rootInterval) (lo, hi *big.Int, q int, exact, ok bool) {
	var sc signScratch
	lo, hi, q = new(big.Int).Set(r.lo), new(big.Int).Set(r.hi), r.q
	m := new(big.Int)
	for range 4096 {
		sl, sh := S.signAtScratch(lo, q, &sc), S.signAtScratch(hi, q, &sc)
		if sl != 0 && sh != 0 {
			return lo, hi, q, false, true
		}
		m.Add(lo, hi)
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		sm := S.signAtScratch(m, q, &sc)
		switch {
		case sm == 0:
			return m, nil, q, true, true
		case sl == 0 && sh != 0:
			if sm != sh {
				lo, m = m, lo
			} else {
				hi, m = m, hi
			}
		case sh == 0 && sl != 0:
			if sm != sl {
				hi, m = m, hi
			} else {
				lo, m = m, lo
			}
		case descartesIn(S, lo, q, m, q) == 1:
			hi, m = m, hi
		case descartesIn(S, m, q, hi, q) == 1:
			lo, m = m, lo
		default:
			return nil, nil, 0, false, false
		}
	}
	return nil, nil, 0, false, false
}

// exactPhaseCounter is the phaseCounter of the stored loop, its discrete
// delays absorbed, formed once; nil outside the exact scope (SISO loops
// without continuous delays whose structural core, or descriptor
// realization under descriptorExact, is of order up to
// marginCountMaxOrder).
func (r *rationalLoop) exactPhaseCounter() *phaseCounter {
	if r.phaseDone {
		return r.phase
	}
	r.phaseDone = true
	if r.delayed {
		return nil
	}
	var lp *loopPolys
	if sys := r.eval.sys; !sys.HasDelay() {
		lp = r.corePolys()
	} else if r.discrete() && r.absorbed != nil && !r.absorbed.HasDelay() {
		lp = exactLoopPolys(r.absorbed, r.descriptorExact)
	}
	if lp == nil {
		return nil
	}
	r.phase = lp.phaseCounter()
	return r.phase
}

// corePolys is the loopPolys of exactCore, formed once; nil outside its
// scope. Under descriptorExact a descriptor loop is in it, whole.
func (r *rationalLoop) corePolys() *loopPolys {
	if !r.polysDone {
		r.polysDone = true
		if sys := r.exactCore(); sys != nil {
			r.gainPolys = loopPolysOf(sys)
		} else if r.descriptorExact {
			r.gainPolys = exactLoopPolys(r.eval.sys, true)
		}
	}
	return r.gainPolys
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

// exactPhaseCrossings returns the phase crossings below Nyquist on the
// exact polynomial; ok is false outside its scope.
func (r *rationalLoop) exactPhaseCrossings() (ws []float64, ok bool, err error) {
	pc := r.exactPhaseCounter()
	if pc == nil {
		return nil, false, nil
	}
	wTop := math.Inf(1)
	if r.discrete() {
		wTop = r.nyquist()
	}
	ws, resolved := pc.crossings(wTop)
	if !resolved {
		return nil, true, errPhaseUnresolved
	}
	return ws, true, nil
}

// mantAt is p(m/2^q)·2^(q·deg p), exact, as its sign and |·| = f·2^e
// (mantExp).
func (p ipoly) mantAt(m *big.Int, q int, s *signScratch) (f float64, e, sign int) {
	v := p.scaledValue(m, q, s)
	f, e = mantExp(v)
	return f, e, v.Sign()
}

// mantExp is |x| = m·2^e, m in [0.5, 1), from its leading 64 bits
// truncated and rounded to float64; 0 for x = 0.
func mantExp(x *big.Int) (m float64, e int) {
	n := x.BitLen()
	if n == 0 {
		return 0, 0
	}
	w := x.Bits()
	var top uint64
	for i := len(w) - 1; i >= 0 && n-64 < (i+1)*bits.UintSize; i-- {
		sh := i*bits.UintSize - (n - 64)
		if sh >= 0 {
			top |= uint64(w[i]) << uint(sh)
		} else {
			top |= uint64(w[i]) >> uint(-sh)
		}
	}
	return math.Ldexp(float64(top), -64), n
}

// xBracket is the X bracket (lo, hi)/2^q of the float ω bracket [a, b].
func (cc *crossingCounter) xBracket(a, b float64) (lo, hi *big.Int, q int) {
	lo, ql := cc.point(a)
	hi, qh := cc.point(b)
	q = max(ql, qh)
	lo.Lsh(lo, uint(q-ql))
	hi.Lsh(hi, uint(q-qh))
	return lo, hi, q
}

// settle bisects the single root of p in (lo, hi)/2^q, which Descartes'
// rule must prove, until val, at both ends of the bracket, rounds to one
// float64: the margin at the root then does too, to the rounding of val.
// ok is false where the bracket holds no single root or the bisection
// does not settle within the cost cap.
func settle(p ipoly, lo, hi *big.Int, q int, val func(*big.Int, int) float64) (float64, bool) {
	sl, sh := p.signAt(lo, q), p.signAt(hi, q)
	switch {
	case lo.Cmp(hi) >= 0:
		return 0, false
	case sh == 0:
		v := val(hi, q)
		return v, !math.IsNaN(v) && descartesIn(p, lo, q, hi, q) == 0
	case sl == 0 || sl == sh || descartesIn(p, lo, q, hi, q) != 1:
		return 0, false
	}
	lo, hi, m := new(big.Int).Set(lo), new(big.Int).Set(hi), new(big.Int)
	vl, vh := val(lo, q), val(hi, q)
	var sc signScratch
	for range 4096 {
		if vl == vh {
			return vl, true
		}
		lo.Lsh(lo, 1)
		hi.Lsh(hi, 1)
		q++
		m.Add(lo, hi)
		m.Rsh(m, 1)
		switch sm := p.signAtScratch(m, q, &sc); {
		case sm == 0:
			v := val(m, q)
			return v, !math.IsNaN(v)
		case sm == sl:
			lo, m = m, lo
			vl = val(lo, q)
		default:
			hi, m = m, hi
			vh = val(hi, q)
		}
	}
	return 0, false
}

// gainMarginAt is −20·log10|L| at X = m/2^q.
func (lp *loopPolys) gainMarginAt(m *big.Int, q int) float64 {
	ma, ea, sa := lp.num2.mantAt(m, q, &lp.sc)
	mb, eb, sb := lp.den2.mantAt(m, q, &lp.sc)
	if sa == 0 || sb == 0 {
		return math.NaN()
	}
	return -10 * log10Scaled(ma/mb, ea-eb+q*(len(lp.den2)-len(lp.num2)))
}

// log10Scaled is log10(m·2^e), m > 0, without cancelling log10 m against
// e·log10 2 where m·2^e is a normal float64.
func log10Scaled(m float64, e int) float64 {
	fm, fe := math.Frexp(m)
	e += fe
	if e > -1021 && e < 1024 {
		return math.Log10(math.Ldexp(fm, e))
	}
	return math.Log10(fm) + float64(e)*math.Log10(2)
}

// errGainBeyondFloat marks a continuous loop whose |L| = 1 may hold
// beyond the largest float64 ω.
var errGainBeyondFloat = fmt.Errorf("gain crossing beyond float64 range: %w", ErrAccuracyUnverified)

// gainBeyondFloat reports whether the stored continuous loop may cross
// |L| = 1 above math.MaxFloat64, where no crossing can be reported: a root
// of odd multiplicity of the exact gain polynomial there, or one not
// isolated from it.
func (r *rationalLoop) gainBeyondFloat() bool {
	if r.discrete() || r.delayed {
		return false
	}
	lp := r.corePolys()
	if lp == nil {
		return false
	}
	var cc *crossingCounter
	ok := false
	if r.gamma == 1 {
		cc, ok = r.crossingCounter()
	} else {
		cc, ok = lp.crossingCounter(1)
	}
	if !ok || len(cc.p) == 0 {
		return false
	}
	n, q := cc.point(math.MaxFloat64)
	lead, top := cc.p[len(cc.p)-1].BitLen(), 0
	for _, c := range cc.p[:len(cc.p)-1] {
		top = max(top, c.BitLen())
	}
	if max(top-lead+1, 0)+1 <= n.BitLen()-1-q {
		// Cauchy: every root has |X| < 1 + max|c_i/c_n| < 1 + 2^(top−lead+1).
		return false
	}
	if descartesIn(cc.p, n, q, nil, 0) == 0 {
		return false
	}
	S := cc.p
	if !squarefreeModPrime(S) {
		if g := ipolyGCD(S, ipolyDeriv(S)); len(g) > 1 {
			S = ipolyExactQuo(S, g)
		}
	}
	roots, ok := isolatePositive(S)
	if !ok {
		return true
	}
	for _, r := range roots {
		if r.exact {
			if cmpScaled(r.lo, r.q, n, q) > 0 && cc.oddMultiplicityAt(r.lo, r.q) {
				return true
			}
			continue
		}
		if cmpScaled(r.hi, r.q, n, q) <= 0 || cc.p.signAt(r.lo, r.q) == cc.p.signAt(r.hi, r.q) {
			continue
		}
		if cmpScaled(r.lo, r.q, n, q) >= 0 || S.signAt(n, q) == 0 || S.signAt(n, q) == S.signAt(r.lo, r.q) {
			return true
		}
	}
	return false
}

// cmpScaled compares a/2^qa with b/2^qb.
func cmpScaled(a *big.Int, qa int, b *big.Int, qb int) int {
	x, y := new(big.Int).Set(a), new(big.Int).Set(b)
	if qa < qb {
		x.Lsh(x, uint(qb-qa))
	} else {
		y.Lsh(y, uint(qa-qb))
	}
	return x.Cmp(y)
}

// rootGainMargin is the gain margin at the i-th phase crossing of
// crossings.
func (pc *phaseCounter) rootGainMargin(i int) (float64, bool) {
	r := pc.roots[i]
	if r.exact {
		v := pc.lp.gainMarginAt(r.lo, r.q)
		return v, !math.IsNaN(v)
	}
	return settle(pc.s, r.lo, r.hi, r.q, pc.lp.gainMarginAt)
}

// gainMargin is the gain margin at a phase crossing w whose root lies in
// (pred(w), w].
func (pc *phaseCounter) gainMargin(w float64) (float64, bool) {
	lo, hi, q := pc.cc.xBracket(math.Nextafter(w, 0), w)
	return settle(pc.s, lo, hi, q, pc.lp.gainMarginAt)
}

// phaseMarginAt is 180° + arg L at X = m/2^q, in (−180°, 180°]:
// arg(R(X) + j·√X·Q(X)), Q unreduced, its scaled values carried as
// float64 mantissas and integer exponents.
func (pc *phaseCounter) phaseMarginAt(m *big.Int, q int) float64 {
	p := pc.vectorAt(m, q)
	ang := math.Atan2(imag(p), real(p))
	pm := 180 + ang*180/math.Pi
	if pm > 180 {
		pm -= 360
	}
	return pm
}

func (pc *phaseCounter) vectorAt(m *big.Int, q int) complex128 {
	my, ey, sy := pc.im.mantAt(m, q, &pc.lp.sc)
	mx, ex, sx := pc.re.mantAt(m, q, &pc.lp.sc)
	if sx == 0 && sy == 0 {
		return complex(math.NaN(), math.NaN())
	}
	switch {
	case sy == 0:
		return complex(float64(sx), 0)
	case sx == 0:
		return complex(0, float64(sy))
	default:
		mX, eX := mantExp(m)
		eX -= q
		if eX%2 != 0 {
			mX, eX = 2*mX, eX-1
		}
		e := eX/2 + ey + q*(len(pc.re)-len(pc.im)) - ex
		vy, vx := math.Sqrt(mX)*my, mx
		if e > 0 {
			vx = math.Ldexp(vx, -e)
		} else {
			vy = math.Ldexp(vy, e)
		}
		return complex(float64(sx)*vx, float64(sy)*vy)
	}
}

// nyquistCrossing is −20·log10|L(−1)| of the stored loop, its (z+1)
// factors common to N and D cancelled; ok is false where L(−1) is not
// finite, nonzero and negative, or L is real on the whole boundary.
func (pc *phaseCounter) nyquistCrossing() (gm float64, ok bool) {
	if len(pc.im) == 0 {
		return 0, false
	}
	num, den := pc.lp.numZ, pc.lp.denZ
	for {
		nm, dm := atMinusOne(num), atMinusOne(den)
		if nm.Sign() != 0 || dm.Sign() != 0 {
			if nm.Sign()*dm.Sign() >= 0 {
				return 0, false
			}
			ma, ea := mantExp(nm)
			mb, eb := mantExp(dm)
			return -20 * log10Scaled(ma/mb, ea-eb), true
		}
		num, den = divZPlusOne(num), divZPlusOne(den)
	}
}

func atMinusOne(p ipoly) *big.Int {
	s := new(big.Int)
	for _, v := range slices.Backward(p) {
		s.Neg(s).Add(s, v)
	}
	return s
}

// divZPlusOne is p/(z+1), p(−1) = 0.
func divZPlusOne(p ipoly) ipoly {
	if len(p) <= 1 {
		return nil
	}
	o := newIpoly(len(p) - 1)
	c := new(big.Int)
	for i := len(p) - 1; i >= 1; i-- {
		c.Sub(p[i], c)
		o[i-1].Set(c)
	}
	return o.trim()
}

// phaseMargin is the phase margin at the gain crossing w, the single root
// of |N|² − |D|² in the X bracket of [pred(w), succ(w)], or else of
// w·(1 ± 1e-9), the window the gain search reconciles its crossings in.
// Discrete, at the Nyquist frequency, which a crossing just below the
// exact one rounds to, it is the single root above X(pred(w)): no float ω
// lies between.
func (pc *phaseCounter) phaseMargin(w float64) (float64, bool) {
	if pc.gain1 == nil {
		pc.gain1 = ipolyAxpy(big.NewInt(1), pc.lp.num2, big.NewInt(-1), pc.lp.den2).trim()
	}
	p := pc.gain1
	if len(p) < 2 {
		return 0, false
	}
	if pc.lp.dt > 0 && w >= math.Pi/pc.lp.dt {
		lo, q := pc.cc.point(math.Nextafter(w, 0))
		hi := new(big.Int).Lsh(big.NewInt(1), uint(rootBoundBits(p)+q))
		return settle(p, lo, hi, q, pc.phaseMarginAt)
	}
	for _, b := range [][2]float64{{math.Nextafter(w, 0), math.Nextafter(w, math.Inf(1))}, {w * (1 - 1e-9), w * (1 + 1e-9)}} {
		lo, hi, q := pc.cc.xBracket(b[0], b[1])
		if v, ok := settle(p, lo, hi, q, pc.phaseMarginAt); ok {
			return v, true
		}
	}
	return 0, false
}

// errMarginValue marks a margin whose value at its crossing the exact
// polynomials do not resolve in float64.
var errMarginValue = fmt.Errorf("margin value at a crossing not resolved in float64: %w", ErrAccuracyUnverified)
