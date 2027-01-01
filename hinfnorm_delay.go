package controlsys

import (
	"cmp"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// errDelayPeakUnsupported reports a peak gain the delay path cannot bound.
var errDelayPeakUnsupported = fmt.Errorf("peak gain outside the supported delay scope: %w", ErrDelayUnsupported)

// errDelayPeakAtInfinity accompanies a peak gain that a delayed feedthrough
// may exceed as ω → ∞.
var errDelayPeakAtInfinity = fmt.Errorf("gain may peak higher as ω → ∞ through a delayed feedthrough: %w", ErrAccuracyUnverified)

// delayLFT evaluates a continuous model with internal delays,
//
//	G(s) = H11 + H12·Δ(I − H22·Δ)⁻¹·H21,  Hij = Dij + Ci(sI−A)⁻¹Bj,  Δ = diag(e^{−sτ}),
//
// whose characteristic function χ(s) = det(sI−A)·det(I − H22(s)Δ(s)) is
// entire, so its poles are the zeros of χ.
type delayLFT struct {
	sys         *System
	n, m, p, nd int
	tau         []float64
	td          timeDomain

	h22sys *System
	h22    func(frequencyPoint, []complex128) error
	hbuf   []complex128
	d22c   []complex128 // D22, nil when zero
	lu     []complex128
	piv    []int

	g       func(frequencyPoint, []complex128) error
	gbuf    []complex128
	ioDelay *mat.Dense
	svd     *complexSVDWorkspace

	poles              []complex128
	bounds             []stateBounds // of the given and of the balanced realization
	d11, d12, d21, d22 float64       // spectral norms of the D blocks
	resolvent          float64       // see differenceBound
	unstableDifference bool
}

// stateBounds holds the spectral norms of a realization, which bound
// Hij = Dij + Ci(sI−A)⁻¹Bj for |s| > ‖A‖.
type stateBounds struct{ a, b1, b2, c1, c2 float64 }

func newDelayLFT(sys *System) (*delayLFT, error) {
	if err := systemMatricesFinite(sys, ErrInvalidArgument); err != nil {
		return nil, err
	}
	n, m, p := sys.Dims()
	lft := sys.LFT
	nd := len(lft.Tau)
	e := &delayLFT{
		sys: sys, n: n, m: m, p: p, nd: nd,
		tau:     lft.Tau,
		td:      newTimeDomain(0),
		hbuf:    make([]complex128, nd*nd),
		lu:      make([]complex128, nd*nd),
		piv:     make([]int, nd),
		g:       newFrequencyEvaluator(sys).pointEval(1),
		gbuf:    make([]complex128, p*m),
		ioDelay: effectiveIODelayMatrix(sys, p, m, true),
	}
	if p > 2 || m > 2 {
		e.svd = newComplexSVDWorkspace(p, m)
	}
	if lft.D22 != nil && !allZeroDense(lft.D22) {
		e.d22c = complexBlock(lft.D22, nd, nd)
	}
	if n > 0 {
		e.h22sys = &System{A: sys.A, B: lft.B2, C: lft.C2, D: lft.D22}
		if err := e.h22sys.validate(); err != nil {
			return nil, err
		}
		e.h22 = newFrequencyEvaluator(e.h22sys).pointSolver(math.MaxInt).evalInto
		poles, err := e.h22sys.storedPencilPoles()
		if err != nil {
			return nil, err
		}
		e.poles = poles
		e.bounds = realizationBounds(sys)
	} else {
		e.bounds = []stateBounds{{}}
	}
	e.d11, e.d12 = spectralNorm(sys.D), spectralNorm(lft.D12)
	e.d21, e.d22 = spectralNorm(lft.D21), spectralNorm(lft.D22)
	e.resolvent, e.unstableDifference = differenceBound(lft.D22, lft.Tau)
	return e, nil
}

func complexBlock(d *mat.Dense, r, c int) []complex128 {
	out := make([]complex128, r*c)
	if d == nil || d.IsEmpty() {
		return out
	}
	for i := range r {
		for j := range c {
			out[i*c+j] = complex(d.At(i, j), 0)
		}
	}
	return out
}

// realizationBounds returns the bounds of (A, [B B2], [C; C2]) as stored and
// balanced: a companion form's ‖A‖ can exceed its spectral radius by orders
// of magnitude.
func realizationBounds(sys *System) []stateBounds {
	lft := sys.LFT
	norms := func(a, b1, b2, c1, c2 *mat.Dense) stateBounds {
		return stateBounds{spectralNorm(a), spectralNorm(b1), spectralNorm(b2), spectralNorm(c1), spectralNorm(c2)}
	}
	n, m, p := sys.Dims()
	nd := len(lft.Tau)
	br := balancedRealization{n: n, m: m + nd, p: p + nd, a: make([]float64, n*n), b: make([]float64, n*(m+nd)), c: make([]float64, (p+nd)*n)}
	a, b, c := mat.NewDense(n, n, br.a), mat.NewDense(n, m+nd, br.b), mat.NewDense(p+nd, n, br.c)
	a.Copy(sys.A)
	block := func(d *mat.Dense, r0, r, c0, c int) *mat.Dense {
		if r == 0 || c == 0 {
			return &mat.Dense{}
		}
		return d.Slice(r0, r0+r, c0, c0+c).(*mat.Dense)
	}
	b1, b2 := block(b, 0, n, 0, m), block(b, 0, n, m, nd)
	c1, c2 := block(c, 0, p, 0, n), block(c, p, nd, 0, n)
	for _, x := range []struct{ dst, src *mat.Dense }{{b1, sys.B}, {b2, lft.B2}, {c1, sys.C}, {c2, lft.C2}} {
		if !x.dst.IsEmpty() && x.src != nil && !x.src.IsEmpty() {
			x.dst.Copy(x.src)
		}
	}
	given := norms(a, b1, b2, c1, c2)
	br.balance(nil)
	return []stateBounds{given, norms(a, b1, b2, c1, c2)}
}

// spectralNorm returns an upper bound on σ_max(m): the computed largest
// singular value raised by its rounding error, capped by the Frobenius norm.
func spectralNorm(m *mat.Dense) float64 {
	if m == nil || m.IsEmpty() {
		return 0
	}
	frob := mat.Norm(m, 2)
	r, c := m.Dims()
	if r == 1 || c == 1 || frob == 0 || math.IsInf(frob, 0) || math.IsNaN(frob) {
		return frob
	}
	sv, ok, _ := svdMaxInto(m, nil)
	if !ok {
		return frob
	}
	return min(frob, sv*(1+8*float64(max(r, c))*0x1p-52))
}

// char returns det(I − H22Δ)/det(I − D22Δ) at jω: with the difference
// operator I − D22Δ stable it has the zeros of χ in Re s ≥ 0, the poles
// eig(A), and tends to 1.
// The bound on |char − 1| holds at any phase of the delays.
func (e *delayLFT) char(w float64) (v complex128, size float64, err error) {
	pt := e.td.frequencyPoint(w)
	if e.h22 == nil {
		return 1, 0, nil
	}
	if err := evalWithPoleLimit(e.h22, e.h22sys, pt, e.hbuf); err != nil {
		return 0, 0, fmt.Errorf("response at ω=%g: %w", w, err)
	}
	for i, h := range e.hbuf {
		if e.d22c != nil {
			h -= e.d22c[i]
		}
		size = math.Hypot(size, cmplx.Abs(h))
	}
	v = e.loopDet(pt.value(), e.hbuf)
	if e.d22c != nil {
		v /= e.loopDet(pt.value(), e.d22c)
	}
	return v, math.Pow(1+e.resolvent*size, float64(min(e.n, e.nd))) - 1, nil
}

// loopDet returns det(I − h·Δ(s)), 0 when it is singular.
func (e *delayLFT) loopDet(s complex128, h []complex128) complex128 {
	nd := e.nd
	if nd == 1 {
		return 1 - h[0]*delayFactor(s, e.tau[0])
	}
	for j := range nd {
		dj := delayFactor(s, e.tau[j])
		for i := range nd {
			e.lu[i*nd+j] = -h[i*nd+j] * dj
		}
	}
	for i := range nd {
		e.lu[i*nd+i]++
	}
	if !cLUFactor(e.lu, e.piv, nd) {
		return 0
	}
	det := complex(1, 0)
	for k := range nd {
		det *= e.lu[k*nd+k]
		if e.piv[k] != k {
			det = -det
		}
	}
	return det
}

// tail bounds |char − 1| for Re s ≥ 0, |s| ≥ w: char is det(I − (I −
// D22Δ)⁻¹EΔ) with E = C2(sI−A)⁻¹B2 of rank at most min(n, nd).
func (e *delayLFT) tail(w float64) float64 {
	h := math.Inf(1)
	for _, s := range e.bounds {
		h = min(h, s.term(s.c2, s.b2, w))
	}
	return math.Pow(1+e.resolvent*h, float64(min(e.n, e.nd))) - 1
}

// term bounds ‖C(sI−A)⁻¹B‖ for |s| ≥ w.
func (s stateBounds) term(c, b, w float64) float64 {
	switch {
	case c*b == 0 || math.IsInf(w, 1):
		return 0
	case w <= s.a:
		return math.Inf(1)
	}
	return c * b / (w - s.a)
}

// roots counts the poles of the model in the open right half-plane and
// reports the first on the axis; see delayLoop for sampling. unlimited marks infinitely many of them.
func (e *delayLFT) roots(sampling float64) (res delayCount, unlimited bool, err error) {
	if e.unstableDifference {
		return delayCount{}, true, nil
	}
	if math.IsInf(e.resolvent, 1) {
		return delayCount{}, false, fmt.Errorf("neutral delay loop of undecided stability: %w", errDelayLoopUnsupported)
	}
	l := newDelayLoop(&System{A: e.sys.A}, e.poles)
	l.at, l.tail, l.sampling = e.char, e.tail, sampling
	for _, t := range e.tau {
		l.tau += t
	}
	res, err = l.count()
	return res, false, err
}

// internalDelayStable reports whether every pole of a continuous model with
// internal delays lies in the open left half-plane.
func internalDelayStable(sys *System) (bool, error) {
	e, err := newDelayLFT(sys)
	if err != nil {
		return false, err
	}
	res, unlimited, err := e.roots(0)
	return err == nil && !unlimited && res.stable(), err
}

// hinfNormDelayed returns the H∞ norm of a continuous model with internal
// delays, +Inf for an unstable one.
func hinfNormDelayed(sys *System) (norm, omega float64, err error) {
	e, err := newDelayLFT(sys)
	if err != nil {
		return 0, 0, err
	}
	res, unlimited, err := e.roots(e.sampling())
	if err != nil {
		return 0, 0, err
	}
	if unlimited || !res.stable() {
		return math.Inf(1), math.Inf(1), nil
	}
	return e.peak(res.w)
}

// linfNormDelayed returns sup_ω σ_max(G(jω)) of a continuous model with
// internal delays regardless of stability, +Inf for a pole on the axis.
func linfNormDelayed(sys *System) (norm, omega float64, err error) {
	e, err := newDelayLFT(sys)
	if err != nil {
		return 0, 0, err
	}
	res, unlimited, err := e.roots(e.sampling())
	switch {
	case err != nil:
		return 0, 0, err
	case unlimited:
		return 0, 0, fmt.Errorf("unstable neutral delay loop: %w", errDelayPeakUnsupported)
	case res.axisRoot:
		return math.Inf(1), res.axisW, nil
	}
	return e.peak(res.w)
}

// sampling is the delay that sets the grid of the peak search: the gain of a
// neutral loop peaks more sharply the closer its difference operator is to
// instability.
func (e *delayLFT) sampling() float64 {
	tau := 0.0
	for _, t := range e.tau {
		tau += t
	}
	return tau * min(max(1, e.resolvent/4), 50)
}

// sigma returns σ_max(G(jω)) with the exact delay factors.
func (e *delayLFT) sigma(w float64) (float64, error) {
	pt := e.td.frequencyPoint(w)
	err := evalWithPoleLimit(e.g, e.sys, pt, e.gbuf)
	if err == nil && e.ioDelay != nil {
		err = applyIODelayMatrixAtS(e.sys, pt, e.gbuf, e.p, e.m, e.ioDelay)
	}
	var sv float64
	if err == nil {
		sv, err = e.svd.maximumFromFlat(e.gbuf, 0, e.p, e.m)
	}
	if err == nil && (math.IsNaN(sv) || math.IsInf(sv, 0)) {
		err = ErrOverflow
	}
	if err != nil {
		return 0, fmt.Errorf("response at ω=%g: %w", w, err)
	}
	return sv, nil
}

// peak searches sup_ω σ_max(G(jω)) on the grid of the root count, which is
// dense wherever a pole of G lies beside the axis, and beyond it until the
// gain is bounded below the peak. Every local maximum of the samples is
// refined. Through a delayed feedthrough G does not settle as ω → ∞, and the
// peak may be the supremum of its limits, at ω = +Inf.
func (e *delayLFT) peak(grid []float64) (float64, float64, error) {
	if e.m == 0 || e.p == 0 {
		return 0, 0, nil
	}
	const tol = 1e-10
	best, wBest, err := e.scan(slices.Compact(append([]float64{0}, grid...)))
	if err != nil {
		return 0, 0, err
	}
	limit, period := e.d11, 0.0
	delayed := lftHasDirectFeedthrough(e.sys.LFT)
	if delayed {
		limit, period = e.limitGain()
		if math.IsNaN(limit) || math.IsInf(limit, 0) {
			return 0, 0, fmt.Errorf("high-frequency gain is not finite: %w", ErrOverflow)
		}
	}
	top, wTop := best, wBest
	raise := func() {
		if top, wTop = best, wBest; limit > best*(1+tol) {
			top, wTop = limit, math.Inf(1)
		}
	}
	raise()
	norm := math.Inf(1)
	for _, s := range e.bounds {
		norm = min(norm, s.a)
	}
	hi, tau := grid[len(grid)-1], e.sampling()
	far := hi + 5e5*math.Pi/(8*tau)
	extend := func(end float64) error {
		if !(end > hi) {
			return nil
		}
		b, w, err := e.scan(delayGrid(hi, end, hi, tau, nil, nil))
		if b > best {
			best, wBest = b, w
		}
		hi = end
		raise()
		return err
	}
	if delayed {
		// A sharp peak above the limit may lie some periods further out.
		if err := extend(min(far, hi+4*(max(hi, 2*norm+1)+2*period))); err != nil {
			return 0, 0, err
		}
	}
	for {
		end, slack := hi, tol
		if math.IsInf(wTop, 1) {
			// The gain tends to the limit from either side.
			slack = 1e-2
		}
		for range 200 {
			if e.tailGain(limit, end) <= top*(1+slack) {
				break
			}
			end = max(2*end, 2*norm+1)
		}
		switch closed := e.tailGain(limit, end) <= top*(1+slack); {
		case closed && end <= hi:
			return top, wTop, nil
		case closed && end <= far:
			if err := extend(end); err != nil {
				return 0, 0, err
			}
		case delayed:
			return top, wTop, errDelayPeakAtInfinity
		default:
			return 0, 0, fmt.Errorf("the gain is not bounded within ω=%g: %w", far, errDelayPeakUnsupported)
		}
	}
}

// tailGain bounds σ_max(G(jω)) for ω ≥ w by the limit at infinity plus
// ‖G − G∞‖, from ‖(I − D22Δ)⁻¹‖ ≤ r and the perturbation of each block.
func (e *delayLFT) tailGain(limit, w float64) float64 {
	gain := math.Inf(1)
	for _, s := range e.bounds {
		e11, e12 := s.term(s.c1, s.b1, w), s.term(s.c1, s.b2, w)
		e21, e22 := s.term(s.c2, s.b1, w), s.term(s.c2, s.b2, w)
		r := e.resolvent
		if !(r*e22 < 1) || math.IsInf(e11+e12+e21, 1) {
			continue
		}
		m := r / (1 - r*e22)
		gain = min(gain, limit+e11+e12*m*(e.d21+e21)+e.d12*r*m*e22*(e.d21+e21)+e.d12*r*e21)
	}
	return gain
}

// scan samples σ_max on the sorted grid and the midpoints of wide steps and
// refines every local maximum within a factor 10 of the largest sample.
func (e *delayLFT) scan(grid []float64) (best, wBest float64, err error) {
	ws := make([]float64, 0, 2*len(grid))
	for i, w := range grid {
		if i > 0 && w > 1.05*grid[i-1] {
			ws = append(ws, (grid[i-1]+w)/2)
		}
		ws = append(ws, w)
	}
	at := func(w float64) float64 {
		v, serr := e.sigma(w)
		err = cmp.Or(err, serr)
		return v
	}
	vals := make([]float64, len(ws))
	for i, w := range ws {
		vals[i] = at(w)
	}
	var peaks []int
	top := slices.Max(vals)
	for k, v := range vals {
		if v >= top/10 && (k == 0 || v >= vals[k-1]) && (k+1 == len(vals) || v >= vals[k+1]) {
			peaks = append(peaks, k)
		}
	}
	slices.SortFunc(peaks, func(i, j int) int { return cmp.Compare(vals[j], vals[i]) })
	best = -1
	for _, k := range peaks {
		// Poles equal to rounding give samples equal to rounding, where v can
		// fall on the side of the true maximum.
		lo, hi := max(k-1, 0), min(k+1, len(ws)-1)
		for lo > 0 && ws[k]-ws[lo] < 1e-9*ws[k] {
			lo--
		}
		for hi < len(ws)-1 && ws[hi]-ws[k] < 1e-9*ws[k] {
			hi++
		}
		// A resonance seen as v between samples of at least 0.4·v stays below
		// v²/min(vals[lo], vals[hi]).
		if v, side := vals[k], min(vals[lo], vals[hi]); side > 0.4*v && v*v < best*side {
			continue
		}
		if w, g := goldenMax(ws[lo], ws[hi], ws[k], vals[k], at); g > best {
			best, wBest = g, w
		}
	}
	return best, wBest, err
}

// limitGain returns the supremum of σ_max(D11 + D12·Δ(I − D22·Δ)⁻¹·D21) over
// the phases Δ takes as ω → ∞ and the longest period of one in ω: a class
// of commensurate delays shares one phase, and the classes run through all
// combinations.
func (e *delayLFT) limitGain() (sup, period float64) {
	nd, m, p, lft := e.nd, e.m, e.p, e.sys.LFT
	d12, d21 := complexBlock(lft.D12, p, nd), complexBlock(lft.D21, nd, m)
	d11, d22 := complexBlock(e.sys.D, p, m), complexBlock(lft.D22, nd, nd)
	x, g, phase := make([]complex128, nd*m), make([]complex128, p*m), make([]complex128, nd)
	class, mult, dim := commensurateClasses(e.tau)
	for i, t := range e.tau {
		period = max(period, 2*math.Pi*float64(mult[i])/t)
	}
	gain := func(theta []float64) float64 {
		for i := range phase {
			phase[i] = cmplx.Rect(1, -theta[class[i]]*float64(mult[i]))
		}
		for i := range nd {
			for j := range nd {
				e.lu[i*nd+j] = -d22[i*nd+j] * phase[j]
			}
			e.lu[i*nd+i]++
		}
		if !cLUFactor(e.lu, e.piv, nd) {
			return math.Inf(1)
		}
		copy(x, d21)
		cLUSolve(e.lu, e.piv, x, nd, m)
		copy(g, d11)
		for i := range p {
			for k := range nd {
				for j := range m {
					g[i*m+j] += d12[i*nd+k] * phase[k] * x[k*m+j]
				}
			}
		}
		sv, err := e.svd.maximumFromFlat(g, 0, p, m)
		if err != nil {
			return math.NaN()
		}
		return sv
	}
	fold := make([]int, dim)
	for i, c := range class {
		fold[c] = max(fold[c], mult[i])
	}
	base := max(4, int(math.Pow(8192, 1/float64(dim))))
	if dim == 1 {
		base = int(1024 * min(max(1, e.resolvent/4), 32))
	}
	per, step := make([]int, dim), make([]float64, dim)
	for c := range per {
		per[c] = base
		if dim < 3 {
			per[c] *= fold[c]
		}
		step[c] = 2 * math.Pi / float64(per[c])
	}
	type cell struct {
		gain  float64
		theta []float64
	}
	var top []cell
	idx := make([]int, dim)
	for {
		theta := make([]float64, dim)
		for c, k := range idx {
			theta[c] = float64(k) * step[c]
		}
		top = append(top, cell{gain(theta), theta})
		c := 0
		// Half a turn of the first phase will do: G∞ at −θ is conjugate.
		for ; c < dim; c++ {
			if idx[c]++; idx[c] < per[c] && (c > 0 || idx[c] <= per[c]/2) {
				break
			}
			idx[c] = 0
		}
		if c == dim {
			break
		}
	}
	slices.SortFunc(top, func(a, b cell) int { return cmp.Compare(b.gain, a.gain) })
	for _, c := range top[:min(len(top), 16)] {
		for range 50 {
			before := c.gain
			for i := range c.theta {
				t := c.theta[i]
				c.theta[i], c.gain = goldenMax(t-step[i], t+step[i], t, c.gain, func(v float64) float64 {
					c.theta[i] = v
					return gain(c.theta)
				})
			}
			if c.gain <= before*(1+1e-12) {
				break
			}
		}
		sup = max(sup, c.gain)
	}
	return sup, period
}
