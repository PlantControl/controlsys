package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

// maxAbsorbedStates bounds the order of a model whose discrete internal
// delays are absorbed as states.
const maxAbsorbedStates = 256

// NyquistResult is the Nyquist response and stability count of a SISO loop;
// see (*System).Nyquist.
type NyquistResult struct {
	Omega         []float64
	Contour       []complex128
	ContourN      []complex128
	Encirclements int
	RHPPoles      int
	RHPZerosCL    int
}

// Nyquist computes the Nyquist response of a SISO model.
//
// Omega, Contour and ContourN follow MATLAB nyquist: Contour[k] is the
// response at Omega[k] (jω, or e^{jωdt} for discrete models up to the Nyquist
// frequency), ContourN is the negative-frequency branch obtained by symmetry,
// and the auto grid (omega nil) is strictly increasing and skips the
// frequencies of poles on the stability boundary.
//
// Encirclements, RHPPoles and RHPZerosCL extend MATLAB. RHPPoles counts the
// open-loop poles outside the stability boundary; a pole within rounding of
// the boundary, at least sqrt(eps)·max(1, |p|), counts as stable. RHPZerosCL
// counts the closed-loop poles outside it under unit negative feedback.
// Encirclements = RHPZerosCL − RHPPoles is, by the argument principle, the
// clockwise winding of the loop response around −1 along the closed Nyquist
// contour, indented to leave the boundary poles on the stable side. The
// counts come from the poles, not from the samples, so they do not depend on
// omega.
//
// A closed-loop pole within rounding of the stability boundary leaves the
// counts undefined and returns ErrSingularTransform, unless it is a boundary
// pole of the loop itself that feedback does not move.
//
// The closed-loop roots of a continuous delay loop are counted by the delay
// Nyquist test, as in IsStable. A loop with infinitely many unstable roots,
// or one whose high-frequency gain does not let them be counted, returns
// ErrDelayUnsupported.
//
// omega nil selects the auto grid with nPoints samples (0 means 500); a
// non-nil omega must be non-empty, finite, non-negative and, for discrete
// models, at most π/dt. Negative nPoints or an invalid omega returns
// ErrInvalidArgument. Where a pole counted lies within its error bound of the
// stability boundary, or Poles or FreqResponse returns a value with
// ErrAccuracyUnverified, so does Nyquist.
func (sys *System) Nyquist(omega []float64, nPoints int) (*NyquistResult, error) {
	if _, err := newSISOLoopModel(sys, "Nyquist"); err != nil {
		return nil, err
	}
	if err := validateNyquistGrid(sys, omega, nPoints); err != nil {
		return nil, fmt.Errorf("Nyquist: %w", err)
	}
	count, unverified, err := countNyquist(sys)
	if err != nil {
		return nil, fmt.Errorf("Nyquist: %w", err)
	}
	if unverified == nil && count.unsure {
		unverified = errNyquistUnsure
	}
	if omega == nil {
		omega = autoNyquistFreqs(sys, count.poles, count.boundary, nPoints)
	}
	resp, err := sys.FreqResponse(omega)
	if err != nil {
		if resp, err = unverifiedResponse(resp, err); resp == nil {
			return nil, fmt.Errorf("Nyquist: %w", err)
		}
		unverified = cmp.Or(unverified, err)
	}
	if unverified != nil {
		unverified = fmt.Errorf("Nyquist: %w", unverified)
	}
	res := &NyquistResult{
		Omega:         slices.Clone(omega),
		Contour:       make([]complex128, len(omega)),
		ContourN:      make([]complex128, len(omega)),
		Encirclements: count.closed - count.open,
		RHPPoles:      count.open,
		RHPZerosCL:    count.closed,
	}
	for k := range omega {
		h := resp.At(k, 0, 0)
		res.Contour[k], res.ContourN[len(omega)-1-k] = h, cmplx.Conj(h)
	}
	return res, unverified
}

// nyquistCount holds the open-loop poles of a loop, which of them lie on the
// stability boundary, and the numbers of open- and closed-loop poles outside
// it.
type nyquistCount struct {
	poles        []complex128
	boundary     []bool
	open, closed int
	// unsure marks a counted pole whose error bound reaches the boundary.
	unsure bool
}

var errNyquistUnsure = fmt.Errorf("a pole lies within its error bound of the stability boundary: %w", ErrAccuracyUnverified)

var errNyquistOnBoundary = fmt.Errorf("closed loop has poles on the stability boundary (1+L = 0 on the contour): %w", ErrSingularTransform)

func countNyquist(sys *System) (c nyquistCount, unverified, err error) {
	if sys.IsContinuous() && sys.HasDelay() {
		return countContinuousDelay(sys)
	}
	loop, walk := sys, false
	if sys.HasDelay() {
		n, _, _ := sys.Dims()
		states := float64(n) + sisoLoopDelay(sys)
		// With a delay feedback cycle the poles are those of the absorbed loop.
		absorb := sys.IsDescriptor() || sys.HasInternalDelay() && delayPathMayRepeat(sys)
		switch {
		case absorb && states > nyquistMaxAbsorbedStates:
			return c, nil, fmt.Errorf("delay of %g samples: %w", sisoLoopDelay(sys), ErrDelayUnsupported)
		case absorb || states <= maxAbsorbedStates:
			if loop, err = sys.AbsorbDelay(); err != nil {
				return c, nil, err
			}
		default:
			walk = true
		}
	}
	if c.poles, unverified, err = verifiedPoles(loop); err != nil {
		return c, nil, err
	}
	errs := poleErrors(loop, c.poles)
	c.classifyOpenPoles(errs, sys.IsContinuous())
	if walk {
		c.closed, err = c.circleCount(sys, errs)
		return c, unverified, err
	}
	cl, clErrs, issue, err := closedLoopPoles(loop)
	if err != nil {
		return c, nil, err
	}
	if len(cl) < len(c.poles) {
		// 1 + L vanishes at infinity.
		return c, nil, errNyquistOnBoundary
	}
	c.closed, err = c.classifyClosedPoles(cl, clErrs, sys.IsContinuous())
	return c, cmp.Or(unverified, issue), err
}

// verifiedPoles is Poles with an ErrAccuracyUnverified that comes with poles
// returned apart.
func verifiedPoles(sys *System) (poles []complex128, unverified, err error) {
	poles, err = sys.Poles()
	if errors.Is(err, ErrAccuracyUnverified) && poles != nil {
		return poles, err, nil
	}
	return poles, nil, err
}

func boundaryDistance(p complex128, continuous bool) float64 {
	if continuous {
		return math.Abs(real(p))
	}
	return math.Abs(cmplx.Abs(p) - 1)
}

// poleSpread estimates how far rounding moves pole i: by errs[i], but where
// that reaches k−1 other poles, by the split ε^(1/k) of a k-fold pole.
func poleSpread(poles []complex128, errs []float64, i int) float64 {
	radius, k := 0.0, 0
	for _, p := range poles {
		radius = max(radius, cmplx.Abs(p))
		if cmplx.Abs(p-poles[i]) <= errs[i] {
			k++
		}
	}
	return min(errs[i], radius*math.Pow(2*float64(len(poles))*eps(), 1/float64(max(k, 1))))
}

// classifyOpenPoles marks the poles on the stability boundary and counts the
// others outside it. A single pole is on the boundary within
// max(sqrt(eps)·max(1, |p|), errs) of it, and one of a close group, as a
// repeated pole split by rounding, within cbrt(eps)·max(1, |p|).
func (c *nyquistCount) classifyOpenPoles(errs []float64, continuous bool) {
	loose := func(p complex128) float64 { return 2 * math.Cbrt(eps()) * max(1, cmplx.Abs(p)) }
	on := make([]bool, len(c.poles))
	for i, p := range c.poles {
		d, li := boundaryDistance(p, continuous), loose(p)
		on[i] = d < min(li, max(errs[i], 2*math.Sqrt(eps())*max(1, cmplx.Abs(p))))
		for j, q := range c.poles {
			if on[i] || d >= li {
				break
			}
			lj := loose(q)
			on[i] = j != i && boundaryDistance(q, continuous) < lj && cmplx.Abs(foldUpper(p)-foldUpper(q)) < li+lj
		}
		if on[i] {
			continue
		}
		c.unsure = c.unsure || poleSpread(c.poles, errs, i) >= d
		if poleOutsideStabilityBoundary(p, continuous, 0) {
			c.open++
		}
	}
	c.boundary = on
}

// classifyClosedPoles counts the closed-loop poles outside the stability
// boundary. One within its rounding of the boundary is an error unless it
// matches an open-loop boundary pole that feedback leaves in place.
func (c *nyquistCount) classifyClosedPoles(cl []complex128, errs []float64, continuous bool) (closed int, err error) {
	used := make([]bool, len(c.poles))
	for i, p := range cl {
		s := max(1, cmplx.Abs(p))
		e := min(errs[i], 2*math.Cbrt(eps())*s)
		if d := boundaryDistance(p, continuous); d > e {
			c.unsure = c.unsure || poleSpread(cl, errs, i) >= d
			if poleOutsideStabilityBoundary(p, continuous, 0) {
				closed++
			}
			continue
		}
		kept := false
		for k, q := range c.poles {
			if c.boundary[k] && !used[k] && cmplx.Abs(p-q) <= 2*max(e, 4*eps()*s) {
				used[k], kept = true, true
				break
			}
		}
		if !kept {
			return 0, errNyquistOnBoundary
		}
	}
	return closed, nil
}

// closedLoopPoles returns the poles of a delay-free SISO loop under unit
// negative feedback with first-order bounds on their errors.
func closedLoopPoles(sys *System) (poles []complex128, errs []float64, unverified, err error) {
	if sys.IsDescriptor() {
		cl, err := closedLoopPencil(sys)
		if err != nil {
			return nil, nil, nil, err
		}
		poles, unverified, err = verifiedPoles(cl)
		if err == nil && descriptorERankDeficient(sys.E) {
			// Feedback keeps the number of poles of a proper loop.
			red, poly, err := sys.weierstrassReduceParts()
			if err == nil && poly == nil && len(poles) < red.n() && math.Abs(1+red.D.At(0, 0)) > math.Sqrt(eps()) {
				return closedLoopPoles(red)
			}
		}
		return poles, poleErrors(cl, poles), unverified, err
	}
	den := 1 + sys.D.At(0, 0)
	if den == 0 {
		return nil, nil, nil, errNyquistOnBoundary
	}
	n, _, _ := sys.Dims()
	if n == 0 {
		return nil, nil, nil, nil
	}
	a := mat.DenseCopyOf(sys.A)
	ar := a.RawMatrix()
	d := make([]float64, n)
	gonum.Implementation{}.Dgebal(lapack.Scale, n, ar.Data, ar.Stride, d)
	b, c := mat.NewVecDense(n, nil), mat.NewVecDense(n, nil)
	for i := range n {
		b.SetVec(i, sys.B.At(i, 0)/d[i])
		c.SetVec(i, sys.C.At(0, i)*d[i])
	}
	a.RankOne(a, -1/den, b, c)
	if !allFiniteDense(a) {
		return nil, nil, nil, fmt.Errorf("closed loop: %w", ErrOverflow)
	}
	poles, errs, ok := balancedEigenErrors(a)
	if !ok {
		return nil, nil, nil, fmt.Errorf("closed loop: %w", ErrSchurFailed)
	}
	return poles, errs, nil, nil
}

// poleErrors returns a first-order bound on the error of each pole of sys: a
// small pole beside a huge one is resolved to its own error, not to that of
// the spectral radius.
func poleErrors(sys *System, poles []complex128) []float64 {
	errs := make([]float64, len(poles))
	if sys.IsDescriptor() {
		if sys.LFT == nil {
			return descriptorPoleErrors(sys.A, sys.E, poles)
		}
		return errs
	}
	a := sys.A
	if sys.LFT != nil {
		zd, err := sys.zeroDelayApprox()
		if err != nil {
			return errs
		}
		a = zd.A
	}
	if r, _ := a.Dims(); r == 0 || r != len(poles) {
		return errs
	}
	vals, band, ok := balancedEigenErrors(a)
	if !ok {
		return errs
	}
	for i, p := range poles {
		k, d := 0, math.Inf(1)
		for j, v := range vals {
			if dj := cmplx.Abs(p - v); dj < d {
				k, d = j, dj
			}
		}
		errs[i] = band[k] + d
	}
	return errs
}

// countContinuousDelay counts the roots of a continuous delay loop with the
// delay Nyquist test.
func countContinuousDelay(sys *System) (c nyquistCount, unverified, err error) {
	if sys.IsDescriptor() {
		// A pole at infinity in series with a delay gives infinitely many
		// unstable roots.
		if sys, err = sys.properExplicitForm(); err != nil {
			return c, nil, fmt.Errorf("improper delay loop (%v): %w", err, ErrDelayUnsupported)
		}
	}
	if c.poles, unverified, err = verifiedPoles(sys); err != nil {
		return c, nil, err
	}
	c.classifyOpenPoles(poleErrors(sys, c.poles), true)
	loop, err := delayLoopFromSystem(sys, "delay loop")
	switch {
	case errors.Is(err, ErrContinuousInternalDelay):
		// With a delay feedback cycle the loop itself has infinitely many poles.
		if c.open, err = delayRoots(sys); err != nil {
			return c, nil, fmt.Errorf("open loop: %w", err)
		}
	case err != nil:
		return c, nil, err
	case loop.tailLimit < 1:
		loop.countOnly()
		res, err := loop.nyquist(0.5)
		switch {
		case err == nil && res.axisRoot:
			err = errNyquistOnBoundary
		case err != nil && c.open == 0 && !sys.HasInternalDelay() && delayFreeGainBelowOne(sys):
			return c, unverified, nil
		}
		c.closed = res.roots
		return c, unverified, err
	}
	eye, err := newGain(mat.NewDense(1, 1, []float64{1}), sys.Dt)
	if err != nil {
		return c, nil, err
	}
	cl, err := Feedback(eye, sys, -1)
	if err != nil {
		return c, nil, err
	}
	c.closed, err = delayRoots(cl)
	return c, unverified, err
}

// delayFreeGainBelowOne reports whether |L| < 1 on the whole axis, whatever
// the transport delay.
func delayFreeGainBelowOne(sys *System) bool {
	free := sys.Copy()
	free.Delay, free.InputDelay, free.OutputDelay = nil, nil, nil
	norm, _, err := HinfNorm(free)
	return err == nil && norm < 1-math.Sqrt(eps())
}

// delayRoots counts the characteristic roots of a continuous model with
// internal delays in the open right half-plane.
func delayRoots(sys *System) (int, error) {
	if sys.LFT == nil {
		return 0, errNeutralDelayTail
	}
	e, err := newDelayLFT(sys)
	if err != nil {
		return 0, err
	}
	if e.unstableDifferenceOperator() || math.IsInf(e.difference().rhp, 1) {
		return 0, errNeutralDelayTail
	}
	_, res, err := e.stability()
	if err == nil && res.axisRoot {
		err = errNyquistOnBoundary
	}
	return res.roots, err
}

const (
	nyquistMaxAbsorbedStates = 1024
	nyquistMaxCirclePoints   = 1 << 21
	nyquistOnContourTol      = 1e-12
)

// circleCount counts the closed-loop poles outside the unit circle of a
// discrete loop whose delay is too long to absorb, from the winding W of
// F(z) = (1+L(z))·Π(z−p)/z around 0, p the boundary poles of L: F has no pole
// on the circle and the closed loop has open − W poles outside it.
func (c *nyquistCount) circleCount(sys *System, errs []float64) (int, error) {
	n := max(400, math.Ceil(8*sisoLoopDelay(sys)))
	if n > nyquistMaxCirclePoints {
		return 0, fmt.Errorf("delay of %g samples: %w", sisoLoopDelay(sys), ErrDelayUnsupported)
	}
	eval, err := newSISOEval(sys)
	if err != nil {
		return 0, err
	}
	thetas := linspace(0, math.Pi, int(n)+1)
	for _, p := range c.poles {
		at, d := cmplx.Phase(foldUpper(p)), boundaryDistance(p, false)
		for _, k := range []float64{-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8} {
			if x := at + k*d; x > 0 && x < math.Pi {
				thetas = append(thetas, x)
			}
		}
	}
	slices.Sort(thetas)
	// sample leaves out the points where the rounding of a boundary pole
	// decides the phase; F is smooth across them.
	sample := func(theta float64) (f complex128, ok bool) {
		z := cmplx.Rect(1, theta)
		f = 1
		for i, p := range c.poles {
			if c.boundary[i] {
				if cmplx.Abs(z-p) <= 10*max(errs[i], 1e-9) {
					return 0, false
				}
				f *= (z - p) / z
			}
		}
		return f * (1 + eval.at(theta/sys.Dt)), true
	}
	var turn func(a, b float64, fa, fb complex128, depth int) (float64, error)
	turn = func(a, b float64, fa, fb complex128, depth int) (float64, error) {
		if fa == 0 || fb == 0 || depth > 40 || cmplx.IsNaN(fa) || cmplx.IsNaN(fb) {
			return 0, errNyquistOnBoundary
		}
		step := cmplx.Phase(fb / fa)
		m := (a + b) / 2
		fm, ok := sample(m)
		// A multiple root beside the circle can turn F by 2π between a and b,
		// but not without a dip at the middle.
		if !ok || math.Abs(step) <= math.Pi/4 && cmplx.Abs(fm-(fa+fb)/2) <= min(cmplx.Abs(fa), cmplx.Abs(fb))/4 {
			return step, nil
		}
		l, err := turn(a, m, fa, fm, depth+1)
		if err != nil {
			return 0, err
		}
		r, err := turn(m, b, fm, fb, depth+1)
		return l + r, err
	}
	total, prev, started := 0.0, 0.0, false
	var fp complex128
	for _, theta := range thetas {
		f, ok := sample(theta)
		if !ok {
			continue
		}
		if started {
			d, err := turn(prev, theta, fp, f, 0)
			if err != nil {
				return 0, cmp.Or(eval.err, err)
			}
			total += d
		}
		prev, fp, started = theta, f, true
	}
	return c.open - int(math.Round(total/math.Pi)), eval.err
}

func autoNyquistFreqs(sys *System, poles []complex128, boundary []bool, nPoints int) []float64 {
	if nPoints <= 0 {
		nPoints = 500
	}

	td := newTimeDomain(sys.Dt)
	natFreqs := make([]float64, 0, len(poles))
	var onAxis []float64
	for i, p := range poles {
		wn := td.naturalFrequency(p)
		if boundary[i] {
			w0 := imag(foldUpper(p))
			atOrigin := w0 < 1e-4
			if sys.IsDiscrete() {
				w0 = cmplx.Phase(foldUpper(p)) / sys.Dt
			}
			if atOrigin && real(p) > -0.5 {
				continue
			}
			onAxis = append(onAxis, w0)
		}
		if wn > 0 && !math.IsInf(wn, 0) {
			natFreqs = append(natFreqs, wn)
		}
	}

	wMin, wMax := 0.01, 100.0
	if len(natFreqs) > 0 {
		lo, hi := natFreqs[0], natFreqs[0]
		for _, w := range natFreqs[1:] {
			lo = min(lo, w)
			hi = max(hi, w)
		}
		wMin = max(lo/100, 1e-6)
		wMax = min(hi*100, 1e6)
	}

	if sys.IsDiscrete() {
		wMax = min(wMax, math.Pi/sys.Dt)
		wMin = min(wMin, wMax/100)
	}

	baseN := max(nPoints*7/10, 50)
	omega := logspace(math.Log10(wMin), math.Log10(wMax), baseN)

	for _, w0 := range onAxis {
		lo := max(w0*0.99, wMin)
		hi := min(w0*1.01, wMax)
		if lo < hi {
			omega = append(omega, logspace(math.Log10(lo), math.Log10(hi), 30)...)
		}
	}

	slices.Sort(omega)
	deduped := omega[:1]
	for i := 1; i < len(omega); i++ {
		if omega[i]-deduped[len(deduped)-1] > 1e-12*omega[i] {
			deduped = append(deduped, omega[i])
		}
	}

	filtered := deduped[:0]
	for _, w := range deduped {
		tooClose := false
		for _, w0 := range onAxis {
			tooClose = tooClose || math.Abs(w-w0) < 1e-4*w0
		}
		if !tooClose {
			filtered = append(filtered, w)
		}
	}
	return filtered
}

var errNeutralDelayTail = fmt.Errorf("delay loop tail |L(jω)| < 1 not certified (neutral, |L(j∞)| may reach 1): %w", errDelayLoopUnsupported)

func validateNyquistGrid(sys *System, omega []float64, nPoints int) error {
	if nPoints < 0 {
		return fmt.Errorf("nPoints %d must be non-negative (0 = default): %w", nPoints, ErrInvalidArgument)
	}
	if omega == nil {
		return nil
	}
	if len(omega) == 0 {
		return fmt.Errorf("omega is empty; pass nil for the automatic grid: %w", ErrInvalidArgument)
	}
	nyq := math.Inf(1)
	if sys.IsDiscrete() {
		nyq = math.Pi / sys.Dt
	}
	for k, w := range omega {
		if !isFinite(w) || w < 0 || w > nyq*(1+1e-12) {
			return fmt.Errorf("omega[%d] = %g must be finite and in [0, %g]: %w", k, w, nyq, ErrInvalidArgument)
		}
	}
	return nil
}

func foldUpper(p complex128) complex128 {
	if imag(p) < 0 {
		return cmplx.Conj(p)
	}
	return p
}

func linspace(a, b float64, n int) []float64 {
	ts := make([]float64, n)
	for i := range ts {
		ts[i] = a + (b-a)*float64(i)/float64(n-1)
	}
	ts[n-1] = b
	return ts
}

// descriptorPoleErrors returns, per finite pole λ of the pencil (A, E), the
// first-order bound u·(‖Â‖_F + |λ|·‖Ê‖_F)·κ on its error, with (Â, Ê) the
// power-of-two DGGBAL-balanced pencil (balancedPencil; the stored one when
// unscaled or lossy), κ = ‖x‖‖y‖/|yᴴÊx| from right and left null vectors of
// λÊ − Â (three steps of inverse iteration, an exactly zero pivot replaced
// by eps·(‖Â‖_F + |λ|·‖Ê‖_F)) and u = 64(n+5)·eps, the normwise backward
// error Poles accepts for a descriptor pole. A pole where the iteration
// overflows or yᴴÊx vanishes gets +Inf.
func descriptorPoleErrors(A, E *mat.Dense, poles []complex128) []float64 {
	n, _ := A.Dims()
	a, e := A, E
	if bp, ok := newBalancedPencil(A, E, n); ok && !bp.lossy {
		a, e = bp.a, bp.e
	}
	na, ne := mat.Norm(a, 2), mat.Norm(e, 2)
	u := 64 * float64(n+5) * eps()
	lu, luh := make([]complex128, n*n), make([]complex128, n*n)
	piv, pivh := make([]int, n), make([]int, n)
	x, y := make([]complex128, n), make([]complex128, n)
	ar, er := a.RawMatrix(), e.RawMatrix()
	errs := make([]float64, len(poles))
	for k, lam := range poles {
		errs[k] = math.Inf(1)
		for i := range n {
			for j := range n {
				v := lam*complex(er.Data[i*er.Stride+j], 0) - complex(ar.Data[i*ar.Stride+j], 0)
				lu[i*n+j], luh[j*n+i] = v, cmplx.Conj(v)
			}
		}
		tiny := eps() * (na + cmplx.Abs(lam)*ne)
		if tiny == 0 {
			errs[k] = 0
			continue
		}
		cLUFactorFloor(lu, piv, n, tiny)
		cLUFactorFloor(luh, pivh, n, tiny)
		ok := true
		for _, f := range [2]struct {
			lu  []complex128
			piv []int
			v   []complex128
		}{{lu, piv, x}, {luh, pivh, y}} {
			for i := range f.v {
				f.v[i] = complex(1+float64(i)/float64(n), 0)
			}
			for range 3 {
				cLUSolve(f.lu, f.piv, f.v, n, 1)
				s := 0.0
				for _, v := range f.v {
					s = math.Max(s, cmplx.Abs(v))
				}
				if math.IsInf(s, 0) || math.IsNaN(s) || s == 0 {
					ok = false
					break
				}
				for i := range f.v {
					f.v[i] /= complex(s, 0)
				}
			}
		}
		if !ok {
			continue
		}
		var yex complex128
		var nx, ny float64
		for i := range n {
			var ex complex128
			for j := range n {
				ex += complex(er.Data[i*er.Stride+j], 0) * x[j]
			}
			yex += cmplx.Conj(y[i]) * ex
			nx, ny = math.Hypot(nx, cmplx.Abs(x[i])), math.Hypot(ny, cmplx.Abs(y[i]))
		}
		if yex != 0 {
			errs[k] = u * (na + cmplx.Abs(lam)*ne) * nx * ny / cmplx.Abs(yex)
		}
	}
	return errs
}

// cLUFactorFloor is cLUFactor with an exactly zero pivot replaced by tiny,
// for inverse iteration at a computed eigenvalue.
func cLUFactorFloor(lu []complex128, piv []int, n int, tiny float64) {
	for k := range n {
		p, best := k, cabs1(lu[k*n+k])
		for i := k + 1; i < n; i++ {
			if v := cabs1(lu[i*n+k]); v > best {
				p, best = i, v
			}
		}
		piv[k] = p
		if p != k {
			rk, rp := lu[k*n:(k+1)*n], lu[p*n:(p+1)*n]
			for j := range rk {
				rk[j], rp[j] = rp[j], rk[j]
			}
		}
		if best == 0 {
			lu[k*n+k] = complex(tiny, 0)
		}
		ik := crecip(lu[k*n+k])
		for i := k + 1; i < n; i++ {
			f := lu[i*n+k] * ik
			lu[i*n+k] = f
			if f == 0 {
				continue
			}
			for j := k + 1; j < n; j++ {
				lu[i*n+j] -= f * lu[k*n+j]
			}
		}
	}
}

// balancedEigenErrors returns the eigenvalues of the balanced a (DGEBAL
// permutation and power-of-two scaling) and their first-order error bounds
// u·‖Â‖_F·κᵢ, u = 2n·eps; ok is false when the balanced matrix still spans
// more than xGEEV keeps or the factorization fails.
func balancedEigenErrors(a *mat.Dense) (vals []complex128, errs []float64, ok bool) {
	n, _ := a.Dims()
	bal := mat.DenseCopyOf(a)
	raw := bal.RawMatrix()
	scale := make([]float64, n)
	ilo, ihi := gonum.Implementation{}.Dgebal(lapack.PermuteScale, n, raw.Data, raw.Stride, scale)
	if balancedLossy(raw, n, ilo, ihi, true) {
		return nil, nil, false
	}
	var eig mat.Eigen
	if !eig.Factorize(bal, mat.EigenBoth) {
		return nil, nil, false
	}
	vals = eig.Values(nil)
	var vr, vl mat.CDense
	eig.VectorsTo(&vr)
	eig.LeftVectorsTo(&vl)
	u := 2 * float64(n) * eps() * mat.Norm(bal, 2)
	errs = make([]float64, n)
	for k := range n {
		var dot complex128
		for r := range n {
			dot += cmplx.Conj(vl.At(r, k)) * vr.At(r, k)
		}
		errs[k] = u / cmplx.Abs(dot)
	}
	return vals, errs, true
}

// closedLoopPencil is the descriptor [A B 0; C D −1; 0 1 1], blkdiag(E, 0,
// 0), whose finite poles are those of the SISO loop sys under unit negative
// feedback, formed without rounding.
func closedLoopPencil(sys *System) (*System, error) {
	n, _, _ := sys.Dims()
	N := n + 2
	a, e := mat.NewDense(N, N, nil), mat.NewDense(N, N, nil)
	ar, er, b := a.RawMatrix(), e.RawMatrix(), sys.B.RawMatrix()
	a.Slice(0, n, 0, n).(*mat.Dense).Copy(sys.A)
	if sys.E != nil {
		e.Slice(0, n, 0, n).(*mat.Dense).Copy(sys.E)
	} else {
		for i := range n {
			er.Data[i*er.Stride+i] = 1
		}
	}
	for i := range n {
		ar.Data[i*ar.Stride+n] = b.Data[i*b.Stride]
	}
	row := ar.Data[n*ar.Stride:][:N]
	copy(row[:n], sys.C.RawMatrix().Data)
	row[n], row[n+1] = sys.D.RawMatrix().Data[0], -1
	last := ar.Data[(n+1)*ar.Stride:]
	last[n], last[n+1] = 1, 1
	return NewDescriptor(a, mat.NewDense(N, 1, nil), mat.NewDense(1, N, nil), mat.NewDense(1, 1, nil), e, sys.Dt)
}

func windingNumber(contour []complex128, point complex128) int {
	if len(contour) < 2 {
		return 0
	}

	totalAngle := 0.0
	n := len(contour)
	for k := range n {
		z1 := contour[k] - point
		z2 := contour[(k+1)%n] - point

		if cmplx.Abs(z1) < 1e-15 || cmplx.Abs(z2) < 1e-15 {
			continue
		}

		dtheta := cmplx.Phase(z2) - cmplx.Phase(z1)
		for dtheta > math.Pi {
			dtheta -= 2 * math.Pi
		}
		for dtheta < -math.Pi {
			dtheta += 2 * math.Pi
		}
		totalAngle += dtheta
	}

	return int(math.Round(totalAngle / (2 * math.Pi)))
}

// delayPathMayRepeat detects a possible cycle in the delay channels.
// Treat the state resolvent as dense, including for a nonidentity E. A
// small return path can close a cycle through an arbitrarily large gain.
func delayPathMayRepeat(sys *System) bool {
	l := sys.LFT
	if allZeroDense(l.D22) && (allZeroDense(l.B2) || allZeroDense(l.C2)) {
		return false
	}
	nd := len(l.Tau)
	in, out := make([]bool, nd), make([]bool, nd)
	if n, _, _ := sys.Dims(); n > 0 {
		b, c := l.B2.RawMatrix(), l.C2.RawMatrix()
		for i := range nd {
			for k := range n {
				in[i] = in[i] || b.Data[k*b.Stride+i] != 0
				out[i] = out[i] || c.Data[i*c.Stride+k] != 0
			}
		}
	}
	d := l.D22.RawMatrix()
	return delayFeedbackCycle(nd, func(i, j int) bool {
		return d.Data[i*d.Stride+j] != 0 || out[i] && in[j]
	})
}
