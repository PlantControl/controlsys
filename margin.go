package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// MarginResult holds the classical margins MATLAB margin reports. The
// margins are always defined (+Inf when the loop never reaches the
// corresponding crossover); the crossover frequencies exist only when the
// loop crosses, so they are comma-ok methods.
type MarginResult struct {
	GainMargin  float64 // dB; +Inf if no phase crossover
	PhaseMargin float64 // degrees in (-180,180]; +Inf if no gain crossover

	gainCrossover, phaseCrossover float64
	hasGainCross, hasPhaseCross   bool
}

// GainCrossover returns the 0 dB crossover frequency where PhaseMargin is
// measured (MATLAB Wcp); ok is false when |L| never crosses 1.
func (r *MarginResult) GainCrossover() (w float64, ok bool) {
	return r.gainCrossover, r.hasGainCross
}

// PhaseCrossover returns the −180° crossover frequency where GainMargin is
// measured (MATLAB Wcg); ok is false when the phase never crosses −180°.
func (r *MarginResult) PhaseCrossover() (w float64, ok bool) {
	return r.phaseCrossover, r.hasPhaseCross
}

// AllMarginResult lists every crossover, as MATLAB allmargin; empty slices
// mean the loop has no crossover of that kind.
type AllMarginResult struct {
	GainMargins     []float64 // dB at each phase crossover
	PhaseMargins    []float64 // degrees in (-180,180] at each gain crossover
	GainCrossFreqs  []float64 // omega where |G|=0dB
	PhaseCrossFreqs []float64 // omega where angle(G)=-180deg mod 360
}

// DiskMarginResult holds a SISO disk margin, mirroring the fields of MATLAB
// diskmargin. Alpha, GainMargin, PhaseMargin and Frequency follow the skew
// Skew; PeakSensitivity and PeakFreq always describe ‖S‖∞. An unstable
// closed loop has no peak frequencies, so those are comma-ok methods.
type DiskMarginResult struct {
	Alpha           float64    // disk margin αmax = 1/‖S+(σ−1)/2‖∞
	Skew            float64    // σ of the gain-variation disk
	GainMargin      [2]float64 // [low, high] linear gain factors
	GainMarginDB    [2]float64 // [low, high] in dB
	PhaseMargin     float64    // +/- degrees
	PeakSensitivity float64    // Ms = ‖S‖∞; +Inf for an unstable closed loop

	frequency, peakFreq float64
	stable              bool
}

// Frequency returns the ω where the disk margin is attained; ok is false
// for an unstable closed loop.
func (r *DiskMarginResult) Frequency() (w float64, ok bool) { return r.frequency, r.stable }

// PeakFreq returns the ω where |S| peaks; ok is false for an unstable
// closed loop.
func (r *DiskMarginResult) PeakFreq() (w float64, ok bool) { return r.peakFreq, r.stable }

// sisoEval evaluates a SISO loop on the boundary of the stability region.
// It reuses one point evaluator, the state-space solver or the internal-delay
// LFT workspace, so refinement loops pay its setup once and high-order loops
// keep state-space accuracy. Unless extended or exact, each value the double
// solve resolves is bit-identical to FreqResponse at the same ω. Where it
// fails, at takes the pole limit in double (ddGate.limit) instead of
// FreqResponse's double-double response, and a failure there stands: the
// rational margin search and the PID screens read it as unresolved, as next
// to an origin or Nyquist cluster or multiple poles at z = 1, or beside a
// resonance where the pole limit's pole is not verified at ω. resolve
// returns the response as FreqResponse resolves it, for a caller that needs
// it rather than that unresolved state.
//
// at keeps the signature func(float64) complex128 so it can be passed as a
// response function; a failed evaluation returns NaN and is kept in err,
// which callers check once their search is done.
type sisoEval struct {
	sys   *System
	eval  func(frequencyPoint, []complex128) error
	delay *mat.Dense
	td    timeDomain
	dst   []complex128
	err   error
	// skipped is try's first failure and resolved whether at has succeeded
	// at some ω > 0; see checkSkipped.
	skipped  error
	resolved bool
	// extended falls back to ddSISOResponse where the double solve fails,
	// but not on an unverified lost state (errStateUnderflow), which that
	// unbalanced solve cannot verify either, nor on an unresolved pole
	// (errPoleUnresolved); see rationalLoop.gainCrossings
	// and the delayed grid in allMargin.
	// ddAllow, when set, limits the fallback to the frequencies it accepts.
	extended bool
	ddAllow  func(w float64) bool
	// exact evaluates in double-double first: beside a pair 1 ± jε the
	// double solve's phase is off by up to ~1e-5°, beyond the crossing
	// tolerance; see resonanceCrossings.
	exact bool
	// exactFallback, with exact, repeats a failed double-double solve on
	// ddFallbackSystem of sys, formed once into fallback: Bandwidth beside
	// a pole within rounding of DC, where the snap of the double solve
	// covers the crossing.
	exactFallback bool
	fallback      *System
	fallbackDone  bool
	// ddSolves counts double-double solves.
	ddSolves int
	// atPole records that at's last evaluation found the double-double
	// response at a pole (ddGate.atPole), which resolve need not repeat.
	atPole bool
	// disk caches the dc rounding disk of sys for the snap gate and the
	// gain search (dcRoundingDisk).
	disk dcDiskCache
	// limited records that at's last value is a pole limit (or snap)
	// rather than a solved response, and exactHit that it is exactAt's
	// double-double response; neither is a bracket end of the gain
	// search unless solved (A2OX65).
	limited, exactHit bool
	// diskExact records that at's last value is exactResponseAt's, off DC
	// within the dc rounding disk, where the plain double solve fails.
	diskExact bool
	// io is the I/O normalisation of sys (ioNormalised), nil when sys needs
	// none, and ioEval its double solve: where every solve of sys fails,
	// at takes 2^k times its response.
	io     *ioNormal
	ioEval func(frequencyPoint, []complex128) error
}

func newSISOEval(sys *System) (*sisoEval, error) {
	e := &sisoEval{
		sys: sys,
		td:  newTimeDomain(sys.Dt),
		dst: make([]complex128, 1),
	}
	fe := newFrequencyEvaluator(sys)
	if sys.internalDelayCount() > 0 {
		e.eval = fe.pointEval()
	} else {
		if err := sys.validate(); err != nil {
			return nil, err
		}
		e.eval = fe.pointSolver(math.MaxInt).evalInto
		if e.io = ioNormalised(sys); e.io != nil {
			e.ioEval = newFrequencyEvaluator(e.io.sys).pointSolver(math.MaxInt).evalInto
		}
	}
	e.delay = effectiveIODelayMatrix(sys, 1, 1, true)
	return e, nil
}

func (e *sisoEval) at(w float64) complex128 {
	pt := e.td.frequencyPoint(w)
	e.atPole, e.limited, e.exactHit, e.diskExact = false, false, false, false
	ps, inDisk := e.diskScope(pt)
	if inDisk && e.exact {
		g, _, ok := exactResponseAt(ps, pt)
		if !ok {
			return e.fail(w, errPoleLimitDisk)
		}
		e.dst[0] = g[0]
		e.diskExact = true
	} else if h, ok := e.exactAt(pt); ok {
		e.dst[0] = h
		e.exactHit = true
	} else if err := evalWithPoleLimitGated(e.eval, e.sys, pt, e.dst, ddGate{limit: !e.extended, snap: true, allow: e.ddAllow, w: w, atPole: &e.atPole, disk: &e.disk, limited: &e.limited}); err != nil {
		h, ok := complex(0, 0), false
		if !inDisk && e.extended && e.sys.internalDelayCount() == 0 && (e.ddAllow == nil || e.ddAllow(w)) && !errors.Is(err, errStateUnderflow) && !errors.Is(err, errPoleUnresolved) {
			h, ok = ddSISOResponse(e.sys, pt)
			e.ddSolves++
		}
		if !ok {
			if h, ok = e.ioAt(pt); !ok {
				return e.fail(w, err)
			}
		}
		e.dst[0] = h
	}
	if e.limited && diskResponseResolved(e.sys, pt.value()) {
		e.diskExact = true
	}
	if e.delay != nil {
		if err := applyIODelayMatrixAtS(e.sys, pt, e.dst, 1, 1, e.delay); err != nil {
			return e.fail(w, err)
		}
	}
	e.resolved = e.resolved || w > 0
	return e.dst[0]
}

// ioAt is 2^k times the double solve of the I/O normalisation at pt, ok
// false where that fails or leaves float64 range.
func (e *sisoEval) ioAt(pt frequencyPoint) (complex128, bool) {
	if e.io == nil {
		return 0, false
	}
	g := []complex128{0}
	if e.ioEval(pt, g) != nil {
		return 0, false
	}
	return e.io.scaleUp(g[0])
}

// overflowCrossing reports whether L at ω is beyond float64 range and
// within 90° of −180°, as a phase crossing there could be: the double solve
// of the I/O normalisation resolves L·2^−k, 2^k times it does not.
func (e *sisoEval) overflowCrossing(w float64) bool {
	if e.io == nil || e.io.k <= 0 {
		return false
	}
	pt := e.td.frequencyPoint(w)
	g := []complex128{0}
	if e.ioEval(pt, g) != nil {
		return false
	}
	if _, ok := e.io.scaleUp(g[0]); ok {
		return false
	}
	if e.delay != nil && applyIODelayMatrixAtS(e.sys, pt, g, 1, 1, e.delay) != nil {
		return true
	}
	return math.Abs(phaseOffsetDeg(g[0])) < 90
}

// resolve is L(jω) as FreqResponse resolves it, ok false where that
// fails too: try with the extended fallback, and where at snaps a computed
// pole near ω to +Inf, the double-double response unless that is singular or
// ddAtPole puts the pole at ω. Beside a cluster at z = 1 the snap reaches ω
// tens of times off the pole (S2RNHI). at keeps the snap next to DC and
// its failures for the searches tuned to them: the gain search rejects
// brackets closing on +Inf next to DC (offDCPole), so taking the response
// there adds crossings at |L| within coefficient rounding of 1 next to an
// integrator, which pidtune would take for its crossover. Beside a
// resonance (poleGeometry.offDC) at with the extended fallback already
// takes this response (GAHTRN). pidtune's back-off gate samples through resolve where
// at fails; it leaves skipped and resolved as they were, so checkSkipped
// of the screens sharing e does not change.
func (e *sisoEval) resolve(w float64) (h complex128, ok bool) {
	saved, skipped, resolved := e.extended, e.skipped, e.resolved
	e.extended = true
	h, ok = e.try(w)
	e.extended, e.skipped, e.resolved = saved, skipped, resolved
	pt := e.td.frequencyPoint(w)
	s := pt.value()
	if !ok || !cmplx.IsInf(h) || e.atPole || e.sys.internalDelayCount() > 0 || s == 0 || !e.sys.IsContinuous() && s == 1 {
		return h, ok
	}
	sp, err := poleSpacing(e.sys, s)
	if err != nil {
		return h, ok
	}
	g := []complex128{0}
	e.ddSolves++
	if !ddResponseInto(e.sys, pt, g) || ddAtPole(e.sys, s, sp, g) {
		return h, ok
	}
	if e.delay != nil {
		// Cannot fail: try applied the same factor at pt.
		_ = applyIODelayMatrixAtS(e.sys, pt, g, 1, 1, e.delay)
	}
	e.limited, e.exactHit = false, false
	return g[0], true
}

// diskScope reports whether pt lies off DC within the dc rounding disk of
// e.sys in exactResponseAt's scope (inExactDiskScope), where at takes the
// exact response in place of exactAt's and ddSISOResponse's.
func (e *sisoEval) diskScope(pt frequencyPoint) (*poleSchurData, bool) {
	if e.sys.internalDelayCount() > 0 || !e.disk.inside(e.sys, pt.value()) {
		return nil, false
	}
	return inExactDiskScope(e.sys, pt.value())
}

func (e *sisoEval) exactAt(pt frequencyPoint) (complex128, bool) {
	if !e.exact || e.sys.internalDelayCount() > 0 {
		return 0, false
	}
	e.ddSolves++
	if h, ok := ddSISOResponse(e.sys, pt); ok || !e.exactFallback {
		return h, ok
	}
	if !e.fallbackDone {
		e.fallback, e.fallbackDone = ddFallbackSystem(e.sys), true
	}
	if e.fallback == nil {
		return 0, false
	}
	e.ddSolves++
	return ddSISOResponse(e.fallback, pt)
}

// try evaluates L(jω) without recording a failure, for candidates that may
// sit on a pole the solve cannot resolve, such as a pencil root next to an
// integrator; ok is false where at would fail.
func (e *sisoEval) try(w float64) (h complex128, ok bool) {
	return tryEval(e, func() complex128 { return e.at(w) })
}

// tryDouble is try without the extended fallback, for a check tuned to
// where the double solve and its pole limit fail.
func (e *sisoEval) tryDouble(w float64) (h complex128, ok bool) {
	saved := e.extended
	e.extended = false
	h, ok = e.try(w)
	e.extended = saved
	return h, ok
}

// tryEval runs g, which evaluates through e, with try's failure handling.
func tryEval[T any](e *sisoEval, g func() T) (v T, ok bool) {
	saved := e.err
	e.err = nil
	v = g()
	ok = e.err == nil
	if !ok && e.skipped == nil {
		e.skipped = e.err
	}
	e.err = saved
	return v, ok
}

// checkSkipped returns the evaluation error when try skipped failures and
// at never succeeded at ω > 0 but fails at a generic ω too, as for a
// singular pencil, which no frequency resolves.
func (e *sisoEval) checkSkipped() error {
	if e.err == nil && e.skipped != nil && !e.resolved {
		w := 1.0
		if e.sys.IsDiscrete() && e.sys.Dt > 0 {
			w = 1 / e.sys.Dt
		}
		e.at(w)
	}
	return e.err
}

func (e *sisoEval) fail(w float64, err error) complex128 {
	if e.err == nil {
		e.err = fmt.Errorf("loop response at ω=%g: %w", w, err)
	}
	return complex(math.NaN(), math.NaN())
}

const (
	marginMaxRefineDepth   = 10
	marginMaxDelayPoints   = 20000
	marginMaxExtendDecades = 10
	// walkClearance is the relative distance either side of a crossing found
	// next to a numerically singular band at which f must still change sign.
	walkClearance = 1e-3
	// realPoleDDBelow is the |phase offset| in degrees below which the scan
	// beside real poles next to z = 1 re-evaluates in double-double; the
	// double solve's phase error there is at most ~1e-7° in the WSF2HP
	// tests and ~1e-15° for high-order loops with many slow real poles.
	realPoleDDBelow = 1e-2
	// clusterRadius is the distance from z = 1 within which complex poles
	// off the resonance band join the scan beside real poles there; the
	// pairs of rings of five to eight poles around z = 1 whose crossings the
	// pencil lost lie up to 1.6e-2 from it (S2RNHI).
	clusterRadius = 5e-2
	// strayRootDeg is the angle of L off the real axis, in degrees, past
	// which a pencil root of L − L~ is off the root of L it stands for.
	strayRootDeg = 1e-2
	// nyquistScanDDAbove is the distance of L from the negative real axis,
	// |L|·min(|f|, 1) with f the phase offset in radians, over the coefficient
	// noise above which the scan towards Nyquist keeps the double solve. In the
	// 6OPXWW tests and the high-order loops the double solve's error in L
	// stays below 0.22 times that noise.
	nyquistScanDDAbove = 1e4
)

func marginLoopDelay(sys *System) float64 {
	tau := ioDelayTotal(sys, 0, 0)
	if sys.LFT != nil {
		for _, t := range sys.LFT.Tau {
			tau += t
		}
	}
	if sys.IsDiscrete() && sys.Dt > 0 {
		tau *= sys.Dt
	}
	return tau
}

// extendMarginRange moves w by factor per decade while |L| approaches 1
// without crossing it, so crossovers set by gain rather than poles are kept.
func extendMarginRange(w, factor float64, logMag func(float64) float64) float64 {
	for range marginMaxExtendDecades {
		m0, m1 := logMag(w), logMag(w*factor)
		if math.IsNaN(m0) || math.IsNaN(m1) || math.IsInf(m0, 0) || math.IsInf(m1, 0) {
			break
		}
		if m0*m1 <= 0 {
			return w * factor
		}
		if math.Abs(m1) >= math.Abs(m0)-1e-3 {
			break
		}
		w *= factor
	}
	return w
}

func marginFrequencyRange(sys *System, eval *sisoEval) (float64, float64, error) {
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return 0, 0, err
	}
	wMin, wMax := autoFreqRange(sys, poles, nil)
	discrete := sys.IsDiscrete() && sys.Dt > 0
	tau := marginLoopDelay(sys)
	if tau > 0 {
		wMin = min(wMin, 0.1/tau)
		if !discrete {
			wMax = max(wMax, 10/tau)
		}
	}
	logMag := func(w float64) float64 { return math.Log(cmplx.Abs(eval.at(w))) }
	wMin = extendMarginRange(wMin, 0.1, logMag)
	if !discrete {
		wMax = extendMarginRange(wMax, 10, logMag)
	}

	return wMin, wMax, nil
}

func marginGrid(sys *System, eval *sisoEval) ([]float64, []complex128, error) {
	wMin, wMax, err := marginFrequencyRange(sys, eval)
	if err != nil {
		return nil, nil, err
	}
	tau := marginLoopDelay(sys)
	n := max(1000, int(100*math.Log10(wMax/wMin))+1)
	base := logspace(math.Log10(wMin), math.Log10(wMax), n)
	if tau > 0 {
		step := (math.Pi / 8) / tau
		nl := int(min((wMax-wMin)/step, float64(marginMaxDelayPoints)))
		for k := 1; k <= nl; k++ {
			base = append(base, wMin+float64(k)*step)
		}
		slices.Sort(base)
		base = slices.Compact(base)
	}
	for len(base) > 0 && base[len(base)-1] >= wMax {
		base = base[:len(base)-1]
	}
	base = append(base, wMax)

	omega := make([]float64, 0, len(base))
	resp := make([]complex128, 0, len(base))
	var split func(w0, w1 float64, h0, h1 complex128, depth int)
	split = func(w0, w1 float64, h0, h1 complex128, depth int) {
		if depth >= marginMaxRefineDepth || !marginNeedsSplit(h0, h1) {
			return
		}
		wm := geoMean(w0, w1)
		if !(wm > w0 && wm < w1) {
			return
		}
		hm := eval.at(wm)
		split(w0, wm, h0, hm, depth+1)
		omega = append(omega, wm)
		resp = append(resp, hm)
		split(wm, w1, hm, h1, depth+1)
	}
	prev := eval.at(base[0])
	omega = append(omega, base[0])
	resp = append(resp, prev)
	for _, w := range base[1:] {
		h := eval.at(w)
		split(omega[len(omega)-1], w, prev, h, 0)
		omega = append(omega, w)
		resp = append(resp, h)
		prev = h
	}
	return omega, resp, nil
}

func marginNeedsSplit(h0, h1 complex128) bool {
	a0, a1 := cmplx.Abs(h0), cmplx.Abs(h1)
	if a0 == 0 || a1 == 0 || math.IsNaN(a0+a1) || math.IsInf(a0+a1, 0) {
		return false
	}
	dPhase := wrapDegrees((cmplx.Phase(h1) - cmplx.Phase(h0)) * 180 / math.Pi)
	return math.Abs(dPhase) > 30 || math.Abs(20*math.Log10(a1/a0)) > 6
}

// wrapDegrees wraps x to (-180,180].
func wrapDegrees(x float64) float64 {
	return x - 360*math.Ceil((x-180)/360)
}

// phaseOffsetDeg is the phase of h from −180°, in (−180, 180]. It is taken
// as arg(−h): adding 180 to arg h rounds the offset to ulp(360) ≈ 6e-14°,
// and where the phase is that flat, beside a pair 1 ± jε, the crossing
// moves by 1e-6 relative.
func phaseOffsetDeg(h complex128) float64 {
	return wrapDegrees(cmplx.Phase(-h) * 180 / math.Pi)
}

// crossing is a level crossing on segment idx of a sampled curve, at
// fraction frac of the segment and interpolated frequency w.
type crossing struct {
	idx  int
	frac float64
	w    float64
}

// findCrossings finds where vals passes level between samples. A sample
// exactly at level counts once: on the segment it ends, or on the first.
func findCrossings(omega, vals []float64, level float64) []crossing {
	var result []crossing
	for k := 0; k < len(vals)-1; k++ {
		a := vals[k] - level
		b := vals[k+1] - level
		if math.IsInf(a, 0) || math.IsInf(b, 0) || !signCrosses(a, b, k) {
			continue
		}
		result = append(result, interpCrossing(omega, k, a, b))
	}
	return result
}

// phaseCrossings finds where phase passes target (mod 360). A sign change of
// the wrapped offset with a jump near 360 is the opposite wrap, not a crossing.
func phaseCrossings(omega, phase []float64, target float64) []crossing {
	var result []crossing
	for k := 0; k < len(phase)-1; k++ {
		a := wrapDegrees(phase[k] - target)
		b := wrapDegrees(phase[k+1] - target)
		if signCrosses(a, b, k) && math.Abs(a-b) < 180 {
			result = append(result, interpCrossing(omega, k, a, b))
		}
	}
	return result
}

func signCrosses(a, b float64, k int) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return false
	}
	return a*b < 0 || (b == 0 && a != 0) || (a == 0 && k == 0)
}

// interpCrossing interpolates linearly in log omega, or in omega when the
// segment starts at 0.
func interpCrossing(omega []float64, k int, a, b float64) crossing {
	frac := 0.0
	if a != b {
		frac = a / (a - b)
	}
	w0, w1 := omega[k], omega[k+1]
	w := w0 + frac*(w1-w0)
	if w0 > 0 {
		w = math.Exp(math.Log(w0) + frac*(math.Log(w1)-math.Log(w0)))
	}
	return crossing{idx: k, frac: frac, w: w}
}

func refineCrossing(wLo, wHi float64, evalFn func(float64) float64) float64 {
	return bisectCrossing(wLo, wHi, evalFn(wLo), 64, evalFn)
}

func bisectCrossing(wLo, wHi, fLo float64, steps int, evalFn func(float64) float64) float64 {
	for range steps {
		wMid := geoMean(wLo, wHi)
		if !(wMid > min(wLo, wHi) && wMid < max(wLo, wHi)) {
			break
		}
		fMid := evalFn(wMid)
		if fLo*fMid <= 0 {
			wHi = wMid
		} else {
			wLo = wMid
			fLo = fMid
		}
	}
	return geoMean(wLo, wHi)
}

// ulpTol widens tol for a bisected sign change of f at c to what one
// rounding step of c moves f by, measured as four times the mean step over
// ±64 ulps, capped at limit. Beside a resonance with ζ ≲ 1e-7, f moves by more
// than tol per ulp, so no float c meets tol: about 8e-14/ζ degrees. A jump J
// of f, as across the ±180 wrap or an undamped pole, gives J/32 whatever the
// limit; a limit of 1e-3 rejects it, one above J/32 relies on |f| at the jump.
func ulpTol(c float64, f func(float64) float64, tol, limit float64) float64 {
	u := math.Nextafter(c, math.Inf(1)) - c
	step := math.Abs(f(c+64*u)-f(c-64*u)) / 128
	if !(step < math.Inf(1)) {
		return tol
	}
	return max(tol, min(4*step, limit))
}

func phaseMarginDeg(h complex128) float64 {
	pm := 180 + cmplx.Phase(h)*180/math.Pi
	if pm > 180 {
		pm -= 360
	}
	return pm
}

// AllMargin computes every gain and phase crossover of the SISO loop sys, as
// MATLAB allmargin (https://www.mathworks.com/help/control/ref/dynamicsystem.allmargin.html).
// For delay-free loops, and for discrete loops whose delays are powers of z,
// the crossovers are boundary eigenvalues of pencils built from the
// realization (the Hamiltonian pencil of |L| = 1, as in the H∞ norm, and the
// system pencil of L − L~), refined on the exact state-space response, so no
// frequency grid can miss them and high-order loops lose none to
// transfer-function round-off. Descriptor loops are supported. For SISO
// loops of order up to 24 (explicit after the states that cannot reach
// the loop are dropped; descriptor, singular E included, as stored), the
// phase and gain crossovers, and the margins at every crossover, are those
// of the stored model exactly, from its transfer function as integer
// polynomials, each phase crossover the float
// its root rounds to (for discrete loops within a few ulps, ω = 2·atan(·)/Ts
// being formed in float64), each gain crossover within 1e-9 of its root
// (the float it rounds to where two lie within an ulp). A discrete
// crossover just below the exact Nyquist frequency that rounds to
// fl(π)/Ts is reported there. A phase crossover there and a distinct
// one at Nyquist retain their separate gain margins. Where float64 cannot resolve a margin (two
// gain crossovers at one float ω) or a crossover (the exact polynomial's
// roots not separated, or subnormal), or a gain crossover lies above
// math.MaxFloat64, the result is ErrAccuracyUnverified.
// Beyond that scope (order above 24, or data whose exact binary scaling is
// too wide), the pencil search's crossovers and margins are returned with
// ErrAccuracyUnverified: it does not prove it found every crossover.
// Continuous delays keep |L(jω)| rational, so gain crossovers stay exact;
// for continuous input or output delays, split the phase search at turns
// of the total phase and axes of the rational part when its polynomials
// are available. The search has a finite horizon. If a full sweep to
// that horizon would exceed the delay grid limit, the estimate comes
// with ErrAccuracyUnverified. Continuous internal delays use an adaptive
// frequency grid for both kinds of crossing. A loop
// whose gain stays at 1 or whose phase stays at −180° has no isolated
// crossings and reports none; ω = 0 is never reported.
func AllMargin(sys *System) (*AllMarginResult, error) {
	return allMarginChecked(sys, true)
}

// allMarginChecked is AllMargin, with descriptor loops in the exact scope
// only when descriptor is set.
func allMarginChecked(sys *System, descriptor bool) (*AllMarginResult, error) {
	if _, err := newSISOLoopModel(sys, "AllMargin"); err != nil {
		return nil, err
	}
	res, err := allMargin(sys, descriptor)
	if errors.Is(err, errOutsideExact) {
		return res, fmt.Errorf("AllMargin: %w", err)
	}
	if err != nil {
		return nil, fmt.Errorf("AllMargin: %w", err)
	}
	return res, nil
}

func allMargin(sys *System, descriptor bool) (*AllMarginResult, error) {
	loop, err := newRationalLoop(sys)
	if errors.Is(err, ErrContinuousInternalDelay) {
		loop = nil
	} else if err != nil {
		return nil, err
	}
	res := &AllMarginResult{}
	var eval *sisoEval
	var overflow, beyond, outside error
	if loop != nil {
		loop.descriptorExact = descriptor
		eval = loop.eval
		if res.GainCrossFreqs, err = loop.gainCrossings(1); err != nil {
			return nil, err
		}
		static := loop.staticCore()
		if _, ok := loop.crossingCounter(); static {
			res.GainCrossFreqs = nil
		} else if !ok {
			outside = fmt.Errorf("gain %w", errOutsideExact)
		}
		if loop.gainBeyondFloat() {
			beyond = errGainBeyondFloat
		}
		if !loop.delayed {
			if res.PhaseCrossFreqs, err = loop.phaseCrossings(); err != nil && !errors.Is(err, errPhaseOverflow) && !errors.Is(err, errPhaseUnresolved) {
				return nil, err
			}
			overflow = err
			if static && !loop.eval.sys.HasDelay() {
				res.PhaseCrossFreqs, overflow = nil, nil
			} else if loop.exactPhaseCounter() == nil {
				outside = fmt.Errorf("phase %w", errOutsideExact)
			}
		}
	} else if eval, err = newSISOEval(sys); err != nil {
		return nil, err
	}
	if loop != nil && loop.delayed && loop.corePolys() != nil {
		eval.extended = true
		_, top, err := marginFrequencyRange(sys, eval)
		eval.extended = false
		if err != nil {
			return nil, err
		}
		p := delayedPhase{phaseCounter: loop.corePolys().phaseCounter(), tau: ioDelaySum(sys, 0, 0)}
		if !p.search(top, res) {
			outside = fmt.Errorf("delayed loop %w", errOutsideExact)
		}
	} else if loop == nil || loop.delayed {
		// Next to an origin pole cluster the double solve fails off every
		// pole; the grid walk needs the double-double response there.
		eval.extended = true
		gain, phase, err := gridMarginCrossings(sys, eval, loop == nil)
		eval.extended = false
		if err != nil {
			return nil, err
		}
		if loop == nil {
			res.GainCrossFreqs = gain
		}
		res.PhaseCrossFreqs = phase
	}
	// Beside a pair 1 ± jε the double solve's |L| is off by up to ~1e-5.
	eval.extended, eval.exact = loop != nil, loop != nil
	var pc *phaseCounter
	if loop != nil && !loop.delayed {
		pc = loop.exactPhaseCounter()
	}
	var unresolved error
	if res.PhaseMargins == nil {
		for i, w := range res.GainCrossFreqs {
			if pc != nil {
				if i > 0 && w == res.GainCrossFreqs[i-1] || i+1 < len(res.GainCrossFreqs) && w == res.GainCrossFreqs[i+1] {
					unresolved = errMarginValue
				} else if v, ok := pc.phaseMargin(w); ok {
					res.PhaseMargins = append(res.PhaseMargins, v)
					continue
				}
				unresolved = errMarginValue
			}
			res.PhaseMargins = append(res.PhaseMargins, phaseMarginDeg(eval.at(w)))
		}
	}
	if res.GainMargins == nil {
		for i, w := range res.PhaseCrossFreqs {
			nyquist := loop != nil && loop.discrete() && w == loop.nyquist()
			if pc != nil {
				gm, ok := 0.0, false
				switch {
				case loop.phaseExact && i < len(pc.roots):
					gm, ok = pc.rootGainMargin(i)
				case nyquist:
					gm, ok = pc.nyquistCrossing()
				default:
					gm, ok = pc.gainMargin(w)
				}
				if ok {
					res.GainMargins = append(res.GainMargins, gm)
					continue
				}
				unresolved = errMarginValue
			}
			h := eval.at(w)
			if nyquist {
				if hn, _, _, ok := loop.nyquistResponse(); ok {
					h = hn
				}
			}
			res.GainMargins = append(res.GainMargins, -20*math.Log10(cmplx.Abs(h)))
		}
	}
	eval.extended, eval.exact = false, false
	if overflow == nil {
		overflow = cmp.Or(unresolved, beyond)
	}
	exact := pc != nil && unresolved == nil && loop.phaseExact && loop.exactShown == 1
	if err := eval.checkSkipped(); err != nil && !exact {
		return nil, err
	}
	return res, cmp.Or(outside, overflow)
}

// errOutsideExact marks crossings, and margins at them, from the
// frequency search outside the exact polynomials' scope (a structural core
// or descriptor realization of order above marginCountMaxOrder, or data
// whose binary scaling exceeds their cap): the search can neither prove
// that it found every crossing nor that each lies on one. AllMargin and
// Margin return its result with it.
var errOutsideExact = fmt.Errorf("crossings from a frequency search outside the exact scope: %w", ErrAccuracyUnverified)

// gridMarginCrossings searches an adaptive grid of a continuous delayed loop
// for phase crossovers, and for gain crossovers when withGain is set.
func gridMarginCrossings(sys *System, eval *sisoEval, withGain bool) (gain, phase []float64, err error) {
	omega, resp, err := marginGrid(sys, eval)
	if err != nil {
		return nil, nil, err
	}
	magDB := make([]float64, len(omega))
	phaseDeg := make([]float64, len(omega))
	for k, h := range resp {
		magDB[k] = 20 * math.Log10(cmplx.Abs(h))
		phaseDeg[k] = finitePhaseDeg(h)
	}
	if withGain {
		for _, c := range findCrossings(omega, magDB, 0.0) {
			w := refineCrossing(omega[c.idx], omega[c.idx+1], func(w float64) float64 {
				return 20 * math.Log10(cmplx.Abs(eval.at(w)))
			})
			if math.Abs(20*math.Log10(cmplx.Abs(eval.at(w)))) <= 1e-2 {
				gain = append(gain, w)
			}
		}
	}
	for _, c := range phaseCrossings(omega, phaseDeg, -180.0) {
		w := refineCrossing(omega[c.idx], omega[c.idx+1], func(w float64) float64 {
			return wrapDegrees(finitePhaseDeg(-eval.at(w)))
		})
		if math.Abs(phaseOffsetDeg(eval.at(w))) <= 1 {
			phase = append(phase, w)
		}
	}
	return gain, phase, nil
}

// finitePhaseDeg is arg h in degrees, or NaN where h is infinite: the pole
// limit's sample beside an origin cluster has no phase, and its arg ±45° or
// ±135° paired with a neighbour within 180° of it reads as a crossing (G7VBK5).
func finitePhaseDeg(h complex128) float64 {
	if cmplx.IsInf(h) {
		return math.NaN()
	}
	return cmplx.Phase(h) * 180 / math.Pi
}

// Margin returns the gain margin closest to 0 dB and the phase margin
// closest to 0° of the SISO loop sys with their crossover frequencies, like
// MATLAB [Gm,Pm,Wcg,Wcp] = margin(sys) with Gm in dB; see AllMargin for the
// crossover search. Where MATLAB reports NaN for a missing crossover
// frequency, GainCrossover and PhaseCrossover report ok = false. Beyond
// AllMargin's exact scope the pick from the search's crossovers is
// returned with ErrAccuracyUnverified.
func Margin(sys *System) (*MarginResult, error) {
	if _, err := newSISOLoopModel(sys, "Margin"); err != nil {
		return nil, err
	}
	all, err := allMargin(sys, true)
	if errors.Is(err, errOutsideExact) {
		return pickMargins(all), fmt.Errorf("Margin: %w", err)
	}
	if errors.Is(err, errPhaseOverflow) {
		if m := pickMargins(all); m.hasPhaseCross && math.Abs(m.GainMargin) < overflowDB {
			return m, nil
		}
	}
	if err != nil {
		return nil, fmt.Errorf("Margin: %w", err)
	}
	return pickMargins(all), nil
}

// pickMargins selects, as MATLAB margin
// (https://www.mathworks.com/help/control/ref/dynamicsystem.margin.html),
// the gain margin closest to 0 dB and the phase margin closest to 0°, each
// with its frequency; the lower frequency wins a tie.
func pickMargins(all *AllMarginResult) *MarginResult {
	result := &MarginResult{}
	result.GainMargin, result.phaseCrossover, result.hasPhaseCross = selectMargin(all.GainMargins, all.PhaseCrossFreqs)
	result.PhaseMargin, result.gainCrossover, result.hasGainCross = selectMargin(all.PhaseMargins, all.GainCrossFreqs)
	return result
}

func selectMargin(margins, freqs []float64) (m, w float64, ok bool) {
	m = math.Inf(1)
	for i, v := range margins {
		if !ok || math.Abs(v) < math.Abs(m) {
			m, w, ok = v, freqs[i], true
		}
	}
	return m, w, ok
}

// Bandwidth returns the first frequency where the gain of the SISO model sys
// drops dbDrop dB below its DC value, as MATLAB bandwidth(sys,dbdrop)
// (https://www.mathworks.com/help/control/ref/dynamicsystem.bandwidth.html);
// dbDrop = 0 selects MATLAB's default −3. Without continuous internal delays
// it is the smallest boundary eigenvalue of the Hamiltonian pencil of
// |L| = g, refined on the exact response; with them, the first crossing on
// an adaptive frequency grid. A pole within rounding of DC with a finite DC
// gain has its crossing there, on the double-double response. Where the
// pencil cannot place a dip below the threshold past DC, two crossings of
// the same sign at either end, the first crossing comes from a log scan of
// the double-double response from the frequency below which a bound on the
// DC moments keeps it within a quarter of its margin of the DC value: when
// the threshold sits in the pencil's coefficient noise (a DC gain far below
// D), when polish rejects a pencil root, or when the DC gain cancels its
// realization's terms to below 1e-2 of their size, as beside a k-fold zero
// at DC cancelled by D. A DC margin within the double-double noise there
// returns ErrAccuracyUnverified; a dip not unimodal within two scan steps,
// or one past the response's rise above twice its DC value, is outside the
// scan. It returns +Inf when the gain never drops that far, as for a DC
// gain of 0 (MATLAB's high-pass result). An infinite DC
// gain (an integrator) puts the threshold at ∞, so the bandwidth is
// undefined rather than +Inf; python-control returns NaN, which the Go error
// rule maps to ErrInvalidArgument. A dbDrop that is not a finite negative
// scalar also returns ErrInvalidArgument; a model without inputs or outputs returns
// ErrDimensionMismatch and a MIMO model ErrNotSISO, as MATLAB rejects it.
// When DCGain returns its value with ErrAccuracyUnverified, the bandwidth is
// that of the returned DC gain and comes with the same error; a DC gain that
// leaves it undefined returns the error above instead.
func Bandwidth(sys *System, dbDrop float64) (float64, error) {
	if dbDrop == 0 {
		dbDrop = -3
	}
	if !(dbDrop < 0) || math.IsInf(dbDrop, -1) {
		return 0, fmt.Errorf("Bandwidth: dbDrop must be a finite negative scalar, got %g: %w", dbDrop, ErrInvalidArgument)
	}
	if err := requireFiniteSystem("Bandwidth", sys); err != nil {
		return 0, err
	}
	if _, m, p := sys.Dims(); m == 0 || p == 0 {
		return 0, fmt.Errorf("Bandwidth: model has no inputs or no outputs: %w", ErrDimensionMismatch)
	}
	if _, err := newSISOLoopModel(sys, "Bandwidth"); err != nil {
		return 0, err
	}
	dcGain, err := sys.DCGain()
	if err != nil && !(dcGain != nil && errors.Is(err, ErrAccuracyUnverified)) {
		return 0, fmt.Errorf("Bandwidth: %w", err)
	}
	bw, berr := bandwidth(sys, dcGain.At(0, 0), dbDrop, err == nil)
	if berr != nil {
		return 0, fmt.Errorf("Bandwidth: %w", berr)
	}
	if err != nil {
		return bw, fmt.Errorf("Bandwidth: %w", err)
	}
	return bw, nil
}

// A power-of-two change of external units leaves the bandwidth unchanged.
// Recompute a certified DC gain after scaling to recover bits rounded away
// in the subnormal range. At large gain, avoid overflow in the pencil
// and DC error bound. With a DC warning, keep the supplied reference level.
func bandwidthUnits(sys *System, dc float64, certified bool) (*System, float64, error) {
	scaled := sys.Copy()
	var d21, d12 *mat.Dense
	if scaled.LFT != nil {
		d21, d12 = scaled.LFT.D21, scaled.LFT.D12
	}
	exponent := func(ms ...*mat.Dense) int {
		var peak float64
		for _, m := range ms {
			if m != nil {
				peak = max(peak, maxAbsDense(m))
			}
		}
		if peak == 0 {
			return -1074
		}
		_, e := math.Frexp(peak)
		return e
	}
	eb, ec := exponent(scaled.B, d21), exponent(scaled.C, d12)
	_, edc := math.Frexp(dc)
	k := min(-edc, 1024-exponent(scaled.D), 2048-eb-ec)
	if k == 0 {
		return nil, 0, fmt.Errorf("cannot scale the bandwidth level into range: %w", ErrAccuracyUnverified)
	}
	// Split the shift between the external ports. Downscaling must
	// preserve every entry, including weak paths in the delay loop.
	b := min(max((k+ec-eb)/2, min(0, k)), max(0, k))
	scale := func(e int, ms ...*mat.Dense) bool {
		for _, m := range ms {
			if m == nil || e == 0 {
				continue
			}
			a := m.RawMatrix()
			for i := range a.Rows {
				row := a.Data[i*a.Stride : i*a.Stride+a.Cols]
				for j, x := range row {
					v, ok := scaledExact(x, e)
					if !ok {
						return false
					}
					row[j] = v
				}
			}
		}
		return true
	}
	if !scale(b, scaled.B, d21) || !scale(k-b, scaled.C, d12) || !scale(k, scaled.D) {
		return sys, dc, nil
	}
	if !certified || k < 0 {
		return scaled, math.Ldexp(dc, k), nil
	}
	gain, err := scaled.DCGain()
	if err != nil {
		return nil, 0, err
	}
	return scaled, gain.At(0, 0), nil
}

// bandwidth is Bandwidth for the DC gain dc, which DCGain returned with a
// nil error when certified is set: a certified zero is the model's exact
// gain (UP7H7O, OECG2I, KQVXXL).
func bandwidth(sys *System, dc, dbDrop float64, certified bool) (float64, error) {
	dcMag := math.Abs(dc)
	if dcMag == 0 {
		return math.Inf(1), nil
	}
	if math.IsNaN(dcMag) || math.IsInf(dcMag, 0) {
		return 0, fmt.Errorf("DC gain is %g, bandwidth undefined: %w", dc, ErrInvalidArgument)
	}
	threshold := 20*math.Log10(dcMag) + dbDrop
	gamma := math.Pow(10, threshold/20)
	const normal = 0x1p-1022
	if dcMag < normal || dcMag < 0.5 && gamma < normal || gamma >= 0x1p512 {
		var err error
		sys, dc, err = bandwidthUnits(sys, dc, certified)
		if err != nil {
			return 0, err
		}
		dcMag = math.Abs(dc)
		threshold = 20*math.Log10(dcMag) + dbDrop
		gamma = math.Pow(10, threshold/20)
		if !(gamma >= normal && isFinite(gamma)) {
			return 0, fmt.Errorf("bandwidth level outside normal range: %w", ErrAccuracyUnverified)
		}
	}

	loop, err := newRationalLoop(sys)
	if err != nil && !errors.Is(err, ErrContinuousInternalDelay) {
		return 0, err
	}
	if err == nil {
		loop.firstCrossing = true
		if certified && loop.eval.sys == sys && !newDescriptorPolicy(sys).isDescriptor() {
			loop.dcGain, loop.dcDone, loop.dcOK = dcMag, true, true
		}
		if bw, err, ok := loop.coarsePencilBandwidth(dc, dbDrop, certified); ok {
			return bw, err
		}
		// A finite DC gain with a response snapped to +Inf at DC is a pole
		// within rounding of DC: the snap covers the crossing, so the search
		// reads the response in double-double, where it agrees with DCGain.
		// So does a response read below the threshold at DC itself: the DC
		// gain cancels below the double evaluation's rounding (HUUZRO).
		// Where that solve fails, as beside poles within 1e-14 of DC in a
		// permuted-triangular A, it is repeated on ddFallbackSystem (HKBAQT).
		if h, ok := loop.eval.try(0); !ok || cmplx.IsInf(h) || cmplx.Abs(h) < gamma {
			loop.eval.exact, loop.eval.exactFallback = true, true
		}
		ws, err := loop.gainCrossings(gamma)
		if err != nil {
			return 0, err
		}
		if loop.eval.err != nil {
			return 0, loop.eval.err
		}
		bw := math.Inf(1)
		if len(ws) > 0 {
			bw = ws[0]
		}
		return loop.dipCheckedBandwidth(gamma, bw), nil
	}

	omega, err := sys.DefaultFrequencyGrid(1000)
	if err != nil {
		return 0, err
	}
	if len(omega) == 0 {
		return math.Inf(1), nil
	}
	eval, err := newSISOEval(sys)
	if err != nil {
		return 0, err
	}
	gainDB := func(w float64) float64 {
		if g := cmplx.Abs(eval.at(w)); g > 0 {
			return 20 * math.Log10(g)
		}
		return -1000
	}
	for range 12 {
		if gainDB(omega[0]) >= threshold {
			break
		}
		omega = append([]float64{omega[0] / 10}, omega...)
	}
	magDB := make([]float64, len(omega))
	for k, w := range omega {
		magDB[k] = gainDB(w)
	}
	if eval.err != nil {
		return 0, eval.err
	}
	if magDB[0] < threshold {
		return 0, fmt.Errorf("gain stays %g dB below DC down to ω=%g: %w", magDB[0]-threshold-dbDrop, omega[0], ErrInvalidArgument)
	}
	crossings := findCrossings(omega, magDB, threshold)
	if len(crossings) == 0 {
		return math.Inf(1), nil
	}
	c := crossings[0]
	w := refineCrossing(omega[c.idx], omega[c.idx+1], func(w float64) float64 {
		return gainDB(w) - threshold
	})
	if eval.err != nil {
		return 0, eval.err
	}
	return w, nil
}

// DiskMargin computes the balanced (skew σ = 0) disk margin of the SISO loop
// sys, the default of MATLAB diskmargin
// (https://www.mathworks.com/help/robust/ref/dynamicsystem.diskmargin.html).
// It is DiskMarginSkew(sys, 0): αmax = 1/‖S − 1/2‖∞, GainMargin
// [(2−α)/(2+α), (2+α)/(2−α)] and PhaseMargin 2·atan(α/2).
func DiskMargin(sys *System) (*DiskMarginResult, error) {
	if _, err := newSISOLoopModel(sys, "DiskMargin"); err != nil {
		return nil, err
	}
	res, err := diskMargin(sys, 0)
	if err != nil {
		return nil, fmt.Errorf("DiskMargin: %w", err)
	}
	return res, nil
}

// DiskMarginSkew computes the disk margin of the SISO loop sys for the skew
// sigma, as MATLAB diskmargin(L, sigma). The loop tolerates every
// multiplicative gain and phase variation F = (1 + α(1−σ)/2·δ)/(1 − α(1+σ)/2·δ)
// with |δ| < 1 and α < αmax = 1/‖S + (σ−1)/2‖∞, S = 1/(1+L). σ = 0 balances
// gain increase and decrease, σ > 0 favours increase, and σ = 1 gives the
// sensitivity-based margin αmax = 1/‖S‖∞. GainMargin and PhaseMargin are the
// real-axis intercepts and the unit-circle extent of the F disk, as MATLAB
// dm2gm; a negative lower intercept is reported as 0. An unstable closed
// loop gives Alpha 0, GainMargin [1 1] and PhaseMargin 0, as MATLAB
// diskmargin does.
//
// Discrete loop delays are absorbed exactly. For continuous loops with delays
// closed-loop stability comes from a Nyquist encirclement count of 1+L on a
// delay-aware adaptive frequency grid, and the peaks from the exact frequency
// response, certified between grid samples to 1e-9 relative; see
// delayLoop.nyquist for the resolution limits. With direct feedthrough the
// limit as ω → ∞ is the sup over the high-frequency limit set of L, from the
// delay H∞ peak of S + c. Loops whose internal delays
// form a feedback cycle return ErrContinuousInternalDelay; loops whose
// high-frequency gain may reach 1 (neutral type), whose delay grid or peak
// certification would exceed 2^21 points, or whose encirclement count does
// not resolve return ErrDelayUnsupported. Descriptor loops return
// ErrDescriptorUnsupported, as HinfNorm does.
func DiskMarginSkew(sys *System, sigma float64) (*DiskMarginResult, error) {
	if err := requireFinite("DiskMarginSkew", "skew", sigma); err != nil {
		return nil, err
	}
	if _, err := newSISOLoopModel(sys, "DiskMarginSkew"); err != nil {
		return nil, err
	}
	res, err := diskMargin(sys, sigma)
	if err != nil {
		return nil, fmt.Errorf("DiskMarginSkew: %w", err)
	}
	return res, nil
}

func diskMargin(sys *System, sigma float64) (*DiskMarginResult, error) {
	shift := (sigma - 1) / 2
	if sys.IsContinuous() && sys.HasDelay() {
		return diskMarginDelayed(sys, sigma, shift)
	}

	eye, err := newGain(mat.NewDense(1, 1, []float64{1}), sys.Dt)
	if err != nil {
		return nil, err
	}
	S, err := Feedback(eye, sys, -1)
	if err != nil {
		return nil, fmt.Errorf("cannot form sensitivity: %w", err)
	}
	Ms, wMs, err := HinfNorm(S)
	if err != nil {
		return nil, err
	}
	if math.IsInf(Ms, 1) {
		return unstableDiskMargin(sigma), nil
	}
	peak, wPeak := Ms, wMs
	if shift != 0 {
		c, err := newDerivedGain(mat.NewDense(1, 1, []float64{shift}), sys.Dt)
		if err != nil {
			return nil, err
		}
		Sc, err := Parallel(S, c)
		if err != nil {
			return nil, fmt.Errorf("cannot form shifted sensitivity: %w", err)
		}
		if peak, wPeak, err = HinfNorm(Sc); err != nil {
			return nil, err
		}
	}
	return diskMarginFromPeak(sigma, peak, wPeak, Ms, wMs), nil
}

func unstableDiskMargin(sigma float64) *DiskMarginResult {
	return &DiskMarginResult{
		Alpha:           0,
		Skew:            sigma,
		GainMargin:      [2]float64{1, 1},
		GainMarginDB:    [2]float64{0, 0},
		PhaseMargin:     0,
		PeakSensitivity: math.Inf(1),
	}
}

func diskMarginDelayed(sys *System, sigma, shift float64) (*DiskMarginResult, error) {
	loop, err := delayLoopFromSystem(sys, "delay loop")
	if err != nil {
		return nil, err
	}
	stable, peaks, err := loop.sensitivityPeaks(0, shift)
	if err != nil {
		return nil, err
	}
	if !stable {
		return unstableDiskMargin(sigma), nil
	}
	return diskMarginFromPeak(sigma, peaks[1].peak, peaks[1].w, peaks[0].peak, peaks[0].w), nil
}

func diskMarginFromPeak(sigma, peak, wPeak, Ms, wMs float64) *DiskMarginResult {
	alpha := 1 / peak
	gm, pm := diskGainPhaseMargin(alpha, sigma)
	return &DiskMarginResult{
		Alpha:           alpha,
		Skew:            sigma,
		GainMargin:      gm,
		GainMarginDB:    [2]float64{20 * math.Log10(gm[0]), 20 * math.Log10(gm[1])},
		PhaseMargin:     pm,
		PeakSensitivity: Ms,
		frequency:       wPeak,
		peakFreq:        wMs,
		stable:          true,
	}
}

// diskGainPhaseMargin returns the gain interval and phase arc around 1
// covered by the image of the unit disk under
// F(δ) = (1 + aδ)/(1 − bδ), a = α(1−σ)/2, b = α(1+σ)/2, as MATLAB dm2gm.
// F is increasing on real δ, so the interval runs from F(−1) to F(1) unless
// the pole δ = 1/b lies in [−1, 1]. e^{jθ} is in the image when
// |e^{jθ}−1| ≤ |a + b·e^{jθ}|, i.e. 2(1+ab)·cosθ ≥ 2 − a² − b².
func diskGainPhaseMargin(alpha, sigma float64) (gm [2]float64, pm float64) {
	if math.IsInf(alpha, 1) {
		return [2]float64{0, math.Inf(1)}, 180
	}
	a, b := alpha*(1-sigma)/2, alpha*(1+sigma)/2
	gm = [2]float64{0, math.Inf(1)}
	if b > -1 {
		gm[0] = max((1-a)/(1+b), 0)
	}
	if b < 1 {
		gm[1] = (1 + a) / (1 - b)
	}
	pm = 180
	if 1+a*b > 0 {
		pm = math.Acos(max(-1, min(1, (2-a*a-b*b)/(2*(1+a*b))))) * 180 / math.Pi
	}
	return gm, pm
}

// rationalLoop is the finite-dimensional part of a SISO loop, whose
// unit-gain and real-axis crossings are boundary eigenvalues of pencils built
// from its realization, as for MATLAB allmargin on LTI models. Discrete
// delays are absorbed as states. A continuous loop delay leaves |L(jω)|
// rational but not angle(L), so delayed reports that only gain crossings are
// exact.
type rationalLoop struct {
	n          int
	a, b, c, e []float64
	d          float64
	dt         float64
	delayed    bool
	eval       *sisoEval
	// absorbed is the discrete loop with its delays absorbed as states, for
	// L at z = −1, where e^{−jkπ} = (−1)^k sets the sign.
	absorbed *System
	// real is the balanced realization of the I/O normalisation of the
	// loop (ioNormalised) for the pencil of L − L~, whose roots it keeps;
	// nil where the loop needs none.
	real *pencilRealization
	// poles caches resonancePoles for the gain and phase searches of one loop.
	poles *resonancePoleSet
	// gainRejected records that the last gainCrossings rejected a pencil
	// root in polish, for Bandwidth's scan below its first crossing.
	gainRejected bool
	// firstCrossing marks Bandwidth's search, which reports only the first
	// crossing from DC, so endCrossings may skip unresolved responses
	// above the dc rounding disk to reach one inside it (diskScan).
	firstCrossing bool
	// pairExact is the gain search's exactGainLog, for polish's pair of
	// crossings (exactPair).
	pairExact func(float64) (float64, bool)
	// dcGain caches certifiedDC.
	dcGain       float64
	dcDone, dcOK bool
	// dcInf is the exact DC limit's pole at DC (exactDCGainLimitChecked),
	// |L| above every level there.
	dcInf bool
	// gamma is the level of the gain search in progress.
	gamma float64
	// core caches exactCore.
	core     *System
	coreDone bool
	// exactFailed is the last level whose exact crossings did not resolve;
	// exactShown the last whose crossings the exact count confirmed.
	exactFailed, exactShown float64
	// phaseExact: the phase crossings are those of the exact phase
	// polynomial.
	phaseExact bool
	// descriptorExact takes a descriptor loop into the exact polynomials'
	// scope (AllMargin's search; Bandwidth keeps its own).
	descriptorExact bool
	// counter caches crossingCounter at counterGamma.
	counter      *crossingCounter
	counterGamma float64
	// gainPolys caches corePolys.
	gainPolys *loopPolys
	polysDone bool
	// phase caches exactPhaseCounter.
	phase     *phaseCounter
	phaseDone bool
}

type resonancePoleSet struct{ pairs, reals, cluster []float64 }

// pencilRealization is the balanced (A, B, C, E) a boundary pencil is built
// from, E the identity for explicit models.
type pencilRealization struct{ a, b, c, e []float64 }

func newPencilRealization(sys *System, n int) *pencilRealization {
	br := newBalancedRealization(sys, n, 1, 1)
	pr := &pencilRealization{a: br.a, b: br.b, c: br.c, e: br.e}
	if pr.e == nil {
		pr.e = make([]float64, n*n)
		for i := range n {
			pr.e[i*n+i] = 1
		}
	}
	return pr
}

// ref is the largest magnitude of A and E.
func (pr *pencilRealization) ref() float64 {
	var ref float64
	for i := range pr.a {
		ref = max(ref, math.Abs(pr.a[i]), math.Abs(pr.e[i]))
	}
	return ref
}

// newRationalLoop fails with ErrContinuousInternalDelay when sys has
// continuous internal delays, for which no finite-dimensional form exists.
func newRationalLoop(sys *System) (*rationalLoop, error) {
	fsys, err := finiteDimensionalModel(sys, "margin")
	if err != nil {
		return nil, err
	}
	r := &rationalLoop{dt: fsys.Dt}
	if r.eval, err = newSISOEval(fsys); err != nil {
		return nil, err
	}
	fd := fsys
	if fsys.IsDiscrete() {
		if fd, err = fsys.absorbDelay(); err != nil {
			return nil, err
		}
		r.absorbed = fd
	} else {
		r.delayed = ioDelayTotal(fsys, 0, 0) != 0
	}
	r.n, _, _ = fd.Dims()
	pr := newPencilRealization(fd, r.n)
	r.a, r.b, r.c, r.e = pr.a, pr.b, pr.c, pr.e
	if io := ioNormalised(fd); io != nil && fd.D.At(0, 0) == 0 {
		r.real = newPencilRealization(io.sys, r.n)
	}
	r.d = fd.D.At(0, 0)
	return r, nil
}

func (r *rationalLoop) discrete() bool { return r.dt > 0 }

func (r *rationalLoop) nyquist() float64 { return math.Pi / r.dt }

// nyquistResponse is L at z = −1 exactly, in double-double, with the noise
// bounds of ddSISOResponseNoise. frequencyPoint(π/Dt) lies at z = −1 +
// 1.2e-16j, where L′(−1)·1.2e-16j outweighs an L(−1) ≲ 1e-16·|L′(−1)|, as
// beside a (z+1) cluster, and sets both phase and |L|.
func (r *rationalLoop) nyquistResponse() (h complex128, solve, coeffs float64, ok bool) {
	r.eval.ddSolves++
	return ddSISOResponseNoise(r.absorbed, pointAt(-1))
}

// gainCandidates returns approximate ω > 0 where |L| = gamma: boundary
// eigenvalues of the system pencil of L~·L/γ² − 1, with L~(s) = L(−s)ᵀ, or
// L(1/z)ᵀ when discrete. Over [x; p; u] it is, continuous,
//
//	s·diag(E, Eᵀ, 0) − [A 0 B; −cᵀc −Aᵀ −cᵀd; d·c Bᵀ d²−1]
//
// and discrete
//
//	z·[E 0 0; 0 Aᵀ 0; 0 −Bᵀ 0] − [A 0 B; −cᵀc Eᵀ −cᵀd; d·c 0 d²−1]
//
// with c = C/γ and d = D/γ. For γ = 1 the continuous pencil is the
// Hamiltonian pencil of the H∞ norm test.
func (r *rationalLoop) gainCandidates(gamma float64) ([]float64, error) {
	n := r.n
	N := 2*n + 1
	m, k := make([]float64, N*N), make([]float64, N*N)
	u := 2 * n
	d := r.d / gamma
	bs, cs := ioScale(r.b, r.c, gamma)
	for i := range n {
		ci := r.c[i] * cs
		for j := range n {
			m[i*N+j] = r.a[i*n+j]
			m[(n+i)*N+j] = -ci * r.c[j] * cs
			k[i*N+j] = r.e[i*n+j]
			if r.discrete() {
				m[(n+i)*N+n+j] = r.e[j*n+i]
				k[(n+i)*N+n+j] = r.a[j*n+i]
			} else {
				m[(n+i)*N+n+j] = -r.a[j*n+i]
				k[(n+i)*N+n+j] = r.e[j*n+i]
			}
		}
		bi := r.b[i] * bs
		m[i*N+u] = bi
		m[(n+i)*N+u] = -ci * d
		m[u*N+i] = d * ci
		if r.discrete() {
			k[u*N+n+i] = -bi
		} else {
			m[u*N+n+i] = bi
		}
	}
	m[u*N+u] = d*d - 1
	return r.boundaryRoots(m, k, N, (&pencilRealization{a: r.a, e: r.e}).ref())
}

// ioScale splits 1/gamma between B and C as bs·cs = 1/gamma, powers of two
// up to the split, that equalise ‖B·bs‖ and ‖C·cs‖. A realization with
// B ≪ C/γ, as for small DC gain at the bandwidth level, otherwise puts
// C·Cᵀ/γ² far above A and B, and QZ loses the boundary roots.
func ioScale(b, c []float64, gamma float64) (bs, cs float64) {
	nb, nc := frobenius(b), frobenius(c)
	if nb == 0 || nc == 0 {
		return 1, 1 / gamma
	}
	_, eb := math.Frexp(math.Sqrt(nc / (gamma * nb)))
	bs = math.Ldexp(1, eb)
	return bs, 1 / (gamma * bs)
}

// realCandidates returns approximate ω > 0 where L is real: boundary
// eigenvalues of the system pencil of L − L~. Over [x₁; x₂; u] it is,
// continuous,
//
//	s·diag(E, E, 0) − [A 0 B; 0 −A B; C C 0]
//
// and discrete
//
//	z·[E 0 0; 0 A 0; 0 C 0] − [A 0 B; 0 E −B; C 0 0].
func (r *rationalLoop) realCandidates() ([]float64, error) {
	pr := r.real
	if pr == nil {
		pr = &pencilRealization{a: r.a, b: r.b, c: r.c, e: r.e}
	}
	n := r.n
	N := 2*n + 1
	m, k := make([]float64, N*N), make([]float64, N*N)
	u := 2 * n
	for i := range n {
		for j := range n {
			m[i*N+j] = pr.a[i*n+j]
			k[i*N+j] = pr.e[i*n+j]
			if r.discrete() {
				m[(n+i)*N+n+j] = pr.e[i*n+j]
				k[(n+i)*N+n+j] = pr.a[i*n+j]
			} else {
				m[(n+i)*N+n+j] = -pr.a[i*n+j]
				k[(n+i)*N+n+j] = pr.e[i*n+j]
			}
		}
		m[i*N+u] = pr.b[i]
		m[u*N+i] = pr.c[i]
		if r.discrete() {
			m[(n+i)*N+u] = -pr.b[i]
			k[u*N+n+i] = pr.c[i]
		} else {
			m[(n+i)*N+u] = pr.b[i]
			m[u*N+n+i] = pr.c[i]
		}
	}
	return r.boundaryRoots(m, k, N, pr.ref())
}

// marginBoundaryBand is the relative distance from the imaginary axis, or
// from the unit circle, within which a pencil eigenvalue is a candidate. QZ
// does not preserve the pencils' symmetry, so boundary eigenvalues leave the
// boundary by their rounding error; polish verifies every candidate.
const marginBoundaryBand = 1e-2

// boundaryRoots maps the finite eigenvalues of the N×N pencil (m, k) near
// the imaginary axis (continuous) or the unit circle (discrete) to
// frequencies in (0, ∞) or (0, π/Dt], merging those that agree to rounding.
func (r *rationalLoop) boundaryRoots(m, k []float64, N int, ref float64) ([]float64, error) {
	scaleInputRowCol(m, k, N, ref)
	if !allFinite(m) || !allFinite(k) {
		return nil, fmt.Errorf("QZ pencil: %w", ErrOverflow)
	}
	kNorm := frobenius(k)
	alphar, alphai, beta := make([]float64, N), make([]float64, N), make([]float64, N)
	work := make([]float64, 8*N)
	if !impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, N, m, N, k, N, alphar, alphai, beta, nil, 1, nil, 1, work, len(work)) {
		return nil, fmt.Errorf("QZ: %w", ErrSchurFailed)
	}
	tol := 100 * float64(N) * eps()
	var ws []float64
	for j := range N {
		if math.Abs(beta[j]) <= tol*kNorm {
			continue
		}
		z := complex(alphar[j]/beta[j], alphai[j]/beta[j])
		var w float64
		if r.discrete() {
			if math.Abs(cmplx.Abs(z)-1) > marginBoundaryBand {
				continue
			}
			w = math.Abs(cmplx.Phase(z)) / r.dt
			if math.Abs(imag(z)) <= tol {
				w = 0
				if real(z) < 0 {
					w = r.nyquist()
				}
			}
		} else {
			if math.Abs(real(z)) > marginBoundaryBand*cmplx.Abs(z) {
				continue
			}
			w = math.Abs(imag(z))
		}
		if w > 0 && !math.IsInf(w, 0) {
			ws = append(ws, w)
		}
	}
	slices.Sort(ws)
	return slices.CompactFunc(ws, func(a, b float64) bool { return math.Abs(b-a) <= 1e-9*max(a, b) }), nil
}

// scaleInputRowCol scales the last column, then the last row, of the pencil
// (m, k) by a power of two up to ref, the largest magnitude of A and E,
// when it lies below √eps of it; equivalence leaves the eigenvalues as they
// are. B or C of a loop with tiny gain, as of k/(z+1)⁴ with |k| ≈ 1e-14,
// sit below QZ's backward error relative to the state block, which then
// loses boundary roots far from the cluster. Moderate imbalance is left: it
// does not hide roots, and scaling it moves roots beside a pole pair 1 ± jε.
// ref excludes the C·Cᵀ/γ² block of the gain pencil: for small γ it dwarfs
// A, and scaling up to it swamps the pencil in its last column.
func scaleInputRowCol(m, k []float64, N int, ref float64) {
	u := N - 1
	scale := func(at func(i int) int) {
		var mx float64
		for i := range N {
			mx = max(mx, math.Abs(m[at(i)]), math.Abs(k[at(i)]))
		}
		if mx == 0 || mx > math.Sqrt(eps())*ref {
			return
		}
		s := math.Ldexp(1, int(math.Round(math.Log2(ref/mx))))
		for i := range N {
			m[at(i)] *= s
			k[at(i)] *= s
		}
	}
	scale(func(i int) int { return i*N + u })
	scale(func(j int) int { return u*N + j })
}

func frobenius(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v * v
	}
	return math.Sqrt(s)
}

// gainCrossings returns the verified ω > 0 where |L(jω)| = gamma, ascending.
// Where at snaps ω to a computed pole, it takes resolve's finite response:
// beside a pair 1e-6 ± j of a realization with ‖A‖ ~ 1e7 the snap spanned
// 1e-3, past crossings 1e-6 off the pair (YEAQIK); resolve keeps +Inf where
// ddAtPole puts the pole at ω. at now takes that response off DC itself
// (GAHTRN), so this guards only a snap resolve would overturn there. Where the double solve is singular it
// evaluates in double-double: beside
// a cluster k/(z+1)⁴ with tiny k, |L| reaches gamma where the pivot of
// zI − A is below n·eps·‖A‖, yet the model is resolved there. Phase
// crossings keep the double solve wherever it resolves, as beside such a
// cluster, where the phase of the model as rounded departs from that of its
// factored form; only resonanceCrossings evaluates phase in double-double
// first, beside the resonance poles of resonancePoles.
// Margins at any verified crossover use it too. When a root fails polish, or
// the pencil has none, the resonance scan takes over as in phaseCrossings:
// beside a ring of poles around z = 1 or a pair 1 ± jε the roots of
// L~·L/γ² − 1 fall far off the crossings or are missing (62HRTO). The scan
// keeps a sign change of log|L| only where it evaluates in double-double, and
// any exact search of the caller resumes after it.
func (r *rationalLoop) gainCrossings(gamma float64) ([]float64, error) {
	cands, err := r.gainCandidates(gamma)
	lg := math.Log(gamma)
	r.gamma = gamma
	r.eval.extended = true
	r.pairExact = r.exactGainLog(lg)
	defer func() { r.eval.extended, r.pairExact = false, nil }()
	if err != nil {
		// The pencil squares the scaled output. Even when it overflows,
		// the exact crossing polynomial can isolate all finite roots.
		r.gainRejected = false
		if r.staticCore() {
			return nil, nil
		}
		cc, ok := r.crossingCounter()
		if !ok {
			return nil, err
		}
		if len(cc.p) == 0 {
			return nil, nil
		}
		return r.endCrossings(nil, lg, 1e-9)
	}
	f := r.gainLog(lg)
	out := r.polish(cands, f, 1e-9, false)
	r.gainRejected = len(out) < len(cands)
	if len(out) < len(cands) || len(cands) == 0 {
		pairs, _, cluster := r.resonancePoles()
		if r.discrete() && len(pairs)+len(cluster) > 0 {
			exact := r.eval.exact
			out = r.mergeResonanceCrossings(out, r.resonanceCrossings(pairs, cluster, f, 1e-9), f)
			r.eval.extended, r.eval.exact = true, exact
		}
	}
	return r.endCrossings(out, lg, 1e-9)
}

// gainLog is log|L(ω)| − lg, taking the resolved response at a snapped pole
// off DC. It is NaN, no bracket end, where L(ω) is not a solved response
// (A2OX65): a pole limit or snap, also where resolve keeps it, or exactAt's
// double-double response within the dc rounding disk (dcRoundingDisk) that
// ddAtPole places at a pole. Off DC within the disk in exactResponseAt's
// scope the response is exactly solved (diskResponseResolved), a plain
// end (Q1 ruling (c)).
func (r *rationalLoop) gainLog(lg float64) func(float64) float64 {
	return func(w float64) float64 {
		h := r.eval.at(w)
		limited, exact := r.eval.limited, r.eval.exactHit
		if cmplx.IsInf(h) && r.offDCPole(w) {
			if g, ok := r.eval.resolve(w); ok {
				h, limited, exact = g, r.eval.limited, r.eval.exactHit
			}
		}
		if limited && diskResponseResolved(r.eval.sys, r.eval.td.frequencyPoint(w).value()) {
			limited, exact = false, false
		}
		if limited || exact && r.exactVetoed(w, h) {
			return math.NaN()
		}
		return math.Log(cmplx.Abs(h)) - lg
	}
}

// exactVetoed reports whether exactAt's response h at ω lies within the dc
// rounding disk and ddAtPole places a pole there.
func (r *rationalLoop) exactVetoed(w float64, h complex128) bool {
	s := r.eval.td.frequencyPoint(w).value()
	if !r.eval.disk.inside(r.eval.sys, s) {
		return false
	}
	sp, err := poleSpacing(r.eval.sys, s)
	return err != nil || ddAtPole(r.eval.sys, s, sp, []complex128{h})
}

// endCrossings adds a crossing of f = log|L| − lg that the pencil missed
// below the first crossing ws[0], or above the last: |L| → ∞ at a pole, and
// else |L| at ω = 0, at Nyquist or, continuous, at highFrequency, fixes the
// sign of f there, and a differing sign next to the outer crossing brackets
// one more. Continuous without pencil roots, highFrequency stands in for
// ws[0], as for an integrator whose badly scaled realization loses the
// crossover's roots (YEAQIK). Pencil roots
// next to a pole cluster at z = 1 or −1, as of k/(z−1)ⁿ with tiny k, lose
// accuracy beyond any polish bracket. log|L| is continuous on the boundary
// away from its poles and zeros, where it does not change sign, so every
// bracket is a crossing. Next to the cluster the response carries relative
// rounding of order eps/θⁿ, so a root is accepted on its bisected finite
// sign bracket rather than on |f| at the root; a bracket closing on an
// unevaluable ω is rejected. A crossing below DC's bracket that the scan
// does not reach before its floor is searched on the frequency-scaled loop
// (belowFloorCrossing). Bracket ends are solved responses (gainLog) or the
// DC gain DCGain certifies (certifiedDC), a certified 0 included; where DC
// is such an end and the scan below pLo does not close on one, the
// crossing exists but is unresolved, ErrAccuracyUnverified (A2OX65). So is
// it where DC reads only as a snapped pole: that is no end, and no
// crossing below pLo is then claimed either way. Discrete, a crossing between fl(π)/Dt and
// the exact Nyquist frequency is nyquistGapCrossing's.
func (r *rationalLoop) endCrossings(ws []float64, lg, tol float64) ([]float64, error) {
	cs := &crossingScan{eval: r.eval, f: r.gainLog(lg), tol: tol, exact: r.exactGainLog(lg)}
	dcEnd, dcSnap, dcUnknown, lowInferred, dcAtLevel := false, false, false, false, false
	endSign := func(w float64) int {
		h, ok := r.eval.try(w)
		if w == 0 {
			if v := cs.ft(0); ok && !math.IsNaN(v) && cs.sgn(v) != 0 {
				dcEnd = true
				return cs.sgn(v)
			}
			v, certified := r.certifiedDC()
			if certified {
				if sg := cs.sgn(math.Log(v) - lg); sg != 0 {
					dcEnd = true
					return sg
				}
				dcAtLevel = true
			} else if r.dcInf {
				dcEnd = true
				return 1
			}
			if !ok || cmplx.IsInf(h) {
				dcSnap = true
				return 1
			}
			if !certified {
				dcUnknown = true
				return 0
			}
			return cs.sgn(cs.f(w))
		}
		if !ok || cmplx.IsInf(h) {
			return 1
		}
		return cs.sgn(cs.f(w))
	}
	ident := func(t float64) float64 { return t }
	wTop := math.Inf(1)
	if r.discrete() {
		wTop = r.nyquist()
	}
	pLo, pHi := wTop/2, wTop/2
	if !r.discrete() {
		pLo = r.highFrequency()
	}
	if len(ws) > 0 {
		pLo, pHi = ws[0]*(1-1e-6), ws[len(ws)-1]*(1+1e-6)
	}
	lowInferred = math.IsInf(pLo, 0)
	if out, ok := r.exactCrossings(ws, wTop); ok {
		ws, lowInferred = out, false
		if len(ws) > 0 {
			pHi = ws[len(ws)-1] * (1 + 1e-6)
		}
	} else if _, inScope := r.crossingCounter(); inScope {
		return nil, errGainUnresolved
	} else if !math.IsInf(pLo, 0) {
		s0, s := endSign(0), cs.sgn(cs.ft(pLo))
		if dcAtLevel {
			if out, ok := r.exactCrossings(ws, wTop); ok {
				return out, nil
			}
			return nil, fmt.Errorf("gain at DC certified at the level, crossings beside DC beyond the exact count: %w", ErrAccuracyUnverified)
		}
		if dcUnknown && s != 0 {
			if out, ok := r.exactCrossings(ws, wTop); ok {
				return out, nil
			}
			return nil, fmt.Errorf("gain at DC not certified on either side of the level, crossings below ω=%g undecided: %w", pLo, ErrAccuracyUnverified)
		}
		lowInferred = s0 != 0
		if s0 != 0 && s != 0 && s != s0 {
			c, ok, floor := cs.scan(pLo, ident, s0)
			if !ok && floor == 0 && r.firstCrossing {
				c, ok = r.diskScan(cs, s0, s)
			}
			if !ok && floor > 0 {
				var err error
				if c, err = r.belowFloorCrossing(floor, s0, lg, tol); err != nil {
					return nil, err
				}
				ok = true
			}
			if !ok && (dcEnd || dcSnap || cs.unresolved) {
				if out, ok := r.exactCrossings(ws, wTop); ok {
					return out, nil
				}
				return nil, fmt.Errorf("gain crossing below ω=%g does not close on an evaluable frequency: %w", pLo, ErrAccuracyUnverified)
			}
			if ok && (len(ws) == 0 || c < ws[0]*(1-1e-9)) {
				ws = append([]float64{c}, ws...)
			}
		}
	}
	if r.discrete() && pHi < wTop {
		sTop, s := endSign(wTop), cs.sgn(cs.ft(pHi))
		switch {
		case sTop != 0 && s != 0 && s != sTop:
			c, ok, _ := cs.scan(wTop-pHi, func(t float64) float64 { return wTop - t }, sTop)
			if !ok && cs.unresolved {
				return nil, fmt.Errorf("gain crossing above ω=%g not resolved: %w", pHi, ErrAccuracyUnverified)
			}
			if ok && (len(ws) == 0 || c > ws[len(ws)-1]*(1+1e-9)) {
				ws = append(ws, c)
			}
		case s != 0 && sTop == s:
			c, err := r.nyquistGapCrossing(s, lg, tol)
			if err != nil {
				return nil, err
			}
			if c > 0 && (len(ws) == 0 || c > ws[len(ws)-1]) {
				ws = append(ws, c)
			}
		}
	}
	if wInf := r.highFrequency(); !r.discrete() && len(ws) > 0 && pHi < wInf {
		if sInf, s := cs.sgn(cs.ft(wInf)), cs.sgn(cs.ft(pHi)); sInf != 0 && s != 0 && s != sInf {
			c, ok, _ := cs.scan(wInf/pHi, func(t float64) float64 { return wInf / t }, sInf)
			if !ok && cs.unresolved {
				return nil, fmt.Errorf("gain crossing above ω=%g not resolved: %w", pHi, ErrAccuracyUnverified)
			}
			if ok && c > ws[len(ws)-1]*(1+1e-9) {
				ws = append(ws, c)
			}
		}
	}
	if lowInferred {
		if out, ok := r.exactCrossings(ws, wTop); ok {
			return out, nil
		}
		if dcDiskPoleCount(r.eval.sys) >= 2 {
			return nil, fmt.Errorf("gain crossings beside a pole cluster at DC beyond the exact count: %w", ErrAccuracyUnverified)
		}
	}
	return ws, nil
}

// errGainUnresolved marks gain crossings of a loop in the exact crossing
// polynomial's scope that it does not resolve in float64 (crossings): a
// search in float64 does not stand in for it.
var errGainUnresolved = fmt.Errorf("gain crossings: exact crossings not resolved in float64: %w", ErrAccuracyUnverified)

// marginDCMaxOrder caps the order whose DC end certifiedDC takes from the
// exact DC limit where DCGain does not certify it; marginEndMaxOrder caps
// the order whose bracket ends exactGainLog certifies. Both are cost caps:
// the exact limit takes ~7ms at n=32 dense, two exact ends ~110ms at n=24.
// Above them an uncertified end is ErrAccuracyUnverified (CISC3B).
const (
	marginDCMaxOrder  = 32
	marginEndMaxOrder = 24
)

// exactGainLog is f = log|L| − lg from the stored model's exact response
// at ω (exactResponseAt), ok false where pI + qA is exactly singular or the
// model does not factorize (cachedPoleSchur, formed on first use); nil
// outside that solve's scope: order above exactDetMaxOrder, a descriptor
// or internal-delay loop. |L| does not depend on input and output delays.
// Past exactDetMaxOrder it is the structural core's (exactCore), up to
// marginEndMaxOrder. Below Nyquist, at the gain search's own level, it is
// only the sign of f, ±1 or 0, from the exact crossing polynomial
// (crossingCounter): the scans and bisections it serves read signs.
func (r *rationalLoop) exactGainLog(lg float64) func(float64) (float64, bool) {
	sys := r.eval.sys
	if n, _, _ := sys.Dims(); n == 0 || sys.internalDelayCount() > 0 || newDescriptorPolicy(sys).isDescriptor() {
		return nil
	}
	if n, _, _ := sys.Dims(); n > exactDetMaxOrder {
		if sys = r.exactCore(); sys == nil {
			return nil
		}
	}
	if n, _, _ := sys.Dims(); n > marginEndMaxOrder {
		return nil
	}
	if cc, ok := r.crossingCounter(); ok && len(cc.p) > 0 && math.Log(r.gamma) == lg {
		top := math.Inf(1)
		if r.discrete() {
			top = r.nyquist()
		}
		exact := r.exactResponseLog(sys, lg)
		return func(w float64) (float64, bool) {
			if !(w < top) {
				return exact(w)
			}
			return float64(cc.signAtOmega(w)), true
		}
	}
	return r.exactResponseLog(sys, lg)
}

// exactResponseLog is log|L| − lg from the exact response of sys at ω.
func (r *rationalLoop) exactResponseLog(sys *System, lg float64) func(float64) (float64, bool) {
	return func(w float64) (float64, bool) {
		ps, ok := cachedPoleSchur(sys)
		if !ok {
			return 0, false
		}
		g, _, ok := exactResponseAt(ps, r.eval.td.frequencyPoint(w))
		if !ok {
			return 0, false
		}
		return math.Log(cmplx.Abs(g[0])) - lg, true
	}
}

// diskScan is the scan of endCrossings restarted at the edge of the dc
// rounding disk, where the scan from above stopped on unsolved responses
// between the disk and its start: off DC within the disk, in
// exactResponseAt's scope, the responses are exactly solved (Q1 ruling
// (c)). It applies where f at the edge already has sign s, the side away
// from DC; ok is false otherwise or where the scan does not close. Only
// Bandwidth's search takes it (firstCrossing): the skipped interval lies
// above the crossing it finds, so it cannot hide the first crossing from
// DC, while AllMargin, reporting every crossing, stays unverified there.
func (r *rationalLoop) diskScan(cs *crossingScan, s0, s int) (float64, bool) {
	sys := r.eval.sys
	rad, inside := r.eval.disk.get(sys)
	if !inside || rad <= 0 {
		return 0, false
	}
	t := rad
	if r.discrete() {
		t = 2 * math.Asin(min(rad/2, 1)) / r.dt
	}
	for range 4 {
		t *= 1 - 1e-6
		if _, ok := inExactDiskScope(sys, r.eval.td.frequencyPoint(t).value()); ok {
			break
		}
	}
	if _, ok := inExactDiskScope(sys, r.eval.td.frequencyPoint(t).value()); !ok || cs.sgn(cs.ft(t)) != s {
		return 0, false
	}
	c, ok, _ := cs.scan(t, func(u float64) float64 { return u }, s0)
	return c, ok
}

// certifiedDC is |L| at DC as DCGain certifies it (nil error), finite:
// solveDCRegular's certified solve or, up to exactDetMaxOrder, the exact
// one, computed once per loop. Where DCGain keeps a convention instead, as
// the signed Inf of a pole within rounding of DC whose exact limit is
// finite, an explicit delay-free loop of order up to exactDetMaxOrder with
// dc·I − A exactly nonsingular takes the stored model's exact G(dc)
// (poleSchurData.exactDC), the certified value CORE-CONFLICT ruling (A)
// sets above any convention.
func (r *rationalLoop) certifiedDC() (float64, bool) {
	if !r.dcDone {
		r.dcDone = true
		sys := r.eval.sys
		if sys.internalDelayCount() == 0 && !newDescriptorPolicy(sys).isDescriptor() {
			g, err := sys.DCGain()
			if err == nil && !math.IsInf(g.At(0, 0), 0) {
				r.dcGain, r.dcOK = math.Abs(g.At(0, 0)), true
			} else if ex := r.exactCoreOr(sys); ex != nil && ex.n() <= marginDCMaxOrder {
				if l, overflow := exactDCGainLimitChecked(ex.A, ex.B, ex.C, ex.D, real(dcPoint(sys))); !overflow {
					v := math.Abs(l.At(0, 0))
					r.dcGain, r.dcOK, r.dcInf = v, !math.IsInf(v, 0), math.IsInf(v, 0)
				}
			} else if ps, ok := cachedPoleSchur(sys); ok && ps.n <= exactDetMaxOrder {
				if g, overflow, singular := ps.exactDC(dcPoint(sys)); !singular && !overflow {
					r.dcGain, r.dcOK = math.Abs(g.At(0, 0)), true
				}
			}
		}
	}
	return r.dcGain, r.dcOK
}

// nyquistGapCrossing is the crossing of log|L| − lg between fl(π)/Dt, where
// it has sign s, and the exact Nyquist z = −1, which no float64 ω reaches:
// fl(π)/Dt, the nearest, where nyquistResponse puts |L(−1)| on the other
// side of γ by more than four times its solve noise, else
// ErrAccuracyUnverified; 0 where |L(−1)| is on the side s or unresolved.
func (r *rationalLoop) nyquistGapCrossing(s int, lg, tol float64) (float64, error) {
	h, solve, _, ok := r.nyquistResponse()
	if !ok || cmplx.IsNaN(h) {
		return 0, nil
	}
	v := math.Log(cmplx.Abs(h)) - lg
	if math.IsNaN(v) || math.Abs(v) <= tol || (v > 0) == (s > 0) {
		return 0, nil
	}
	if math.Abs(cmplx.Abs(h)-math.Exp(lg)) > 4*solve {
		return r.nyquist(), nil
	}
	return 0, fmt.Errorf("gain crossing between ω=%g and the exact Nyquist frequency not resolved: %w", r.nyquist(), ErrAccuracyUnverified)
}

// endScanFloor is the smallest step endCrossings' scan takes; below it
// belowFloorCrossing rescales the loop's frequency.
const endScanFloor = 1e-300

// crossingScan is the bracketing scan of endCrossings on f, which evaluates
// through eval.
type crossingScan struct {
	eval *sisoEval
	f    func(float64) float64
	tol  float64
	// exact is f from the stored model's exact response at ω
	// (exactResponseAt), ok false where pI + qA is exactly singular; nil
	// outside that solve's scope (rationalLoop.exactGainLog).
	exact func(w float64) (float64, bool)
	// unresolved records that the last scan stopped on a bracket end
	// whose sign no exact response certifies.
	unresolved bool
}

func (cs *crossingScan) ft(w float64) float64 {
	v, ok := tryEval(cs.eval, func() float64 { return cs.f(w) })
	if !ok {
		return math.NaN()
	}
	return v
}

// read is f at ω as the scan reads it: the double solve's ft, or where
// that is no solved response the exact one, which is.
func (cs *crossingScan) read(w float64) float64 {
	v := cs.ft(w)
	if math.IsNaN(v) && cs.exact != nil {
		if x, ok := cs.exact(w); ok {
			return x
		}
	}
	return v
}

func (cs *crossingScan) sgn(v float64) int {
	if math.IsNaN(v) || math.Abs(v) <= cs.tol {
		return 0
	}
	if v > 0 {
		return 1
	}
	return -1
}

// endSign is the sign of f at ω that a bracket end carries: that of the
// stored model's exact response, 0 within tol of the level. The double
// solve's reading is no end: beside poles near DC its rounding is
// unbounded, |L| reading 19 or 0.016 where it is 0.013 (OXOAL6), and a
// bracket on it may hold no crossing (standing rule, A2OX65 round 3: bracket
// ends are resolved evaluations; CONFIRMED: an end whose sign the exact
// solve certifies is one). ok is false where that solve fails.
func (cs *crossingScan) endSign(w float64) (int, bool) {
	if cs.exact == nil {
		cs.unresolved = true
		return 0, false
	}
	v, ok := cs.exact(w)
	if !ok {
		cs.unresolved = true
		return 0, false
	}
	return cs.sgn(v), true
}

// find bisects f on [a, b], whose ends' signs endSign certifies differ or
// vanish, and returns the crossing where the final ends' signs are
// certified too; otherwise it bisects again on exact responses.
func (cs *crossingScan) find(a, b float64) (float64, bool) {
	a0, b0 := a, b
	fa, fb := cs.read(a), cs.read(b)
	for range 64 {
		m := geoMean(a, b)
		if m <= a || m >= b {
			break
		}
		if fm := cs.read(m); fa*fm <= 0 {
			b, fb = m, fm
		} else {
			a, fa = m, fm
		}
	}
	finite := !math.IsNaN(fa) && !math.IsNaN(fb) && !math.IsInf(fa, 0) && !math.IsInf(fb, 0)
	if finite && fa*fb <= 0 {
		sa, okA := cs.endSign(a)
		sb, okB := cs.endSign(b)
		if !okA || !okB {
			return geoMean(a, b), false
		}
		if sa*sb <= 0 {
			return geoMean(a, b), true
		}
	}
	if cs.exact == nil {
		return geoMean(a, b), false
	}
	return cs.exactFind(a0, b0)
}

// exactFind bisects f on [a, b] on the stored model's exact responses.
func (cs *crossingScan) exactFind(a, b float64) (float64, bool) {
	fa, okA := cs.exact(a)
	fb, okB := cs.exact(b)
	if !okA || !okB {
		cs.unresolved = true
		return geoMean(a, b), false
	}
	for range 64 {
		m := geoMean(a, b)
		if m <= a || m >= b {
			break
		}
		fm, ok := cs.exact(m)
		if !ok {
			cs.unresolved = true
			return geoMean(a, b), false
		}
		if fa*fm <= 0 {
			b, fb = m, fm
		} else {
			a, fa = m, fm
		}
	}
	return geoMean(a, b), fa*fb <= 0
}

// scan steps t down by decades until f at at(t) has sign want, and bisects
// that bracket. floor is the last t when the next step falls below
// endScanFloor, else 0. Both ends of the bracket carry endSign's sign: a
// step the exact response puts on the other side is passed, and where it
// puts the step above on side want too the bracket moves up to the nearest
// step it does not. unresolved records a scan stopped on an end endSign
// cannot certify.
func (cs *crossingScan) scan(t float64, at func(float64) float64, want int) (c float64, ok bool, floor float64) {
	cs.unresolved = false
	step := 10.0
	above := []float64{t}
	for range 2000 {
		tn := t / step
		w, wn := at(t), at(tn)
		if tn < endScanFloor {
			return 0, false, t
		}
		if wn == w {
			break
		}
		switch v := cs.read(wn); {
		case cs.sgn(v) == want:
			s, ok := cs.endSign(wn)
			if !ok {
				return 0, false, 0
			}
			if s == -want {
				above = append(above, tn)
				t = tn
				continue
			}
			lo := wn
			for len(above) > 0 {
				u := at(above[len(above)-1])
				su, ok := cs.endSign(u)
				if !ok {
					return 0, false, 0
				}
				if su != want {
					c, ok = cs.find(min(lo, u), max(lo, u))
					return c, ok, 0
				}
				lo = u
				above = above[:len(above)-1]
			}
			return 0, false, 0
		case !math.IsNaN(v):
			above = append(above, tn)
			t = tn
		default:
			if step = math.Sqrt(step); step < 1+1e-9 {
				return 0, false, 0
			}
		}
	}
	return 0, false, 0
}

// belowFloorCrossing is the crossing in (0, t) of f = log|L| − lg, whose sign
// is want at DC and differs at t, which endCrossings' scan could not reach.
// It scans the loop with frequency scaled by an exact power of two 2ᵏ that
// puts t near 1: continuous A and B times 2ᵏ, so L'(jω) = L(jω/2ᵏ), discrete
// Dt over 2ᵏ, so ω'·Dt' = ω·Dt exactly. One pass reaches below the float64
// range. Where the scaled data overflow, the scaled scan fails, or the
// crossing is subnormal (in ω·Dt/2 when
// discrete), it returns ErrAccuracyUnverified: the crossing exists but is
// not resolved in float64.
func (r *rationalLoop) belowFloorCrossing(t float64, want int, lg, tol float64) (float64, error) {
	unverified := func() (float64, error) {
		return 0, fmt.Errorf("gain crossing below ω=%g not resolved in float64: %w", t, ErrAccuracyUnverified)
	}
	k := -math.Ilogb(t)
	e, ok := r.frequencyScaledEval(k)
	if !ok {
		return unverified()
	}
	e.exact, e.extended, e.exactFallback = r.eval.exact, true, r.eval.exactFallback
	rs := &rationalLoop{dt: e.sys.Dt, eval: e}
	cs := &crossingScan{eval: e, f: rs.gainLog(lg), tol: tol, exact: rs.exactGainLog(lg)}
	c, ok, _ := cs.scan(math.Ldexp(t, k), func(u float64) float64 { return u }, want)
	w := math.Ldexp(c, -k)
	// 0x1p-1022 is float64's normal limit, not a search floor: a subnormal
	// crossing is not representable to working precision, so it is unverified.
	if !ok || w < 0x1p-1022 || r.discrete() && w*r.dt/2 < 0x1p-1022 {
		return unverified()
	}
	return w, nil
}

// frequencyScaledEval is the evaluator of the loop with frequency scaled by
// 2ᵏ; ok is false where the scaled data leave the finite range.
func (r *rationalLoop) frequencyScaledEval(k int) (*sisoEval, bool) {
	s := r.eval.sys.Copy()
	if s.IsDiscrete() {
		s.Dt = math.Ldexp(s.Dt, -k)
		// 0x1p-1022 and 0x1p1000 below are float64 representability limits,
		// not search floors; leaving them makes the caller unverified.
		if !(s.Dt > 0x1p-1022) {
			return nil, false
		}
	} else {
		for _, m := range []*mat.Dense{s.A, s.B} {
			raw := m.RawMatrix()
			for i := range raw.Rows {
				row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
				for j, v := range row {
					if row[j] = math.Ldexp(v, k); math.Abs(row[j]) > 0x1p1000 {
						return nil, false
					}
				}
			}
		}
	}
	e, err := newSISOEval(s)
	return e, err == nil
}

// geoMean is √(a·b), from √a·√b where a·b leaves the normal range: an
// underflowed or subnormal product, as for a crossing below about 1e-154,
// lost the midpoint to 0 or to its few remaining digits (RLCKVA).
// 0x1p-1022 and +Inf are float64 representability limits, not tolerances;
// within them the midpoint is base's √(a·b) bit for bit.
func geoMean(a, b float64) float64 {
	if p := a * b; p >= 0x1p-1022 && !math.IsInf(p, 0) {
		return math.Sqrt(p)
	}
	return math.Sqrt(a) * math.Sqrt(b)
}

// offDCPole reports whether the computed pole nearest ω is within 1e-3 of
// its distance from DC (s = 0, z = 1) of it: a resonance resolve may take
// past the snap, not an integrator, whose snap keeps |L| within coefficient
// rounding of γ from reading as crossings.
func (r *rationalLoop) offDCPole(w float64) bool {
	sp, err := poleSpacing(r.eval.sys, r.eval.td.frequencyPoint(w).value())
	return err == nil && sp.offDC
}

// highFrequency is an ω above the poles of a continuous loop, where |L|
// has settled to its asymptote: endCrossings brackets a crossing the pencil
// missed between it and the outer crossing, or ω = 0 when there is none.
func (r *rationalLoop) highFrequency() float64 {
	return 1e6 * max(1, frobenius(r.a))
}

// phaseCrossings returns the verified ω > 0 where L(jω) is real and negative,
// ascending. The pencil root L − L~ always has at Nyquist, where L is real,
// is left to nyquistPhaseCrossings: polish would judge it on the double
// solve's phase at frequencyPoint(π/Dt). The candidates are polished with
// the extended fallback: beside a pole cluster near z = 1 the double solve
// fails over decades off every pole, and a crossing whose walk clearance
// lies there was lost (S2RNHI); there the pencil roots also fall far off
// the crossings and the double solve's phase is noisy, which polish's
// wideBracket and exactCrossing take up. polish's origin-pole guard keeps
// the double solve's failures, so near-roots of an asymptotically real L
// next to an origin cluster stay rejected. Beside a ring of poles around
// z = 1 the roots fall up to 6× off, or are missing, beyond any bracket;
// when a root is unevaluable, off the real axis by strayRootDeg, or fails
// polish, or when the pencil has no root at all, the scan beside real poles
// next to z = 1 takes in the ring too.
func (r *rationalLoop) phaseCrossings() ([]float64, error) {
	if ws, ok, err := r.exactPhaseCrossings(); ok && err == nil {
		if _, cross := r.phase.nyquistCrossing(); cross && r.discrete() {
			ws = append(ws, r.nyquist())
		}
		r.phaseExact = true
		return ws, nil
	} else if ok {
		ws, perr := r.pencilPhaseCrossings()
		if perr != nil && !errors.Is(perr, ErrAccuracyUnverified) {
			return nil, perr
		}
		return ws, err
	}
	return r.pencilPhaseCrossings()
}

// pencilPhaseCrossings is phaseCrossings outside the exact scope: the
// pencil roots of L − L~, polished, with the resonance and Nyquist scans.
func (r *rationalLoop) pencilPhaseCrossings() ([]float64, error) {
	reals, err := r.realCandidates()
	if err != nil {
		return nil, err
	}
	r.eval.extended = true
	var cands []float64
	stray, overflow := false, false
	for _, w := range reals {
		if r.discrete() && w >= r.nyquist() {
			continue
		}
		h, ok := r.eval.try(w)
		overflow = overflow || !ok && r.eval.overflowCrossing(w)
		off := math.Abs(phaseOffsetDeg(h))
		stray = stray || !ok || min(off, 180-off) > strayRootDeg
		if !ok || off < 90 {
			cands = append(cands, w)
		}
	}
	f := func(w float64) float64 { return phaseOffsetDeg(r.eval.at(w)) }
	out := r.polish(cands, f, 1e-7, true)
	r.eval.extended = false
	pairs, realPoles, cluster := r.resonancePoles()
	if len(cluster) > 0 && (stray || len(out) < len(cands) || len(cands) == 0) {
		realPoles = cluster
	}
	out = r.dropRefuted(out, realPoles, f)
	out = r.mergeResonanceCrossings(out, r.resonanceCrossings(pairs, realPoles, f, 1e-7), f)
	out, err = r.nyquistPhaseCrossings(out, f, 1e-7)
	if err == nil && overflow {
		err = errPhaseOverflow
	}
	return out, err
}

// errPhaseOverflow marks phase crossings complete but for pencil roots
// where |L| is beyond float64 range near −180°, each a possible crossing
// with |GM| above overflowDB; Margin's pick is decided without them where
// it lies below.
var errPhaseOverflow = fmt.Errorf("phase crossing candidate: response beyond float64 range: %w", ErrAccuracyUnverified)

// overflowDB is 20·log10 of the largest float64.
var overflowDB = 20 * math.Log10(math.MaxFloat64)

// nyquistPhaseCrossings adds the discrete phase crossings below Nyquist and
// above the others in ws that the pencil missed, then Nyquist itself as
// nyquistCrossover decides; ws holds none at Nyquist. Beside a zero cluster
// at z = −1, as of k·(z+1)⁴, the pencil roots of L − L~ fall up to ~1e-4
// off a crossing that lies within that of Nyquist, beyond any polish
// bracket, and the double solve's phase there is off by more than tol. It
// scans in double-double towards Nyquist, halving the distance, and keeps
// each sign change that refines to ulpTol; a ±180° wrap refines to |f| ~ 180
// and fails it. A sign change is skipped unrefined only when f jumps by 180°
// or more with both ends past ±90°: beside the cluster L can run from ~0°
// to near +0, −180° off, between scan points. A scan crossing with |L|
// within the solve noise of ddSISOResponseNoise is rounding residue, as of a
// cluster k·(z+1)⁴ at θ ~ π − 1e-10, |L| ~ 1e-41, where L → +0; with D ≠ 0
// it must also exceed the coefficient noise, of C = num − D·den rounded,
// as nyquistCrossover's L(−1); a NaN bound counts as above it. With D = 0 a
// companion realization keeps num as given, and crossings beside a cluster
// lie at |L| ~ that bound. A pole at Nyquist, where rounding makes sign
// changes beside the cluster, skips the scan. f must be phaseOffsetDeg of
// r.eval.at: a point keeps the double solve while L lies more than
// nyquistScanDDAbove times the larger coefficient noise at the scan's ends
// off the negative real axis, so a sign of f there is no rounding; a
// high-order loop pays two noise solves rather than ~50 double-double
// solves. The noise at the ends stands for the band's: crossings beside
// poles on the arc there are the resonance scan's. A noise bound beyond
// float64 range where it decides a crossing, at a scan crossing or at
// Nyquist, leaves the crossings ErrAccuracyUnverified.
func (r *rationalLoop) nyquistPhaseCrossings(ws []float64, f func(float64) float64, tol float64) ([]float64, error) {
	return r.nyquistCrossings(ws, f, tol, true)
}

// nyquistCrossings is nyquistPhaseCrossings, with the scan below Nyquist
// only when scan is set: the exact phase crossings need none.
func (r *rationalLoop) nyquistCrossings(ws []float64, f func(float64) float64, tol float64, scan bool) ([]float64, error) {
	if !r.discrete() {
		return ws, nil
	}
	wTop := r.nyquist()
	if h, ok := r.eval.try(wTop); !ok || cmplx.IsInf(h) || cmplx.IsNaN(h) {
		if r.eval.overflowCrossing(wTop) {
			return ws, fmt.Errorf("phase crossing at Nyquist: response beyond float64 range: %w", ErrAccuracyUnverified)
		}
		return ws, nil
	}
	t := wTop / 2
	if len(ws) > 0 {
		t = ws[len(ws)-1] * (1 + 1e-6)
	}
	floor := math.Inf(1)
	if t < wTop && r.eval.sys.internalDelayCount() == 0 {
		_, _, c0, ok0 := ddSISOPhaseNoise(r.eval.sys, r.eval.td.frequencyPoint(t))
		_, _, c1, ok1 := ddSISOPhaseNoise(r.eval.sys, r.eval.td.frequencyPoint(wTop))
		r.eval.ddSolves += 2
		if ok0 && ok1 {
			floor = nyquistScanDDAbove * max(c0, c1)
		}
	}
	r.eval.extended = true
	defer func() { r.eval.extended, r.eval.exact = false, false }()
	ft := func(w float64) float64 {
		r.eval.exact = false
		v, ok := tryEval(r.eval, func() float64 { return f(w) })
		if ok && cmplx.Abs(r.eval.dst[0])*min(math.Abs(v)*math.Pi/180, 1) > floor {
			return v
		}
		r.eval.exact = true
		v, ok = tryEval(r.eval, func() float64 { return f(w) })
		if !ok {
			return math.NaN()
		}
		return v
	}
	unbounded := false
	aboveNoise := func(w float64, coeffs bool) bool {
		if r.eval.sys.internalDelayCount() > 0 {
			return true
		}
		h, solve, round, ok := ddSISOPhaseNoise(r.eval.sys, r.eval.td.frequencyPoint(w))
		if coeffs {
			solve = max(solve, round)
		}
		if ok && math.IsInf(solve, 1) {
			unbounded = true
			return true
		}
		return !ok || !(cmplx.Abs(h) <= solve)
	}
	biproper := r.eval.sys.D.At(0, 0) != 0
	out := slices.Clone(ws)
	a, fa := t, math.NaN()
	if t < wTop {
		fa = ft(t)
	}
	for gap := (wTop - t) / 2; scan && gap > 0; gap /= 2 {
		b := wTop - gap
		if b <= a {
			break
		}
		fb := ft(b)
		if math.IsNaN(fb) {
			break
		}
		if !math.IsNaN(fa) && fa*fb < 0 && (math.Abs(fa-fb) < 180 || min(math.Abs(fa), math.Abs(fb)) < 90) {
			c := refineCrossing(a, b, ft)
			if math.Abs(ft(c)) <= ulpTol(c, ft, tol, 1e-3) && (len(out) == 0 || c > out[len(out)-1]*(1+1e-9)) && aboveNoise(c, biproper) {
				out = append(out, c)
			}
		}
		a, fa = b, fb
	}
	if len(out) == 0 || wTop > out[len(out)-1]*(1+1e-9) {
		cross, bounded := r.nyquistCrossover(ft, tol, aboveNoise)
		unbounded = unbounded || !bounded
		if cross {
			out = append(out, wTop)
		}
	}
	if unbounded {
		return out, fmt.Errorf("phase crossings below Nyquist: response noise bound beyond float64 range: %w", ErrAccuracyUnverified)
	}
	return out, nil
}

// nyquistCrossover reports whether L(−1) of the loop as given is a phase
// crossover: real and negative beyond the solve noise, and, with D ≠ 0,
// beyond the coefficient noise, as L(−1) of an ulp of |D| from C = num −
// D·den rounded; a NaN bound counts as above it. L real below Nyquist too has
// no isolated crossing there. Where the solve at z = −1 fails, the phase at
// frequencyPoint(π/Dt) decides, gated on both bounds there. bounded is false
// where a noise bound beyond float64 range would decide a crossing.
func (r *rationalLoop) nyquistCrossover(ft func(float64) float64, tol float64, aboveNoise func(float64, bool) bool) (cross, bounded bool) {
	wTop := r.nyquist()
	r.eval.ddSolves++
	h, solve, coeffs, ok := ddSISOPhaseNoise(r.absorbed, pointAt(-1))
	if !ok {
		return math.Abs(ft(wTop)) <= tol && math.Abs(ft(wTop*(1-1e-3))) > tol && aboveNoise(wTop, true), true
	}
	if r.eval.sys.D.At(0, 0) != 0 {
		solve = max(solve, coeffs)
	}
	if math.IsInf(solve, 1) {
		return false, !(real(h) < 0 && math.Abs(ft(wTop*(1-1e-3))) > tol)
	}
	return real(h) < 0 && !(-real(h) <= solve) && math.Abs(ft(wTop*(1-1e-3))) > tol, true
}

// dropRefuted removes the polished ws inside the scan band of a real pole
// pair next to z = 1 whose phase, in double-double, has one sign within 1e-5
// either side: below the pair the double solve's phase error makes sign
// changes up to a few percent off the crossing, which the scan supplies.
func (r *rationalLoop) dropRefuted(ws, poles []float64, f func(float64) float64) []float64 {
	if len(poles) == 0 {
		return ws
	}
	r.eval.extended, r.eval.exact = true, true
	defer func() { r.eval.extended, r.eval.exact = false, false }()
	at := func(w float64) float64 {
		v, ok := tryEval(r.eval, func() float64 { return f(w) })
		if !ok {
			return math.NaN()
		}
		return v
	}
	return slices.DeleteFunc(ws, func(w float64) bool {
		if !slices.ContainsFunc(poles, func(wp float64) bool { return w >= 1e-4*wp && w <= 10*wp }) {
			return false
		}
		lo, hi := at(w*(1-1e-5)), at(w*(1+1e-5))
		return math.Abs(lo) < 90 && math.Abs(hi) < 90 && lo*hi > 0
	})
}

// mergeResonanceCrossings inserts the resonance-scan crossings cs into the
// polished ws. Where the phase stays within tol of −180° over a band, as
// below a pair 1 ± jε, the double solve passes tol up to ~1e-6 off the
// crossing; a polished ω within 1e-5 of c whose phase, in double-double,
// has the sign it has between it and c is that crossing and gives way to c.
func (r *rationalLoop) mergeResonanceCrossings(ws, cs []float64, f func(float64) float64) []float64 {
	if len(cs) == 0 {
		return ws
	}
	r.eval.extended, r.eval.exact = true, true
	defer func() { r.eval.extended, r.eval.exact = false, false }()
	sign := func(w float64) int {
		v, ok := tryEval(r.eval, func() float64 { return f(w) })
		if !ok || math.IsNaN(v) {
			return 0
		}
		return cmp.Compare(v, 0)
	}
	for _, c := range cs {
		i, _ := slices.BinarySearch(ws, c)
		j := -1
		for _, k := range []int{i - 1, i} {
			if k >= 0 && k < len(ws) && math.Abs(ws[k]-c) <= 1e-5*c && (j < 0 || math.Abs(ws[k]-c) < math.Abs(ws[j]-c)) {
				j = k
			}
		}
		switch {
		case j >= 0 && math.Abs(ws[j]-c) <= 1e-7*c:
		case j >= 0 && sign(ws[j]) != 0 && sign(ws[j]) == sign((ws[j]+c)/2):
			ws[j] = c
		default:
			ws = slices.Insert(ws, i, c)
		}
	}
	slices.Sort(ws)
	return ws
}

// resonancePoles returns in pairs the boundary frequencies of the complex
// poles of L within 1% of their frequency from the boundary: lightly damped
// pairs, and pairs 1 ± jε next to z = 1. Discrete, reals holds |ln p|/Δt for real poles
// p within 1e-2 of z = 1 when at least two poles lie there: beside a real
// pair 1 ± ε the phase can stay within ~1e-6 rad of −180° and cross it at θ
// down to ~1e-2·ε, where the double solve's phase error is of that order.
// No pole is left out by conditioning: a ring or cluster of poles, its
// first-order bound past its frequency, needs the scan most, and a scan
// beside a pole split by rounding only finds crossings double-double
// verifies. Discrete,
// cluster holds |ln p|/Δt for the other pairs within clusterRadius of z = 1,
// with the real poles of reals however many lie there; without such a pair,
// the real poles within clusterRadius when two or more lie there, as a ring
// of real poles whose pencil roots are lost too.
func (r *rationalLoop) resonancePoles() (pairs, reals, cluster []float64) {
	if r.poles == nil {
		r.poles = &resonancePoleSet{}
		r.poles.pairs, r.poles.reals, r.poles.cluster = r.computeResonancePoles()
	}
	return r.poles.pairs, r.poles.reals, r.poles.cluster
}

func (r *rationalLoop) computeResonancePoles() (pairs, reals, cluster []float64) {
	n := r.n
	if n == 0 {
		return nil, nil, nil
	}
	a, e := slices.Clone(r.a), slices.Clone(r.e)
	alphar, alphai, beta := make([]float64, n), make([]float64, n), make([]float64, n)
	work := make([]float64, max(8*n, 1))
	if !impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, n, a, n, e, n, alphar, alphai, beta, nil, 1, nil, 1, work, len(work)) {
		return nil, nil, nil
	}
	var ws, nearOne, ring []float64
	nOne := 0
	for j := 0; j < n; j++ {
		if alphai[j] == 0 {
			if !r.discrete() || beta[j] == 0 {
				continue
			}
			p := alphar[j] / beta[j]
			if th := math.Abs(math.Log(p)); math.Abs(p-1) <= clusterRadius && th > 0 {
				ring = append(ring, th/r.dt)
			}
			if math.Abs(p-1) > 1e-2 {
				continue
			}
			nOne++
			if th := math.Abs(math.Log(p)); th > 0 {
				nearOne = append(nearOne, th/r.dt)
			}
			continue
		}
		jj := j
		j++
		if beta[jj] == 0 || alphai[jj] < 0 {
			continue
		}
		p := complex(alphar[jj]/beta[jj], alphai[jj]/beta[jj])
		var w, dist float64
		if r.discrete() {
			w, dist = cmplx.Phase(p)/r.dt, math.Abs(cmplx.Abs(p)-1)/cmplx.Phase(p)
		} else {
			w, dist = imag(p), math.Abs(real(p))/imag(p)
		}
		if dist <= 1e-2 {
			ws = append(ws, w)
		} else if r.discrete() && cmplx.Abs(p-1) <= clusterRadius {
			cluster = append(cluster, cmplx.Abs(cmplx.Log(p))/r.dt)
		}
	}
	if len(cluster) > 0 {
		cluster = append(cluster, nearOne...)
	} else if len(ring) >= 2 {
		cluster = ring
	}
	if nOne < 2 {
		nearOne = nil
	}
	return ws, nearOne, cluster
}

// resonanceCrossings scans f, in double-double, beside each resonance pole
// on a grid graded towards it, from 1e-4 to ten times its frequency: below
// a pair 1 ± jε the phase can stay within 1e-8° of −180° and cross it down
// to ~1e-2 of the pole frequency, where pencil roots land far off and the
// double solve's phase error exceeds tol next to the pole. Beside real poles
// next to z = 1 the grid runs on to Nyquist in steps of π/(4n·Δt), over which
// L of order n turns by about 45° at most away from its poles: a delay adds
// crossings up there that the pencil loses. Pencil roots near a
// pole pair 1 ± jε, ε ≲ 1e-4, are off by more than ε: the pencil of L − L~
// carries the pair, its reflection and the crossings in a cluster of radius
// ε, whose roots move by a root of the backward error. A sign change between
// evaluable grid points with |f| < 90, the far side of the pole and the
// ±180 wrap excluded, is kept when it refines to |f| ≤ tol and still holds
// walkClearance either side, or to the bracket when closer; tol widens to
// ulpTol, up to 30°, where f moves by more than tol per ulp: with |f| < 90 no
// jump of 180° or 360° makes a sign change, and pairs down to ζ ~ 1e-14 cross
// within ulps of the pole (BYP4ZM). A bracket end bisected to |f| = 90, as
// beside such a pair, is the clearance bound there.
func (r *rationalLoop) resonanceCrossings(pairs, reals []float64, f func(float64) float64, tol float64) []float64 {
	wTop := math.Inf(1)
	if r.discrete() {
		wTop = r.nyquist()
	}
	ddBelow := math.Inf(1)
	ft := func(w float64) float64 {
		var v float64
		ok := false
		if ddBelow < math.Inf(1) {
			r.eval.exact = false
			v, ok = tryEval(r.eval, func() float64 { return f(w) })
			ok = ok && math.Abs(v) >= ddBelow
		}
		if !ok {
			r.eval.exact = true
			v, ok = tryEval(r.eval, func() float64 { return f(w) })
		}
		if !ok || math.Abs(v) >= 90 {
			return math.NaN()
		}
		return v
	}
	r.eval.extended = true
	defer func() { r.eval.extended, r.eval.exact = false, false }()
	const perDecade = 20
	var out []float64
	var grids [][]float64
	for _, wp := range pairs {
		var grid []float64
		for i := 3 * perDecade; i > 0; i-- {
			grid = append(grid, wp*math.Pow(10, -1-float64(i)/perDecade))
		}
		for i := 4 * perDecade; i >= 0; i-- {
			grid = append(grid, wp*(1-0.9*math.Pow(10, -float64(i)/perDecade)))
		}
		for i := range 5*perDecade + 1 {
			if w := wp * (1 + 9*math.Pow(10, -float64(5*perDecade-i)/perDecade)); w < wTop {
				grid = append(grid, w)
			}
		}
		slices.Sort(grid)
		grids = append(grids, grid)
	}
	if len(reals) > 0 {
		lo, hi := slices.Min(reals)*1e-4, min(slices.Max(reals)*10, wTop)
		var grid []float64
		for i := 0; ; i++ {
			w := lo * math.Pow(10, float64(i)/(2*perDecade))
			if w >= hi {
				break
			}
			grid = append(grid, w)
		}
		if r.discrete() {
			step := wTop / float64(4*r.n)
			for w := hi; w < wTop; w += step {
				grid = append(grid, w)
			}
		}
		grids = append(grids, grid)
	}
	for k, grid := range grids {
		if k == len(pairs) {
			ddBelow = realPoleDDBelow
		}
		next := math.NaN()
		if len(grid) > 0 {
			next = ft(grid[0])
		}
		for i := 1; i < len(grid); i++ {
			a, b := grid[i-1], grid[i]
			fa, fb := next, ft(b)
			next = fb
			if math.IsNaN(fa) == math.IsNaN(fb) {
				if math.IsNaN(fa) || fa*fb > 0 {
					continue
				}
			} else {
				ok, bad := a, b
				if math.IsNaN(fa) {
					ok, bad = b, a
				}
				for range 60 {
					m := (ok + bad) / 2
					if m == ok || m == bad {
						break
					}
					if math.IsNaN(ft(m)) {
						bad = m
					} else {
						ok = m
					}
				}
				if math.IsNaN(fa) {
					a, fa = ok, ft(ok)
				} else {
					b, fb = ok, ft(ok)
				}
				if a >= b || fa*fb > 0 {
					continue
				}
			}
			c := refineCrossing(a, b, ft)
			if math.Abs(ft(c)) <= ulpTol(c, ft, tol, 30) && ft(max(a, c*(1-walkClearance)))*ft(min(b, c*(1+walkClearance))) < 0 {
				out = append(out, c)
			}
		}
	}
	slices.Sort(out)
	return slices.CompactFunc(out, func(a, b float64) bool { return math.Abs(b-a) <= 1e-7*b })
}

// polish refines each candidate to a sign change of f within half the gap to
// its neighbours, so close crossing pairs stay apart, and keeps those where
// |f| ≤ tol. A candidate without a sign change, a tangency or the discrete
// Nyquist frequency, is kept only if |f| ≤ tol there. When ω = 0 itself
// satisfies |f| ≤ tol, as for the root L − L~ always has there, a candidate
// below every kept crossing whose |f| stays within tol down to half its
// frequency is that root moved off 0 by rounding, and is dropped; above a
// kept crossing the test would drop crossings at twice another, as for
// k·z^−d with k < 0. When L has a pole at ω = 0, a
// candidate is dropped only when L cannot be evaluated at half its
// frequency, or at itself: a pencil root that the pole's rounding moved off
// 0. |f| ≈ 0 at half its frequency is no test there, as for
// k/((z−1)²·z^d), whose crossovers include twice one another. f is only
// probed where L evaluates: a bracket next to a pole cluster, as at z = −1
// of k/(z+1)⁴, may reach a numerically singular ω, which rejects it, and a
// refinement that meets one there ends off the crossing and is dropped.
// Pencil roots next to a pole pair 1 ± jε land up to a few percent off the
// crossing, at times on or past the pole: when no bracket spans the crossing
// and the candidate or a bracket end is unevaluable, walk scans out to a
// tenth of the frequency, below first, past the singular band, and keeps the
// first sign change that refines to |f| ≤ tol and still holds walkClearance
// either side. Rounding grows without bound towards the band, as eps/δ⁴
// beside k/(z+1)⁴, and makes sign changes there that the loop lacks. When
// steep, a refined sign change is held to ulpTol rather than tol, and one
// that refines to a ±180° phase wrap, |f| > 90, as a wide bracket below the
// crossing at Nyquist may span, leaves the candidate unbracketed. Otherwise
// a bracket whose ends agree in sign against the candidate's own holds a
// crossing either side of it, both kept: beside a lightly damped pair two
// gain crossings ~5e-6 apart get pencil roots off by as much (YEAQIK).
func (r *rationalLoop) polish(cands []float64, f func(float64) float64, tol float64, steep bool) []float64 {
	wTop := math.Inf(1)
	if r.discrete() {
		wTop = r.nyquist()
	}
	ft := func(w float64) float64 {
		v, ok := tryEval(r.eval, func() float64 { return f(w) })
		if !ok {
			return math.NaN()
		}
		return v
	}
	within := func(w float64) bool { return math.Abs(ft(w)) <= tol }
	crossTol := func(c float64) float64 {
		if steep {
			return ulpTol(c, ft, tol, 1e-3)
		}
		return tol
	}
	// The phase search evaluates extended, but its guard against roots next
	// to an origin pole reads the double solve's failures: there only they
	// mark near-roots of an asymptotically real L.
	guard := r.eval.try
	if steep {
		guard = r.eval.tryDouble
	}
	h0, ok := r.eval.try(0)
	pole0 := !ok || cmplx.IsInf(h0)
	zeroRoot := !pole0 && math.Abs(f(0)) <= tol
	walk := func(w, lim float64) (float64, bool) {
		pw, pf := w, ft(w)
		for d := 1e-12; ; d *= 2 {
			x := w + math.Copysign(min(d*w, math.Abs(lim)), lim)
			fx := ft(x)
			switch {
			case math.IsNaN(fx):
				pw, pf = x, fx
			case math.IsNaN(pf):
				e := x
				for range 60 {
					m := (pw + e) / 2
					if m == pw || m == e {
						break
					}
					if math.IsNaN(ft(m)) {
						pw = m
					} else {
						e = m
					}
				}
				pw, pf = e, ft(e)
				fallthrough
			default:
				if pf*fx <= 0 && pw != x {
					c := refineCrossing(min(pw, x), max(pw, x), ft)
					if hc := c * (1 + walkClearance); hc < wTop && math.Abs(ft(c)) <= crossTol(c) && ft(c*(1-walkClearance))*ft(hc) < 0 {
						return c, true
					}
				}
				pw, pf = x, fx
			}
			if d*w >= math.Abs(lim) {
				return 0, false
			}
		}
	}
	var out []float64
	for i, w := range cands {
		lo, hi := w/2, (wTop-w)/2
		if i > 0 {
			lo = (w - cands[i-1]) / 2
		}
		if i+1 < len(cands) {
			hi = min(hi, (cands[i+1]-w)/2)
		}
		best, bracketed, unevaluable := w, false, false
		pair := math.NaN()
		if _, ok := r.eval.try(w); !ok {
			unevaluable = true
		} else {
			fw := math.NaN()
			if !steep {
				fw = ft(w)
			}
			for d := 1e-12; d <= 1e-2; d *= 100 {
				a, b := w-min(d*w, lo), w+min(d*w, hi)
				if a >= b {
					continue
				}
				fa, fb := ft(a), ft(b)
				if fa*fb <= 0 {
					if c := refineCrossing(a, b, ft); !steep || math.Abs(ft(c)) <= 90 {
						best, bracketed = c, true
					}
					break
				}
				if fa*fw < 0 {
					if c, p, cut, ok := r.exactPair(a, w, b); ok {
						best, bracketed, pair = c, cut, p
					} else {
						// Tag legacy-pair (TL4ZIH): outside the exact scope the
						// pair stands on double readings, base's rule unchanged.
						best, bracketed = refineCrossing(a, w, ft), true
						pair = refineCrossing(w, b, ft)
					}
					break
				}
				unevaluable = unevaluable || math.IsNaN(fa) || math.IsNaN(fb)
			}
			if steep && !bracketed {
				best, bracketed = r.wideBracket(w, lo, hi, wTop, tol, ft)
			}
		}
		if !bracketed && unevaluable {
			c, ok := walk(w, -min(lo, w/10))
			if !ok {
				c, ok = walk(w, min(hi, w/10))
			}
			if ok {
				best, bracketed = c, true
			} else if _, ok := r.eval.try(w); !ok {
				continue
			}
		}
		v, vTol := math.Abs(ft(best)), tol
		if bracketed {
			vTol = crossTol(best)
		}
		if steep && bracketed && v > vTol && !r.eval.exact {
			if c, ok := r.exactCrossing(best, wTop, ft, crossTol); ok {
				best, v = c, 0
			}
		}
		if _, ok := guard(best / 2); zeroRoot && len(out) == 0 && within(best/2) || pole0 && !ok {
			continue
		}
		// Tag flat-accept (7YCCJ2): an unbracketed root within tol is taken
		// for a crossing; on a flat phase it can lie percents off. The exact
		// phase polynomial replaces this within its scope; beyond it AllMargin
		// reports the search's crossings as unverified (errOutsideExact,
		// QUK262).
		if v <= vTol && (len(out) == 0 || best > out[len(out)-1]*(1+1e-12)) {
			out = append(out, best)
		}
		if !math.IsNaN(pair) && math.Abs(ft(pair)) <= tol && (len(out) == 0 || pair > out[len(out)-1]*(1+1e-12)) {
			out = append(out, pair)
		}
	}
	if len(out) > 0 && r.flat(out, within, wTop) {
		return nil
	}
	return out
}

// exactPair resolves the pair of crossings polish reads beside a gain
// candidate w, f at a and b on one side of the level and at w on the
// other, on the stored model's exact responses (pairExact): the double
// readings differ there by rounding as |L| grazes the level, and a pair on
// them may be a single crossing (OXOAL6). It returns both crossings where
// the exact signs confirm the pair, the one crossing in [a, b] where they
// change once, and w unbracketed (cut false) where they do not change;
// ok is false outside the exact scope or where the exact solve fails,
// where polish keeps base's double pair (tag legacy-pair, a recorded hole
// owned by TL4ZIH).
func (r *rationalLoop) exactPair(a, w, b float64) (c, p float64, cut, ok bool) {
	if r.pairExact == nil {
		return 0, 0, false, false
	}
	cs := &crossingScan{tol: 1e-9, exact: r.pairExact}
	sgn := func(x float64) (int, bool) {
		v, ok := r.pairExact(x)
		return cs.sgn(v), ok
	}
	sa, okA := sgn(a)
	sw, okW := sgn(w)
	sb, okB := sgn(b)
	if !okA || !okW || !okB {
		return 0, 0, false, false
	}
	switch {
	case sa*sw < 0 && sw*sb < 0:
		c, okC := cs.exactFind(a, w)
		p, okP := cs.exactFind(w, b)
		return c, p, true, okC && okP
	case sa*sb < 0:
		c, okC := cs.exactFind(a, b)
		return c, math.NaN(), true, okC
	}
	return w, math.NaN(), false, true
}

// wideBracket looks for a phase crossing of a pencil root w, off it by more
// than tol, that polish's symmetric brackets up to 1% missed, on one side of
// w at a time, out to 10% and then to lo or hi. Beside a pole cluster near
// z = 1 the roots of L − L~ fall up to ~25% off the crossing (S2RNHI), where
// a symmetric bracket meets the next ±180° wrap before the crossing. A
// bisection onto a wrap, |f| > 90, is no crossing, nor one without walk's
// clearance below wTop: beside a cluster at z = −1 the wide bracket reaches
// sign changes of L within its coefficient noise next to Nyquist.
func (r *rationalLoop) wideBracket(w, lo, hi, wTop, tol float64, ft func(float64) float64) (float64, bool) {
	fw := ft(w)
	if !(math.Abs(fw) > tol) {
		return w, false
	}
	for _, d := range [...]float64{0.1, 1} {
		for _, x := range [...]float64{w - min(d*w, lo), w + min(d*w, hi)} {
			if fx := ft(x); x == w || !(fx*fw <= 0) {
				continue
			}
			c := refineCrossing(min(x, w), max(x, w), ft)
			if hc := c * (1 + walkClearance); hc < wTop && math.Abs(ft(c)) <= 90 && ft(c*(1-walkClearance))*ft(hc) < 0 {
				return c, true
			}
		}
	}
	return w, false
}

// exactCrossing re-bisects a bracketed phase crossing c that misses its
// tolerance in double-double over c(1 ± 1e-6). Beside a pole cluster near
// z = 1 the double solve's phase is off by ~1e-7°, so the bisected sign
// change of a crossing several degrees per percent steep sits there at
// |f| ~ 2e-7° (S2RNHI). It needs walk's clearance below wTop, as
// wideBracket: next to Nyquist beside a cluster at z = −1 a sign change of
// L within its coefficient noise refines in double-double too.
func (r *rationalLoop) exactCrossing(c, wTop float64, ft, crossTol func(float64) float64) (float64, bool) {
	if c*(1+walkClearance) >= wTop {
		return c, false
	}
	r.eval.exact = true
	defer func() { r.eval.exact = false }()
	a, b := c*(1-1e-6), c*(1+1e-6)
	if !(ft(a)*ft(b) <= 0) || !(ft(c*(1-walkClearance))*ft(c*(1+walkClearance)) < 0) {
		return c, false
	}
	c = refineCrossing(a, b, ft)
	return c, math.Abs(ft(c)) <= crossTol(c)
}

// flat reports whether within holds also between and beyond the crossings ws,
// as when the pencil is singular because |L| ≡ γ or L is real on the whole
// boundary; such a loop has no isolated crossings.
func (r *rationalLoop) flat(ws []float64, within func(float64) bool, wTop float64) bool {
	probes := []float64{ws[0] / 2}
	for i := 1; i < len(ws); i++ {
		probes = append(probes, geoMean(ws[i-1], ws[i]))
	}
	if last := ws[len(ws)-1]; last < wTop {
		probes = append(probes, min(2*last, (last+wTop)/2))
	}
	for _, w := range probes {
		if !within(w) {
			return false
		}
	}
	return true
}

// scaledExact is v·2ᵏ, false where that is not exact.
func scaledExact(v float64, k int) (float64, bool) {
	r := math.Ldexp(v, k)
	return r, isFinite(r) && exactLdexp(v, k)
}
