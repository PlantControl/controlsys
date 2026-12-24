package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/cmplx"
	"slices"
	"sort"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/floats"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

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
// Encirclements, RHPPoles and RHPZerosCL extend MATLAB: Encirclements is the
// clockwise winding of the loop response around -1 along the closed Nyquist
// contour (imaginary axis closed at infinity, or the unit circle, plus for a
// discrete descriptor loop with poles at infinity the outer circle described
// below, so there it is not the winding of the unit-circle plot), indented
// around poles on the stability boundary so that those poles count as stable.
// RHPPoles counts open-loop poles strictly outside the stability boundary and
// RHPZerosCL = Encirclements + RHPPoles + enclosed is the number of unstable
// closed-loop poles under unit negative feedback, where enclosed counts the
// boundary poles outside the stability boundary that the indentation leaves
// uncovered (usually zero; see below). The boundary band scales with
// max(1, |pole|) at sqrt(eps) for isolated poles and cbrt(eps) for
// clusters. Pole errors may widen each band up to the corresponding
// bound at the largest pole magnitude (at least one). The
// indentation around a boundary pole exempts no closed-loop pole: where the
// first-order rounding disk of a closed-loop eigenvalue reaches into the
// indentation on the unstable side, a disk straddling the boundary
// included, the radius is cut between those disks and the boundary poles'
// own rounding: it covers the poles whose rounding reaches the stability
// boundary and passes the others outside their rounding, and a pole it
// leaves outside the boundary is counted as enclosed. The closed-loop
// eigenvalues are those of A − BC/(1+D) formed in the coordinates that
// balance A, their error bounds including the rounding of that formation.
// The cut depends only on those disks and errors, so the counts are
// invariant under power-of-two time scaling, and the cut count stands only
// where the uncut contour corroborates it (exceeding the uncut count by at
// least the closed-loop poles certainly uncovered and at most every disk
// that reached the cut). Where the closed-loop eigenvalues are not
// available (descriptor models, LFTs, continuous delay loops; discrete
// delay loops use those of the loop with its delays absorbed up to 256
// states in total), the
// indentation is kept where 1 + L has no zeros in its half on the unstable
// side (argument principle along its edge, every boundary pole computed on
// that side or within its rounding of the boundary counted as inside), or
// where L has no zeros in the whole disk and |L| > 2 on its circle (then
// |L| > 1 inside), and is otherwise cut to the largest of a decreasing
// sequence of radii, down to the poles' rounding, that passes either test.
// A delay loop with a cyclic internal delay network is not tested. Where no
// radius clears the closed-loop poles, or the cut contour fails or is not
// corroborated, the count on the uncut indentation plus the closed-loop
// eigenvalues certainly inside it and outside the stability boundary is
// returned with ErrAccuracyUnverified. For an explicit delay-free loop
// of order at most ten, an exact Routh count can refine a flagged
// estimate. It clears the indentation warning only when the walk agrees,
// the open-loop count satisfies the boundary band, and no unstable
// closed-loop pole can be hidden in the indentation.
// A continuous walk that is singular or may hide a pole can also
// be retried with one indentation at the origin. A clear retry
// must reproduce both exact counts and agree with the first walk
// whenever that walk completed.
// For discrete explicit loops without delay, a numerically singular point
// can be retried exactly up to order 16. On the unindented unit circle
// the exact recount can then refine both counts. The recount must
// establish the open-loop band verdict and reproduce the contour winding
// Z-P to clear the retry warning.
// For mixed paths in a discrete acyclic delay network with states,
// an unavailable curvature bound or one requiring more than 2^15 extra
// refinements leaves the sampled estimate with ErrAccuracyUnverified.
// The indentation is widened to twice
// a boundary pole's first-order rounding error, short of any other pole,
// where the response is singular on the narrower contour (delay-free loops
// only); a closed-loop pole in that widened part by more than its own
// first-order rounding error is not resolved, and the result comes with
// ErrAccuracyUnverified (one within its
// rounding of the part's edge may be counted on either side). Where the
// narrower contour is not singular but leaves a boundary pole's rounding
// uncovered (the stored pole may lie outside the indentation), the widened
// contour is walked too, its radius moved past any closed-loop pole's
// first-order rounding disk it would cut. The widened contour leaves out the
// closed-loop poles in its widened part; those outside the stability
// boundary, from the closed-loop eigenvalues, are added back to its count,
// which then holds for the narrower indentation (one within its rounding of
// the stability boundary or of the narrower indentation may be counted on
// either side). The narrower count stands where it matches; the widened one
// replaces it unflagged only where it is higher with none added back (the
// narrower contour enclosed the boundary pole). Any other count, a pole that
// stays within its rounding of the widened part's outer edge (another
// open-loop pole is too near), or a widened walk that fails (the narrower
// count is returned) comes with ErrAccuracyUnverified. A boundary pole outside the stability boundary that
// the indentation cannot cover (another pole is too near) is enclosed by the
// contour; it is not in RHPPoles (band verdict) but is in enclosed. For a
// continuous internal feedback delay the pole set can be infinite.
// The finite contour estimate then comes with ErrAccuracyUnverified.
// For a discrete internal delay feedback cycle the open-loop poles include those
// of the delay network. Nyquist absorbs up to 256 states in total, or solves
// z^d = D22 directly for a static single-delay loop up to MaxAbsorbedDelayStates
// samples clear of the boundary band. Beyond these limits the zero-delay estimate of Poles comes with
// ErrAccuracyUnverified. Otherwise the poles are those of Poles (A
// balanced first where it exceeds the eigensolver's range); where even the
// balanced A spans more than the eigensolver keeps, the result comes with
// ErrAccuracyUnverified. When the continuous contour would overflow,
// a power-of-two change of time units keeps the original pole bands and
// plotted frequencies. Loss of precision in this change of units gives
// ErrAccuracyUnverified. As for IsStable, the counts hold within rounding:
// they are the band verdict for the poles of some matrix within K·ε·‖Â‖_F of
// A, K = 4(n+5) and Â the diagonally balanced A, so a pole within that
// rounding of the boundary or of the band edge may be counted on either side.
// The counts never depend on omega. A descriptor loop whose poles Poles
// drops as infinite (stored E exactly singular, or within the rounding floor
// of a singular E) has poles at infinity: L need not tend to D, and an improper one grows like s^k. Its
// count is that of the singular-E model, on a contour closed at a radius R
// beyond the finite open- and closed-loop poles (the closed-loop poles those
// of the pencil [A B 0; C D −1; 0 1 1], blkdiag(E, 0, 0)) and, when E is
// not exactly singular, within the range where a rounding of E cannot move
// an infinite eigenvalue: the
// continuous contour by the arc |s| = R, and the discrete one by the circle
// |z| = R traversed clockwise, z = ∞ lying outside the unit circle, whose
// winding Encirclements includes (k for a pole of order k of L at z = ∞).
// Where no such R exists, or E is only within rounding of a singular E whose
// infinite eigenvalue has index above 1 (an improper L whose closed-loop
// roots may lie beyond that range), the count comes with
// ErrAccuracyUnverified, as does any such loop above 64 states, whose E
// is not tested exactly for singularity. For an exactly singular E
// closed-loop Poles is checked against the exact number of finite
// eigenvalues of the closed-loop pencil: fewer (a root too large to
// resolve) or more (finite poles split off an infinite eigenvalue of index
// above 1) give ErrAccuracyUnverified, as does open-loop Poles differing
// from the exact number of finite poles, including Poles returning every
// pole of an exactly singular E as finite. For small delay-free loops with
// exactly singular E, if the walk is singular or disagrees with an exact
// Routh count, the exact closed-loop count, when available, determines
// Encirclements by subtraction and the result carries ErrAccuracyUnverified.
// For delayed descriptors the count absorbs discrete delays of singular-E
// loops up to 64 states in total, or folds E out of the continuous
// rational part before bounding the delayed tail. An improper rational loop in series with a
// continuous delay has infinitely many unstable roots (ErrDelayUnsupported).
// Where neither the closure nor the reduction can be verified, a count
// comes with ErrAccuracyUnverified. The display uses the original loop.
// With nonsingular E and no dropped poles, the contour closes at D.
// Where Poles returns fewer finite closed-loop poles than loop poles (a
// closed-loop root too large to resolve within the rounding of E, or 1 + L
// zero at infinity), it may lie on either side, and the count on the
// contour closed at D comes with ErrAccuracyUnverified. When 1+L vanishes on the contour
// (closed-loop poles on the stability boundary), the count is undefined and
// Nyquist returns ErrSingularTransform. Where poles within rounding of the
// boundary turn the winding into a negative closed-loop count (on the
// widened contour too), RHPZerosCL is 0 and the result comes with
// ErrAccuracyUnverified (Encirclements keeps the winding). A delay loop whose winding needs more
// than 2^21 samples (including discrete delay rotations on the unit
// circle), or where a continuous loop's 1+L
// vanishes within tolerance or float resolution of ω past ωτ = 1e5
// (closed-loop roots closer to the axis than the response resolves), returns
// ErrDelayUnsupported. A neutral delay loop, whose high-frequency gain may
// reach 1, is counted by the closed-loop delay Nyquist test when its
// difference operator 1 + L∞ is certified free of zeros in Re s >= 0
// (d1·e^{−s} + d2·e^{−2s} with 1 + d1·z + d2·z² nonzero on |z| <= 1), and
// otherwise returns ErrDelayUnsupported: for |D| >= 1 with I/O delays the
// closed loop has infinitely many roots near Re s = ln|D|/τ.
//
// omega nil selects the auto grid with nPoints samples (0 means 500); a
// non-nil omega must be non-empty, finite, non-negative and, for discrete
// models, at most π/dt. Negative nPoints or an invalid omega returns
// ErrInvalidArgument. Where FreqResponse leaves a point of omega unverified,
// or a descriptor contour point used for the counts is left unverified, the
// result is returned in full with its ErrAccuracyUnverified. Where Poles
// returns unverified descriptor poles, Nyquist counts and indents those
// poles and returns ErrAccuracyUnverified alongside, as it does when a
// cluster of descriptor poles whose error bounds overlap (a near-defective
// pole split by rounding, where first-order bounds fail) has counted poles
// on both sides of the stability boundary, or when a counted descriptor
// pole's error bound reaches the boundary and QZ of the whole pencil,
// stored or balanced, finds more finite eigenvalues than there are poles.
func (sys *System) Nyquist(omega []float64, nPoints int) (*NyquistResult, error) {
	if err := requireFiniteSystem("Nyquist", sys); err != nil {
		return nil, err
	}
	if _, err := newSISOLoopModel(sys, "Nyquist"); err != nil {
		return nil, err
	}
	if err := validateNyquistGrid(sys, omega, nPoints); err != nil {
		return nil, fmt.Errorf("Nyquist: %w", err)
	}

	loop, poles, unverified, err := nyquistLoopPoles(sys)
	if err != nil {
		return nil, fmt.Errorf("Nyquist: %w", err)
	}

	if loop.IsDescriptor() && loop.HasDelay() {
		var issue error
		loop, poles, issue = nyquistDelayedDescriptor(loop, poles)
		if loop == nil {
			return nil, issue
		}
		unverified = cmp.Or(unverified, issue)
	}

	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(loop, poles) }, sys.IsContinuous(), sys.Dt)
	if unverified == nil && descriptorClusterStraddles(loop, poles, bd) {
		unverified = fmt.Errorf("Nyquist: a cluster of open-loop poles with overlapping error bounds straddles the stability boundary: %w", ErrAccuracyUnverified)
	}
	rhpPoles := 0
	for i, pole := range poles {
		if bd.cluster[i] < 0 && poleOutsideStabilityBoundary(pole, sys.IsContinuous(), 0) {
			rhpPoles++
		}
	}

	if omega == nil {
		omega = autoNyquistFreqs(sys, poles, bd, nPoints)
	}

	display, loop, grid, issue := bd.contourUnits(sys, loop, poles, omega)
	if display == nil {
		return nil, issue
	}
	unverified = cmp.Or(unverified, issue)
	contour := make([]complex128, len(omega))
	if len(omega) > 0 {
		resp, err := display.FreqResponse(grid)
		if err != nil {
			var frUnverified error
			if resp, frUnverified = unverifiedResponse(resp, fmt.Errorf("Nyquist: %w", err)); resp == nil {
				return nil, frUnverified
			}
			unverified = cmp.Or(unverified, frUnverified)
		}
		for k := range omega {
			contour[k] = resp.At(k, 0, 0)
		}
	}

	contourN := make([]complex128, len(contour))
	for k := range contour {
		contourN[k] = cmplx.Conj(contour[len(contour)-1-k])
	}

	if loop != sys && sys.IsDiscrete() && !sys.IsDescriptor() {
		// Walk the compact LFT, retaining delay-aware refinement.
		loop = sys
	}
	enc, enclosed, walked, cntUnverified, err := nyquistCount(loop, poles, bd, rhpPoles)
	zcl, cntUnverified, err := nyquistClosedLoopCount(enc, rhpPoles, enclosed, cntUnverified, err)
	if err != nil {
		return nil, err
	}
	if cntUnverified != nil {
		verify := (cntUnverified == errNyquistHidden || cntUnverified == errNyquistRetry) && enclosed == 0 && !walked.grow
		if p, z, clear, ok := nyquistExplicitProof(loop, poles, walked, rhpPoles, zcl, verify); ok {
			changed := z != zcl || p != rhpPoles
			if changed {
				rhpPoles, zcl, enc = p, z, z-p-enclosed
			}
			if clear {
				cntUnverified = nil
			} else if changed {
				cntUnverified = fmt.Errorf("Nyquist: contour does not resolve the pole counts P=%d, Z=%d: %w", p, z, ErrAccuracyUnverified)
			}
		}
	}
	unverified = cmp.Or(unverified, cntUnverified)

	return &NyquistResult{
		Omega:         append([]float64(nil), omega...),
		Contour:       contour,
		ContourN:      contourN,
		Encirclements: enc,
		RHPPoles:      rhpPoles,
		RHPZerosCL:    zcl,
	}, unverified
}

// nyquistDelayedDescriptor chooses the counting model. A sample delay can
// cancel a pole at infinity. A continuous delay has no rational substitute:
// only the plant is reduced, including its algebraic feedthrough.
func nyquistDelayedDescriptor(sys *System, poles []complex128) (*System, []complex128, error) {
	n, _, _ := sys.Dims()
	unresolved := func() (*System, []complex128, error) {
		return sys, poles, fmt.Errorf("Nyquist: delayed descriptor behavior at infinity unresolved: %w", ErrAccuracyUnverified)
	}
	if len(poles) == n {
		if n <= nyquistExactEMaxOrder && exactDetIsZero(sys.E.RawMatrix()) {
			return unresolved()
		}
		return sys, poles, nil
	}
	if sys.IsDiscrete() {
		if float64(n)+sisoLoopDelay(sys) > nyquistExactEMaxOrder {
			return unresolved()
		}
		loop, err := sys.AbsorbDelay()
		if err != nil || loop.HasDelay() {
			return unresolved()
		}
		lp, issue, err := nyquistPoles(loop)
		if err != nil {
			return unresolved()
		}
		return loop, lp, issue
	}

	if n > nyquistExactEMaxOrder || !exactDetIsZero(sys.E.RawMatrix()) {
		return unresolved()
	}
	plant, gain := nyquistTransportDelay(sys)
	if gain != 0 {
		// det(cl)/det(ol) = 1+G without the delay. Even a tiny leading
		// term of G makes Re s = log|G(s)|/τ positive for high roots.
		cl, err := closedLoopPencil(plant)
		if err != nil || exactPencilDegree(plant.A.RawMatrix(), plant.E.RawMatrix()) != len(poles) {
			return unresolved()
		}
		if exactPencilDegree(cl.A.RawMatrix(), cl.E.RawMatrix()) > len(poles) {
			return nil, nil, fmt.Errorf("Nyquist: improper loop with continuous delay has infinitely many unstable roots: %w", ErrDelayUnsupported)
		}
	}
	// A nonzero factor preserves the polynomial degree. Only a unit
	// factor can also be removed from the model used for the walk.
	if gain != 1 {
		plant = sys
	}
	loop, err := plant.properExplicitForm()
	if err != nil || !loop.HasDelay() {
		return unresolved()
	}
	lp, issue, err := nyquistPoles(loop)
	if err != nil || len(lp) != len(poles) || gain == 1 && !plant.reductionVerified(loop, nil) {
		return unresolved()
	}
	return loop, lp, issue
}

// nyquistTransportDelay recognizes a single input or output delay even
// after PullDelaysToLFT. An improper internal channel alone does not imply
// growth of the whole loop. A zero gain denotes no transport path.
func nyquistTransportDelay(sys *System) (plant *System, gain float64) {
	l := sys.LFT
	if l == nil {
		return sys, 1
	}
	if len(l.Tau) != 1 || !allZeroDense(sys.D) || !allZeroDense(l.D22) {
		return sys, 0
	}
	base := *sys
	switch {
	case allZeroDense(sys.B) && allZeroDense(l.C2) && l.D21.At(0, 0) != 0:
		gain = l.D21.At(0, 0)
		base.B, base.D = l.B2, l.D12
	case allZeroDense(sys.C) && allZeroDense(l.B2) && l.D12.At(0, 0) != 0:
		gain = l.D12.At(0, 0)
		base.C, base.D = l.C2, l.D21
	default:
		return sys, 0
	}
	base.InputDelay, base.OutputDelay, base.Delay, base.LFT = []float64{sisoLoopDelay(sys)}, nil, nil, nil
	return &base, gain
}

// nyquistCount returns the winding and the enclosed count of the closed
// contour Nyquist settles on, and its boundary. Each base indentation is
// first cleared of the closed-loop poles it may hide (clearBase, or
// clearBaseByModulus without closed-loop eigenvalues): a cut indentation is
// walked as the base one below. A cut placed by the eigenvalue disks stands
// only where the uncut walk corroborates it, the cut count exceeding the
// uncut one by at least the poles certainly uncovered and at most every
// disk that reached the cut indentations; otherwise, or if the cut walk
// fails, the uncut count is flagged and adds the closed-loop eigenvalues
// certainly hidden. An indentation that cannot be cleared flags the count
// too. The contour (on nyquistCountOn) is first walked with the base
// indentation. A delay-free loop where that walk is singular
// is walked again with each indentation widened to cover its poles'
// rounding (bd.grow); a closed-loop pole in the widened part by more than its
// own rounding flags the result. Where the base walk succeeds but leaves a
// boundary pole's rounding uncovered, the walk around the stored pole can
// wind either way (the pole may lie on either side of the narrow
// indentation), so the widened contour is walked too, its radius cleared of
// the closed-loop rounding disks (clearClosedLoop). The widened contour
// leaves out the closed-loop poles in its widened part, so its count plus
// those outside the stability boundary (closedLoopRing: lo certain, up to
// hi with those that may count either way) is the count for the base
// indentation: a base count in that range stands, otherwise the widened
// count plus lo replaces it (on the widened boundary when lo is 0), flagged
// unless it is the widened count above the base one (widenedVerdict). A
// pole left within its rounding of a ring's outer edge flags the result, as
// does a widened walk that fails; closed-loop eigenvalues that are not
// available keep an agreeing base count and flag a differing widened one.
func nyquistCount(sys *System, poles []complex128, bd nyquistBoundary, rhpPoles int) (enc, enclosed int, final nyquistBoundary, unverified, err error) {
	var cl closedLoopEigenvalues
	if len(bd.clusters) > 0 {
		cl = nyquistClosedLoop(sys)
	}
	enc, enclosed, final, unverified, err = nyquistCountWith(sys, poles, bd, rhpPoles, cl)
	singular := errors.Is(err, ErrSingularTransform)
	if bd.continuous && len(bd.clusters) > 0 && bd.clusters[len(bd.clusters)-1].w0 > 0 &&
		(singular || err == nil && unverified == errNyquistHidden) &&
		sys.n() <= 10 && !sys.IsDescriptor() && sys.LFT == nil && !sys.HasDelay() {
		n, inside, retry, flag, problem := nyquistCountWith(sys, poles, bd.originIndent(poles), rhpPoles, cl)
		if problem == nil {
			if flag == nil && inside == 0 && (singular || n == enc+enclosed) && nyquistStrictMatch(sys, rhpPoles, rhpPoles+n) {
				return n, inside, retry, nil, nil
			}
			if singular {
				return n, inside, retry, cmp.Or(flag, fmt.Errorf("Nyquist: joint indentation does not certify the pole counts: %w", ErrAccuracyUnverified)), nil
			}
		}
	}
	if singular && len(bd.clusters) == 0 && enclosed == 0 {
		if z, ok := nyquistSeparatedCount(sys); ok {
			return z - rhpPoles, 0, final, fmt.Errorf("Nyquist: exact closed-loop count %d near a singular contour: %w", z, ErrAccuracyUnverified), nil
		}
	}
	if sys.IsDescriptor() && (singular || err == nil && unverified == nil && len(poles) < sys.E.RawMatrix().Rows) {
		if z, ok := exactNyquistZeros(sys); ok && (err != nil || z != enc+rhpPoles+enclosed) {
			flag := fmt.Errorf("Nyquist: contour does not resolve the exact closed-loop count of %d: %w", z, ErrAccuracyUnverified)
			return z - rhpPoles - enclosed, enclosed, final, flag, nil
		}
	}
	return enc, enclosed, final, unverified, err
}

var errNyquistRetry = fmt.Errorf("Nyquist: exact contour samples do not certify the winding of an ill-conditioned loop: %w", ErrAccuracyUnverified)
var errNyquistHidden = fmt.Errorf("Nyquist: a closed-loop pole may lie inside the indentation around a boundary pole: %w", ErrAccuracyUnverified)

// nyquistCountWith is nyquistCount with the closed-loop eigenvalues cl given.
func nyquistCountWith(sys *System, poles []complex128, bd nyquistBoundary, rhpPoles int, cl closedLoopEigenvalues) (enc, enclosed int, final nyquistBoundary, unverified, err error) {
	cut := bd
	var cb baseClearance
	if cl.ok || len(bd.clusters) == 0 {
		cb = cut.clearBase(cl, poles)
	} else {
		cb = cut.clearBaseByModulus(sys, poles)
	}
	if !cb.reached {
		return nyquistCountOn(sys, poles, bd, rhpPoles, cl)
	}
	flag := errNyquistHidden
	if cb.cut {
		cEnc, cEnclosed, cFinal, cUnverified, cErr := nyquistCountOn(sys, poles, cut, rhpPoles, cl)
		accept := func() (int, int, nyquistBoundary, error, error) {
			if cb.uncleared {
				cEnc, cUnverified = cEnc+cb.hiddenUncleared, cmp.Or(cUnverified, flag)
			}
			return cEnc, cEnclosed, cFinal, cUnverified, nil
		}
		if cErr == nil && !cb.ring {
			return accept()
		}
		enc, enclosed, final, unverified, err = nyquistCountOn(sys, poles, bd, rhpPoles, cl)
		if err != nil {
			return enc, enclosed, final, unverified, err
		}
		if gap := cEnc + cEnclosed - enc - enclosed; cErr == nil && gap >= cb.ringLo && gap <= cb.ringHi {
			return accept()
		}
	} else if enc, enclosed, final, unverified, err = nyquistCountOn(sys, poles, bd, rhpPoles, cl); err != nil {
		return enc, enclosed, final, unverified, err
	}
	return enc + cb.hidden, enclosed, final, cmp.Or(unverified, flag), nil
}

// nyquistClosedLoopCount is RHPZerosCL = N + P + enclosed from a count
// returning err. A negative count (errNegativeWinding) is no count of
// anything: it is clamped to 0 and flagged rather than refused.
func nyquistClosedLoopCount(enc, rhpPoles, enclosed int, unverified, err error) (int, error, error) {
	z := enc + rhpPoles + enclosed
	switch {
	case errors.Is(err, errNegativeWinding):
		return 0, fmt.Errorf("Nyquist: the winding count N = %d leaves N + P + enclosed = %d below zero (closed-loop or open-loop poles within rounding of the stability boundary); RHPZerosCL is clamped to 0: %w", enc, z, ErrAccuracyUnverified), nil
	case err != nil:
		return 0, nil, fmt.Errorf("Nyquist: %w", err)
	}
	return z, unverified, nil
}

// errNegativeWinding reports a walk whose count N + P + enclosed is
// negative, which no closed loop has.
var errNegativeWinding = fmt.Errorf("closed loop has poles within rounding of the stability boundary (negative winding count): %w", ErrSingularTransform)

// nyquistCountOn is nyquistCount on the base indentations of bd, with the
// closed-loop eigenvalues cl.
func nyquistCountOn(sys *System, poles []complex128, bd nyquistBoundary, rhpPoles int, cl closedLoopEigenvalues) (enc, enclosed int, final nyquistBoundary, unverified, err error) {
	winding := func(bd nyquistBoundary) (enc, enclosed int, ptUnverified, err error) {
		enclosed = bd.uncoveredOutside(poles)
		enc, ptUnverified, err = nyquistEncirclements(sys, poles, bd)
		if errors.Is(err, errNeutralDelayTail) {
			if z, zerr := neutralLoopRoots(sys); zerr == nil {
				enc, err = z-rhpPoles-enclosed, nil
			} else if !errors.Is(zerr, errNeutralDelayTail) {
				err = zerr
			}
		}
		if err == nil && enc+rhpPoles+enclosed < 0 {
			err = errNegativeWinding
		}
		return enc, enclosed, ptUnverified, err
	}
	enc, enclosed, unverified, err = winding(bd)
	if sys.HasDelay() {
		return enc, enclosed, bd, unverified, err
	}
	grown := bd
	grown.grow = true
	switch {
	case errors.Is(err, ErrSingularTransform):
		genc, gencl, gUnverified, gerr := winding(grown)
		if gerr != nil {
			return enc, enclosed, bd, unverified, err
		}
		if grown.closedLoopInGrownIndent(cl, poles) {
			gUnverified = cmp.Or(gUnverified, fmt.Errorf("Nyquist: a closed-loop pole may lie inside an indentation widened to the rounding of a boundary pole: %w", ErrAccuracyUnverified))
		}
		return genc, gencl, grown, gUnverified, nil
	case err == nil && grown.widens(poles):
		grown.clearClosedLoop(cl, poles)
		genc, gencl, gUnverified, gerr := winding(grown)
		if gerr != nil {
			return enc, enclosed, bd, cmp.Or(unverified, fmt.Errorf("Nyquist: the contour widened to the rounding of a boundary pole fails (%v), so the count on the narrower contour is not certified: %w", gerr, ErrAccuracyUnverified)), nil
		}
		zb, zg := enc+enclosed, genc+gencl
		cr := grown.closedLoopRing(cl, poles)
		pick, flagged := widenedVerdict(zb, zg, cr)
		if flagged {
			flag := fmt.Errorf("Nyquist: the count on an indentation widened to the rounding of a boundary pole is not corroborated by the narrower contour: %w", ErrAccuracyUnverified)
			unverified, gUnverified = cmp.Or(unverified, flag), cmp.Or(gUnverified, unverified, flag)
		}
		switch pick {
		case keepBase:
			return enc, enclosed, bd, unverified, nil
		case takeWidened:
			return genc, gencl, grown, gUnverified, nil
		}
		return zg + cr.lo - enclosed, enclosed, bd, cmp.Or(gUnverified, unverified), nil
	}
	return enc, enclosed, bd, unverified, err
}

const (
	keepBase = iota
	takeWidened
	addBack
)

// widenedVerdict decides between the base count zb and the widened count
// zg (see nyquistCount): keepBase, takeWidened, or addBack (zg + cr.lo on
// the base boundary), and whether the result is flagged. A count stands
// unflagged only where the two walks corroborate it: they agree with no
// pole added back, the base count lies in the added-back range, or the base
// count is below the widened one with none added back, which only an
// open-loop pole enclosed by the narrower contour explains. Otherwise the
// count rests on the first-order disks alone and is flagged.
func widenedVerdict(zb, zg int, cr closedLoopRing) (pick int, flagged bool) {
	switch {
	case zb == zg && cr.lo == 0:
		return keepBase, false
	case cr.failed || cr.outerAmb:
		if zb == zg {
			return keepBase, true
		}
		return takeWidened, true
	case zb >= zg+cr.lo && zb <= zg+cr.hi:
		return keepBase, false
	case cr.lo == 0:
		return takeWidened, zb > zg
	}
	return addBack, true
}

// nyquistPoles returns the open-loop poles that Nyquist counts and indents
// around: those of Poles, balanced first where A exceeds xGEEV's range. Where
// even the balanced A spans more than xGEEV keeps, it falls back to the
// eigenvalues of A as stored and returns ErrAccuracyUnverified alongside.
// Unverified descriptor poles of Poles are kept, with ErrAccuracyUnverified.
func nyquistPoles(sys *System) (poles []complex128, unverified, err error) {
	poles, err = sys.Poles()
	if errors.Is(err, ErrAccuracyUnverified) && poles != nil {
		return poles, err, nil
	}
	if errors.Is(err, ErrAccuracyUnverified) {
		if poles, err = sys.timeResponsePoles(); err == nil {
			unverified = fmt.Errorf("Nyquist: open-loop poles of A beyond the eigensolver's range after balancing: %w", ErrAccuracyUnverified)
		}
	}
	return poles, unverified, err
}

// nyquistBoundary groups the open-loop poles on the stability boundary into
// clusters sharing one indentation of the Nyquist contour.
type nyquistBoundary struct {
	continuous bool
	dt         float64
	clusters   []boundaryCluster
	cluster    []int     // per pole: index into clusters, or -1
	errs       []float64 // per pole: nyquistPoleErrors, nil if not computed
	errCap     float64   // cap on errs in the indent radius, the loose band
	unit       float64   // one rad/s in contour units (zero means one)
	grow       bool      // indent radii cover the pole errors
	widen      []float64 // per cluster: grown radius floor clearing closed-loop rounding disks, nil if none
	cut        []float64 // per cluster: base radius cut below closed-loop rounding disks, 0 if not cut; nil if none
}

type boundaryCluster struct {
	w0     float64
	spread float64 // max distance from center of a member pole folded to Im >= 0
}

// classifyNyquistBoundary puts on the boundary every pole within
// max(sqrt(eps)*max(1, |p|), errs[i]) of it, and every group of two or more
// poles within max(cbrt(eps)*max(1, |p|), errs[i]) of the boundary and of
// each other, each band capped at eps^(1/2) resp. eps^(1/3) times
// max(1, max|p|).
// Evaluating the response within sqrt(eps)*|p| of a pole is singular, the
// rounding of e^{jωdt}−p or jω−p being eps*|p|. errs (see nyquistPoleErrors)
// is the first-order error of a computed pole; it fails for a (near-)defective
// pole, whose m-fold split (eps*‖A‖)^(1/m) the caps eps^(1/m)*max|p| bound for
// m = 2 and 3 (eps^(1/m)*‖A‖ >= (eps*‖A‖)^(1/m) for ‖A‖ >= 1), so a band never
// exceeds them. errs = poleErrors() is computed only when some pole lies
// inside the loose cap but outside its own sqrt(eps) floor, the only case
// where it changes the result; when it is nil both bands are the caps.
// A cluster whose indentation would reach the real axis is centred on it.
func classifyNyquistBoundary(poles []complex128, poleErrors func() []float64, continuous bool, dt float64) nyquistBoundary {
	bd := nyquistBoundary{continuous: continuous, dt: dt, cluster: make([]int, len(poles))}
	// A finite pair of components can have a norm above MaxFloat64.
	halfScale := func(p complex128) float64 {
		return max(.5, math.Hypot(.5*real(p), .5*imag(p)))
	}
	maxHalf := .5
	for _, pole := range poles {
		maxHalf = max(maxHalf, halfScale(pole))
	}
	sqrt, cbrt := 2*math.Sqrt(eps()), 2*math.Cbrt(eps())
	single, loose := sqrt*maxHalf, cbrt*maxHalf
	dist := func(p complex128) float64 {
		if continuous {
			return math.Abs(real(p))
		}
		return math.Abs(cmplx.Abs(p) - 1)
	}
	singleBand := make([]float64, len(poles))
	looseBand := make([]float64, len(poles))
	var errs []float64
	computed := false
	for _, p := range poles {
		if d := dist(p); d < loose && d >= sqrt*halfScale(p) {
			errs, computed = poleErrors(), true
			break
		}
	}
	for i, p := range poles {
		if errs == nil {
			singleBand[i], looseBand[i] = single, loose
			continue
		}
		half := halfScale(p)
		singleBand[i] = min(max(sqrt*half, errs[i]), single)
		looseBand[i] = min(max(cbrt*half, errs[i]), loose)
	}

	on := make([]bool, len(poles))
	for i, p := range poles {
		on[i] = dist(p) < singleBand[i]
		if on[i] || dist(p) >= looseBand[i] {
			continue
		}
		for j, q := range poles {
			if j != i && dist(q) < looseBand[j] && cmplx.Abs(foldUpper(p)-foldUpper(q)) < looseBand[i]+looseBand[j] {
				on[i] = true
				break
			}
		}
	}

	if !computed && slices.Contains(on, true) {
		errs = poleErrors()
	}
	bd.errs, bd.errCap = errs, loose

	scale := 1.0
	if !continuous {
		scale = dt
	}
	// The contour uses local frequency in continuous time and angle
	// on the unit circle. A distant pole must not move its indentations.
	merge := 10 * math.Cbrt(eps())
	angles := make([]float64, len(poles))
	for i, p := range poles {
		bd.cluster[i] = -1
		if !on[i] {
			continue
		}
		angle := imag(foldUpper(p))
		if !continuous {
			angle = cmplx.Phase(foldUpper(p))
		}
		switch {
		case angle < nyquistIndentBase:
			angle = 0
		case !continuous && math.Pi-angle < nyquistIndentBase:
			angle = math.Pi
		}
		angles[i] = angle
		bd.assign(i, angle/scale, merge)
	}
	bd.updateSpreads(poles)

	snapped := false
	for i, k := range bd.cluster {
		if k < 0 {
			continue
		}
		c := bd.clusters[k]
		reach := 4 * c.spread
		switch {
		case angles[i] > 0 && angles[i] <= reach:
			angles[i], snapped = 0, true
		case !continuous && angles[i] < math.Pi && math.Pi-angles[i] <= reach:
			angles[i], snapped = math.Pi, true
		}
	}
	if snapped {
		bd.clusters = bd.clusters[:0]
		for i, k := range bd.cluster {
			if k >= 0 {
				bd.assign(i, angles[i]/scale, merge)
			}
		}
		bd.updateSpreads(poles)
	}

	order := make([]int, len(bd.clusters))
	for k := range order {
		order[k] = k
	}
	sort.Slice(order, func(a, b int) bool { return bd.clusters[order[a]].w0 < bd.clusters[order[b]].w0 })
	rank := make([]int, len(order))
	sorted := make([]boundaryCluster, len(order))
	for r, k := range order {
		rank[k] = r
		sorted[r] = bd.clusters[k]
	}
	bd.clusters = sorted
	for i, k := range bd.cluster {
		if k >= 0 {
			bd.cluster[i] = rank[k]
		}
	}
	return bd
}

// contourUnits scales the continuous frequency after classification, so
// the absolute band floor stays at its original frequency. The contour
// extends to 1000 times the largest pole, and the solve forms n times
// the pencil scale. G'(f s) = G(s) for A', B' = f A, f B and τ' = τ/f.
func (bd *nyquistBoundary) contourUnits(sys, loop *System, poles []complex128, omega []float64) (display, count *System, grid []float64, issue error) {
	if !bd.continuous || !slices.ContainsFunc(poles, func(p complex128) bool {
		return max(math.Abs(real(p)), math.Abs(imag(p))) > math.MaxFloat64/2048
	}) {
		return sys, loop, omega, nil
	}
	const f = 0x1p-32
	if !isFinite(sisoLoopDelay(sys) / f) {
		return nil, nil, nil, fmt.Errorf("Nyquist: delay exceeds contour frequency range: %w", ErrDelayUnsupported)
	}
	down := func(x float64) float64 {
		y := x * f
		if y/f != x && issue == nil {
			issue = fmt.Errorf("Nyquist: scaling the contour rounds model or frequency data: %w", ErrAccuracyUnverified)
		}
		return y
	}
	scale := func(m *mat.Dense) {
		r := m.RawMatrix()
		for i := range r.Rows {
			row := r.Data[i*r.Stride:][:r.Cols]
			for j, v := range row {
				row[j] = down(v)
			}
		}
	}
	model := func(s *System) *System {
		t := s.Copy()
		scale(t.A)
		scale(t.B)
		floats.Scale(1/f, t.InputDelay)
		floats.Scale(1/f, t.OutputDelay)
		if t.Delay != nil {
			t.Delay.Scale(1/f, t.Delay)
		}
		if t.LFT != nil {
			scale(t.LFT.B2)
			floats.Scale(1/f, t.LFT.Tau)
		}
		return t
	}
	display = model(sys)
	count = display
	if loop != sys {
		count = model(loop)
	}
	bd.unit, bd.errCap = f, down(bd.errCap)
	for i, c := range bd.clusters {
		bd.clusters[i] = boundaryCluster{w0: down(c.w0), spread: down(c.spread)}
	}
	for i, v := range bd.errs {
		bd.errs[i] = down(v)
	}
	for i, p := range poles {
		poles[i] = complex(down(real(p)), down(imag(p)))
	}
	grid = make([]float64, len(omega))
	for i, w := range omega {
		grid[i] = down(w)
	}
	return display, count, grid, issue
}

// nyquistPoleErrors returns, per pole of sys.Poles(), the first-order bound
// u·‖Â‖_F·κᵢ on its eigenvalue error, with Â the balanced A (DGEBAL
// permutation and power-of-two scaling, a similarity), κᵢ = ‖xᵢ‖‖yᵢ‖/|yᵢᴴxᵢ|
// the normwise condition number from Â's right and left eigenvectors and
// u = 2n·eps the backward-error unit of the QR algorithm (as in
// multipleRoots), plus the distance from the pole to the matched eigenvalue
// of the vector factorization. A small pole beside a huge one is thus
// resolved to its own error, not to sqrt(eps) of the spectral radius, and a
// graded A to the error of its balanced form, not of its largest entry. For
// a descriptor model the bound is descriptorPoleErrors, widened over split
// clusters by widenClusterErrors. It returns nil for
// descriptor models with internal delays, when the balanced A still spans
// more than xGEEV keeps, and when the factorization fails.
func nyquistPoleErrors(sys *System, poles []complex128) []float64 {
	n := len(poles)
	if n == 0 {
		return nil
	}
	if sys.IsDescriptor() {
		if sys.LFT != nil {
			return nil
		}
		return widenClusterErrors(poles, descriptorPoleErrors(sys.A, sys.E, poles))
	}
	a := sys.A
	if sys.LFT != nil {
		zd, err := sys.zeroDelayApprox()
		if err != nil {
			return nil
		}
		a = zd.A
	}
	if r, _ := a.Dims(); r != n {
		return nil
	}
	vals, band, ok := balancedEigenErrors(a, nil)
	if !ok {
		return nil
	}
	errs := make([]float64, n)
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

// descriptorClusterStraddles reports whether, for a delay-free descriptor
// model, the poles counted off the boundary (bd.cluster < 0) contain a
// cluster with members on both sides of the stability boundary. Poles i and
// j share a cluster (transitively) when |pᵢ − pⱼ| ≤ 2·min(errᵢ, errⱼ), errs
// from nyquistPoleErrors (so widened by widenClusterErrors): each lies
// within the other's error bound, the split of a near-defective pole, whose
// members' sides first-order bounds do not decide.
func descriptorClusterStraddles(sys *System, poles []complex128, bd nyquistBoundary) bool {
	if !sys.IsDescriptor() || sys.LFT != nil {
		return false
	}
	continuous := sys.IsContinuous()
	outside := make([]bool, len(poles))
	var in, out bool
	for i, p := range poles {
		if bd.cluster[i] >= 0 {
			continue
		}
		outside[i] = poleOutsideStabilityBoundary(p, continuous, 0)
		in, out = in || !outside[i], out || outside[i]
	}
	if !in || !out {
		return false
	}
	errs := bd.errs
	if errs == nil {
		errs = nyquistPoleErrors(sys, poles)
	}
	root := make([]int, len(poles))
	for i := range root {
		root[i] = i
	}
	find := func(i int) int {
		for root[i] != i {
			root[i] = root[root[i]]
			i = root[i]
		}
		return i
	}
	for i := range poles {
		for j := i + 1; j < len(poles); j++ {
			if bd.cluster[i] < 0 && bd.cluster[j] < 0 && cmplx.Abs(poles[i]-poles[j]) <= 2*min(errs[i], errs[j]) {
				root[find(i)] = find(j)
			}
		}
	}
	side := make(map[int]bool)
	for i := range poles {
		if bd.cluster[i] >= 0 {
			continue
		}
		r := find(i)
		if s, ok := side[r]; ok && s != outside[i] {
			return true
		}
		side[r] = outside[i]
	}
	return false
}

// widenClusterErrors widens first-order pole bounds over split clusters,
// where they fail: poles i and j with |pᵢ − pⱼ| ≤ 2·min(errᵢ, errⱼ) form a
// cluster (transitively); a pole within min(errⱼ, d) of a member j, d the
// cluster's diameter, joins it, its own bound notwithstanding (a member
// whose computed eigenvector misses the split). Each pole of a cluster of
// two or more gets at least its largest distance to another member.
func widenClusterErrors(poles []complex128, errs []float64) []float64 {
	n := len(poles)
	root := make([]int, n)
	for i := range root {
		root[i] = i
	}
	find := func(i int) int {
		for root[i] != i {
			root[i] = root[root[i]]
			i = root[i]
		}
		return i
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			if cmplx.Abs(poles[i]-poles[j]) <= 2*min(errs[i], errs[j]) {
				root[find(i)] = find(j)
			}
		}
	}
	clusters := make(map[int][]int)
	for i := range n {
		clusters[find(i)] = append(clusters[find(i)], i)
	}
	wide := slices.Clone(errs)
	for _, members := range clusters {
		if len(members) < 2 {
			continue
		}
		d := 0.0
		for _, i := range members {
			for _, j := range members {
				d = max(d, cmplx.Abs(poles[i]-poles[j]))
			}
		}
		all := slices.Clone(members)
		for i := range n {
			if find(i) == find(members[0]) {
				continue
			}
			for _, j := range members {
				if cmplx.Abs(poles[i]-poles[j]) <= min(errs[j], d) {
					all = append(all, i)
					break
				}
			}
		}
		for _, i := range all {
			for _, j := range all {
				wide[i] = max(wide[i], cmplx.Abs(poles[i]-poles[j]))
			}
		}
	}
	return wide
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
// u·(‖Â‖₂ + ‖F̂‖_F)·κᵢ, u = 2n·eps, where F̂ is the entrywise rounding
// bound f of a's own formation (nil for none) carried through the same
// balancing; ok is false when the balanced matrix still spans more than
// xGEEV keeps or the factorization fails.
func balancedEigenErrors(a, f *mat.Dense) (vals []complex128, errs []float64, ok bool) {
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
	u := 2 * float64(n) * eps() * (mat.Norm(bal, 2) + formationNorm(f, scale, ilo, ihi))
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

// formationNorm returns ‖D⁻¹PᵀfPD‖_F for the DGEBAL permutation P and
// scaling D recorded in scale, ilo and ihi; 0 for a nil f.
func formationNorm(f *mat.Dense, scale []float64, ilo, ihi int) float64 {
	if f == nil {
		return 0
	}
	n := len(scale)
	perm := make([]int, n)
	for i := range perm {
		perm[i] = i
	}
	for j := n - 1; j > ihi; j-- {
		k := int(scale[j])
		perm[j], perm[k] = perm[k], perm[j]
	}
	for j := range ilo {
		k := int(scale[j])
		perm[j], perm[k] = perm[k], perm[j]
	}
	d := func(i int) float64 {
		if i < ilo || i > ihi {
			return 1
		}
		return scale[i]
	}
	raw := f.RawMatrix()
	v := make([]float64, 0, n*n)
	for i := range n {
		for j := range n {
			v = append(v, raw.Data[perm[i]*raw.Stride+perm[j]]*d(j)/d(i))
		}
	}
	return floats.Norm(v, 2)
}

// assign puts pole i in the cluster at w0.
func (bd *nyquistBoundary) assign(i int, w0, tol float64) {
	k := slices.IndexFunc(bd.clusters, func(c boundaryCluster) bool {
		gap := math.Abs(c.w0 - w0)
		if bd.continuous {
			return gap < tol*max(1, c.w0, w0)
		}
		return gap*bd.dt < tol
	})
	if k < 0 {
		k = len(bd.clusters)
		bd.clusters = append(bd.clusters, boundaryCluster{w0: w0})
	}
	bd.cluster[i] = k
}

// A very short gap between local indentations can make a contour solve
// singular. A joint detour changes the walk but preserves band membership.
func (bd nyquistBoundary) originIndent(poles []complex128) nyquistBoundary {
	bd.clusters = []boundaryCluster{{}}
	bd.cluster = slices.Clone(bd.cluster)
	for i, k := range bd.cluster {
		if k >= 0 {
			bd.cluster[i] = 0
		}
	}
	bd.cut, bd.widen, bd.grow = nil, nil, false
	bd.updateSpreads(poles)
	return bd
}

func (bd *nyquistBoundary) updateSpreads(poles []complex128) {
	for k := range bd.clusters {
		bd.clusters[k].spread = 0
	}
	for i, p := range poles {
		if k := bd.cluster[i]; k >= 0 {
			c := &bd.clusters[k]
			c.spread = max(c.spread, cmplx.Abs(foldUpper(p)-bd.center(c.w0)))
		}
	}
}

func foldUpper(p complex128) complex128 {
	if imag(p) < 0 {
		return cmplx.Conj(p)
	}
	return p
}

// center is the boundary point at frequency w0.
func (bd nyquistBoundary) center(w0 float64) complex128 {
	if bd.continuous {
		return complex(0, w0)
	}
	switch theta := w0 * bd.dt; {
	case theta == 0:
		return 1
	case theta >= math.Pi*(1-1e-12):
		return -1
	default:
		return cmplx.Exp(complex(0, theta))
	}
}

// indentRadius sizes the detour around cluster k so it covers the cluster's
// split poles and twice their rounding errors (the poles of the stored
// model may lie anywhere within those, and the response is singular there),
// and no other open-loop pole. As for the bands, an error is capped at
// cbrt(eps)*max(1, max|p|): the first-order bound of a defective pole (a
// double integrator) is meaningless, and its detour would swallow
// closed-loop poles.
func (bd nyquistBoundary) indentRadius(k int, poles []complex128) (r, r0 float64) {
	c := bd.clusters[k]
	r0 = max(bd.indentBase(k), 4*c.spread)
	if bd.cut != nil && bd.cut[k] > 0 {
		r0 = bd.cut[k]
	}
	r = r0
	for i := range poles {
		if bd.grow && bd.cluster[i] == k && bd.errs != nil {
			r = max(r, 2*min(bd.errs[i], bd.errCap))
		}
	}
	if bd.grow && bd.widen != nil && r > r0 {
		r = max(r, bd.widen[k])
	}
	lim := bd.indentLimit(k, poles)
	return min(r, lim), min(r0, lim)
}

// indentLimit is a quarter of the distance from cluster k's center to the
// nearest pole outside it, the most an indentation may reach.
func (bd nyquistBoundary) indentLimit(k int, poles []complex128) float64 {
	center := bd.center(bd.clusters[k].w0)
	lim := math.Inf(1)
	for i, pole := range poles {
		if bd.cluster[i] != k {
			lim = min(lim, cmplx.Abs(pole-center)/4)
		}
	}
	return lim
}

// indentBase is the smallest indentation radius around cluster k.
func (bd nyquistBoundary) indentBase(k int) float64 {
	if bd.continuous {
		return nyquistIndentBase * math.Max(cmp.Or(bd.unit, 1), bd.clusters[k].w0)
	}
	return nyquistIndentBase
}

// widens reports whether bd.grow widens some indentation past its base.
func (bd nyquistBoundary) widens(poles []complex128) bool {
	bd.grow = true
	for k := range bd.clusters {
		if r, r0 := bd.indentRadius(k, poles); r > r0 {
			return true
		}
	}
	return false
}

// closedLoopInGrownIndent reports whether a closed-loop pole under unit
// negative feedback may lie in the part of an indentation that grew to cover
// pole rounding errors, where the winding does not count it: a closed-loop
// eigenvalue of the balanced matrix lies in the ring between the base and
// widened radius by more than its first-order rounding error. One within
// that error of the ring's edge lies within rounding of the contour, and
// either verdict holds for it; clearBase has already cut the base radius
// clear of those outside the stability boundary by more than their
// rounding.
func (bd nyquistBoundary) closedLoopInGrownIndent(cl closedLoopEigenvalues, poles []complex128) bool {
	cr := bd.closedLoopRing(cl, poles)
	return cr.failed || cr.inside
}

// closedLoopRing places the closed-loop poles against the widened parts of
// the indentations (rings between base and widened radius). Counts are of
// poles outside the stability boundary, which the base contour counts and
// the widened one leaves out.
type closedLoopRing struct {
	failed bool // the closed-loop eigenvalues are not available
	inside bool // an eigenvalue lies in a ring by more than its rounding
	// lo counts eigenvalues in a ring and outside the stability boundary,
	// both by more than their rounding; hi adds those that may be counted
	// either way: within their rounding of the boundary, or of the base
	// indentation (clearBase leaves none there outside the boundary by more
	// than its rounding unless it flags the count).
	lo, hi int
	// outerAmb reports an eigenvalue that may lie outside the boundary
	// within its rounding of a ring's outer edge: the widened walk may or
	// may not have left it out.
	outerAmb bool
}

// closedLoopEigenvalues are the eigenvalues of the balanced A − BC/(1+D)
// with their first-order rounding errors (balancedEigenErrors, including
// the rounding of forming A − BC/(1+D), which BC may make far larger than
// the closed loop itself), all multiplied by scale. The loop is formed in
// the coordinates that balance A (DGEBAL scaling, exact powers of two), so
// a graded A does not push entries out of range, and a closed loop whose
// entries still exceed the floating-point range is scaled by a power of two
// first. ok is false when they are not available.
type closedLoopEigenvalues struct {
	vals  []complex128
	errs  []float64
	scale float64
	ok    bool
}

func newClosedLoopEigenvalues(sys *System) closedLoopEigenvalues {
	den := 1 + sys.D.At(0, 0)
	if den == 0 {
		return closedLoopEigenvalues{}
	}
	n, _, _ := sys.Dims()
	a := mat.DenseCopyOf(sys.A)
	ar := a.RawMatrix()
	d := make([]float64, n)
	gonum.Implementation{}.Dgebal(lapack.Scale, n, ar.Data, ar.Stride, d)
	b, c := mat.NewVecDense(n, nil), mat.NewVecDense(n, nil)
	for i := range n {
		b.SetVec(i, sys.B.At(i, 0)/d[i])
		c.SetVec(i, sys.C.At(0, i)*d[i])
	}
	bmax, cmax := mat.Norm(b, math.Inf(1)), mat.Norm(c, math.Inf(1))
	if math.IsInf(bmax, 0) || math.IsInf(cmax, 0) {
		return closedLoopEigenvalues{}
	}
	if bmax == 0 || cmax == 0 {
		bmax, cmax = 1, 1
	}
	top := max(math.Logb(maxAbsEntry(a)), math.Logb(bmax)+math.Logb(cmax)-math.Logb(math.Abs(den)))
	k := max(0, int(top)-900)
	scale := math.Ldexp(1, -k)
	acl := mat.NewDense(n, n, nil)
	acl.Outer(-scale/den, b, c)
	if !allFiniteDense(acl) {
		acl.Outer(-1/den, b, c)
		acl.Scale(scale, acl)
	}
	sa := mat.DenseCopyOf(a)
	sa.Scale(scale, sa)
	acl.Add(acl, sa)
	if !allFiniteDense(acl) {
		return closedLoopEigenvalues{}
	}
	vals, errs, ok := balancedEigenErrors(acl, closedLoopFormationBound(a, b, c, scale, den))
	return closedLoopEigenvalues{vals, errs, scale, ok}
}

// closedLoopFormationBound returns scale·(|A| + (|b|+η)(|c|+η)ᵀ/|den|) + η
// entrywise, η = 2⁻¹⁰⁷⁴: the size of the terms whose rounding forms
// scale·(A − bcᵀ/den), plus the absolute rounding of an entry scaled or
// multiplied into the subnormal range, which balancing can magnify far
// beyond the closed loop's own norm.
func closedLoopFormationBound(a *mat.Dense, b, c *mat.VecDense, scale, den float64) *mat.Dense {
	const eta = 0x1p-1074
	n, _ := a.Dims()
	f := mat.NewDense(n, n, nil)
	raw := f.RawMatrix()
	ar := a.RawMatrix()
	s := scale / math.Abs(den)
	for i := range n {
		bi := math.Abs(b.AtVec(i)) + eta
		for j := range n {
			cj := math.Abs(c.AtVec(j)) + eta
			bc := bi * s * cj
			if math.IsInf(bc, 0) {
				bc = bi / math.Abs(den) * cj * scale
			}
			raw.Data[i*raw.Stride+j] = math.Abs(ar.Data[i*ar.Stride+j])*scale + bc + eta
		}
	}
	return f
}

// nyquistClosedLoop returns the closed-loop eigenvalues of a delay-free
// state-space loop, or of a discrete delay loop with its delays absorbed;
// they are not available (ok false) for a descriptor model, an LFT or a
// continuous delay loop, whose closed-loop poles they are not.
func nyquistClosedLoop(sys *System) closedLoopEigenvalues {
	if sys.IsDescriptor() {
		return closedLoopEigenvalues{}
	}
	if sys.HasDelay() {
		n, _, _ := sys.Dims()
		if sys.IsContinuous() || float64(n)+sisoLoopDelay(sys) > maxAbsorbedStates {
			return closedLoopEigenvalues{}
		}
		ab, err := sys.absorbDelay(AbsorbAll)
		if err != nil || ab.HasDelay() {
			return closedLoopEigenvalues{}
		}
		sys = ab
	}
	if sys.LFT != nil {
		return closedLoopEigenvalues{}
	}
	return newClosedLoopEigenvalues(sys)
}

// baseClearance is the outcome of clearBase.
type baseClearance struct {
	reached   bool // a closed-loop rounding disk may reach into a base indentation on the unstable side, or the eigenvalues are not available
	cut       bool // some base radius was cut clear of the disks
	uncleared bool // some reached indentation could not be cut clear
	// hidden counts eigenvalues inside a reached base indentation and
	// outside the stability boundary, both by more than their rounding;
	// hiddenUncleared those of indentations left uncut.
	hidden, hiddenUncleared int
	// ring, when set, bounds the closed-loop poles the cut indentations
	// uncover: hidden ones at least, every disk that reached them at most.
	ring   bool
	ringLo int
	ringHi int
}

// clearBase cuts each base indentation (bd.cut) below the first-order
// rounding disks of the closed-loop eigenvalues that reach into it on the
// unstable side, a disk straddling the boundary included: the base contour
// would leave those poles out of the count. The cut radius (cutRadius) stays
// clear of the rounding of the cluster's open-loop poles: it covers those
// whose rounding reaches the stability boundary, and passes the others
// outside their rounding, so a member left outside on the unstable side is
// enclosed (uncoveredOutside). An
// indentation where no such radius lies below the nearest disk, whose poles
// have no error bounds, or whose cut radius the contour cannot resolve is
// left uncut. Unavailable eigenvalues leave every indentation uncut. The
// radius depends only on the disks and the rounding, never on an absolute
// scale, so the count is invariant under power-of-two time scaling.
func (bd *nyquistBoundary) clearBase(cl closedLoopEigenvalues, poles []complex128) baseClearance {
	var cb baseClearance
	if len(bd.clusters) == 0 {
		return cb
	}
	if !cl.ok {
		cb.reached, cb.uncleared = true, true
		return cb
	}
	g := *bd
	g.grow, g.widen, g.cut = false, nil, nil
	sc := cl.scale
	cut := make([]float64, len(bd.clusters))
	for k, c := range bd.clusters {
		_, r0 := g.indentRadius(k, poles)
		ctr := bd.center(c.w0) * complex(sc, 0)
		r0s := r0 * sc
		reach, hidden, reached := false, 0, 0
		m := math.Inf(1)
		for i, z := range cl.vals {
			e := cl.errs[i]
			side := real(z)
			if !bd.continuous {
				side = cmplx.Abs(z) - sc
			}
			d := cmplx.Abs(foldUpper(z) - ctr)
			if side < -e || !(d-e < r0s) {
				continue
			}
			reach, m, reached = true, min(m, d-e), reached+1
			if side > e && d+e < r0s {
				hidden++
			}
		}
		if !reach {
			continue
		}
		cb.reached, cb.hidden = true, cb.hidden+hidden
		r, ok := bd.cutRadius(k, poles, m/sc)
		if !ok {
			cb.uncleared, cb.hiddenUncleared = true, cb.hiddenUncleared+hidden
			continue
		}
		cut[k], cb.cut = r, true
		cb.ringLo, cb.ringHi = cb.ringLo+hidden, cb.ringHi+reached
	}
	cb.ring = cb.cut
	if cb.cut {
		bd.cut = cut
	}
	return cb
}

// cutLimits returns what a cut indentation around cluster k must respect
// of its members' rounding (errors capped at errCap): lo, the radius it
// must exceed to cover the members whose rounding disks reach the
// stability boundary (twice their distance from the center plus rounding),
// and the annuli of the others (distance ± twice the rounding) it must not
// cut. known is false when the poles have no error bounds.
func (bd nyquistBoundary) cutLimits(k int, poles []complex128) (lo float64, bands [][2]float64, known bool) {
	if bd.errs == nil {
		return 0, nil, false
	}
	ctr := bd.center(bd.clusters[k].w0)
	for i, p := range poles {
		if bd.cluster[i] != k {
			continue
		}
		e := min(bd.errs[i], bd.errCap)
		d := cmplx.Abs(foldUpper(p) - ctr)
		side := real(p)
		if !bd.continuous {
			side = cmplx.Abs(p) - 1
		}
		if math.Abs(side) <= e {
			lo = max(lo, 2*(d+e))
			continue
		}
		bands = append(bands, [2]float64{d - 2*e, d + 2*e})
	}
	return lo, bands, true
}

// cutRadius returns the cut radius for cluster k below m: the midpoint of
// the highest interval of (lo, m) clear of the members' annuli
// (cutLimits), or ok false where there is none the contour resolves.
func (bd nyquistBoundary) cutRadius(k int, poles []complex128, m float64) (r float64, ok bool) {
	lo, bands, known := bd.cutLimits(k, poles)
	if !known {
		return 0, false
	}
	hi := m
	for moved := true; moved; {
		moved = false
		for _, b := range bands {
			if b[0] < hi && b[1] >= hi {
				hi, moved = b[0], true
			}
		}
	}
	a := lo
	for _, b := range bands {
		if b[1] < hi && b[1] > a {
			a = b[1]
		}
	}
	r = (a + hi) / 2
	minR := bd.minCutRadius(bd.center(bd.clusters[k].w0))
	if !(a < hi) || !(r > minR) {
		return 0, false
	}
	return r, true
}

// radiusClear reports whether a disk of radius rho around cluster k's
// center covers the members whose rounding reaches the stability boundary
// and cuts no other member's rounding (cutLimits).
func (bd nyquistBoundary) radiusClear(k int, poles []complex128, rho float64) bool {
	lo, bands, known := bd.cutLimits(k, poles)
	if !known || !(rho > lo) || !(rho > bd.minCutRadius(bd.center(bd.clusters[k].w0))) {
		return false
	}
	for _, b := range bands {
		if rho > b[0] && rho < b[1] {
			return false
		}
	}
	return true
}

// minCutRadius is the smallest indentation radius around center the
// contour resolves: a few ulps of the center and above underflow.
func (bd nyquistBoundary) minCutRadius(center complex128) float64 {
	return max(0x1p-1000, 64*eps()*cmplx.Abs(center))
}

// nyquistModulusSamples is the initial sample count of curveTurn, and
// nyquistModulusDepth its bisection depth.
const (
	nyquistModulusSamples = 64
	nyquistModulusDepth   = 20
)

// clearBaseByModulus is clearBase where the closed-loop eigenvalues are not
// available (descriptor models, LFTs, continuous delay loops). A disk around
// a cluster's center hides no closed-loop pole when 1 + L has no zeros in
// its half on the unstable side (halfDiskClear, continuous loops), or when L
// has no zeros in the whole disk and |L| > 2 on its circle (modulusDisk):
// then 1/L is analytic in the disk and, by the maximum modulus principle,
// |L| > 1 inside, so 1 + L does not vanish. L has no zeros in the disk when
// its winding about 0 along the circle is minus the number of open-loop
// poles inside, those of the cluster (no other pole lies within
// indentLimit); a pole that L cancels makes the winding larger and fails
// the test. The base disk is tested first and is kept where it passes.
// Otherwise smaller disks are tested, down to the cluster's open-loop
// rounding (radiusClear), and the first that passes is the cut radius; the
// walk then counts the closed-loop poles between it and the base radius. A
// loop with internal delays whose delay network is not acyclic, whose
// response may have poles other than the open-loop poles counted, is left
// uncut, as is a disk where no radius passes.
func (bd *nyquistBoundary) clearBaseByModulus(sys *System, poles []complex128) baseClearance {
	var cb baseClearance
	if n, _, _ := sys.Dims(); sys.HasInternalDelay() && !lftDelayLoopAcyclic(sys, n) {
		cb.reached, cb.uncleared = true, true
		return cb
	}
	path, err := newNyquistPath(sys)
	if err != nil {
		cb.reached, cb.uncleared = true, true
		return cb
	}
	g := *bd
	g.grow, g.widen, g.cut = false, nil, nil
	cut := make([]float64, len(bd.clusters))
	for k, c := range bd.clusters {
		_, r0 := g.indentRadius(k, poles)
		ctr := bd.center(c.w0)
		inside := func(rho float64) int {
			m := 0
			for i, p := range poles {
				if bd.cluster[i] == k && cmplx.Abs(p-ctr) < rho {
					m++
				}
			}
			return m
		}
		clear := func(rho float64) (minAbs float64, pass bool) {
			if bd.halfDiskClear(path, k, ctr, rho, poles) {
				return 0, true
			}
			return path.modulusDisk(ctr, rho, !bd.continuous, inside(rho))
		}
		minAbs, pass := clear(r0)
		if pass {
			continue
		}
		cb.reached = true
		lo, _, _ := bd.cutLimits(k, poles)
		lo = max(lo, bd.minCutRadius(ctr))
		rho := r0
		cleared := false
		for range 64 {
			m := max(inside(rho), 1)
			step := 0.5
			if minAbs > 0 && minAbs < 1 {
				step = min(step, math.Pow(minAbs/4, 1/float64(m)))
			}
			if rho = rho * max(step, 0x1p-60); !(rho > lo) {
				break
			}
			if !bd.radiusClear(k, poles, rho) {
				minAbs = 0
				continue
			}
			if minAbs, pass = clear(rho); pass {
				cleared = true
				break
			}
		}
		if !cleared {
			cb.uncleared = true
			continue
		}
		cut[k], cb.cut = rho, true
	}
	if cb.cut {
		bd.cut = cut
	}
	return cb
}

// halfDiskClear reports, for a continuous loop, that 1 + L has no zeros in
// the half-disk of radius r around ctr on the unstable side: the winding of
// 1 + L along its edge plus the most open-loop poles it may hold (members
// of cluster k computed on that side or within their rounding of the axis)
// is 0 (halfDiskZeros), and the zero count, never negative, is at most that.
func (bd nyquistBoundary) halfDiskClear(path *nyquistPath, k int, ctr complex128, r float64, poles []complex128) bool {
	if !bd.continuous || bd.errs == nil {
		return false
	}
	right := 0
	for i, p := range poles {
		if bd.cluster[i] == k && real(p) >= -min(bd.errs[i], bd.errCap) && cmplx.Abs(p-ctr) < r {
			right++
		}
	}
	z, ok := path.halfDiskZeros(ctr, r, right)
	return ok && z == 0
}

// modulusDisk reports whether |L| > 2 on the circle of radius rho around
// center and L winds −m times about 0 along it (see clearBaseByModulus);
// minAbs is the smallest |L| sampled. For a discrete loop the circle is
// center·(1 + rho·e^{jφ}).
func (p *nyquistPath) modulusDisk(center complex128, rho float64, discrete bool, m int) (minAbs float64, pass bool) {
	circle := func(phi float64) complex128 {
		d := complex(rho, 0) * cmplx.Exp(complex(0, phi))
		if discrete {
			return center * (1 + d)
		}
		return center + d
	}
	turn, minAbs, ok := p.curveTurn(circle, 0, 2*math.Pi, func(v complex128) complex128 { return v })
	return minAbs, ok && minAbs > 2 && int(math.Round(turn/(2*math.Pi))) == -m
}

// halfDiskZeros counts the zeros of 1 + L in the half-disk of radius r
// around center on the unstable side of a continuous loop, by the argument
// principle along its boundary (the arc, then the axis back through the
// cluster), given the open-loop poles inside, p. ok is false where the walk
// fails.
func (p *nyquistPath) halfDiskZeros(center complex128, r float64, poles int) (zeros int, ok bool) {
	one := func(v complex128) complex128 { return 1 + v }
	arc := func(phi float64) complex128 { return center + complex(r, 0)*cmplx.Exp(complex(0, phi)) }
	ta, _, ok := p.curveTurn(arc, -math.Pi/2, math.Pi/2, one)
	if !ok {
		return 0, false
	}
	axis := func(t float64) complex128 { return center + complex(0, t) }
	tb, _, ok := p.curveTurn(axis, r, -r, one)
	if !ok {
		return 0, false
	}
	return int(math.Round((ta+tb)/(2*math.Pi))) + poles, true
}

// curveTurn walks the curve f from parameter a to b, refining until g(L)
// turns by at most π/4 and changes modulus by at most a factor √2 between
// neighbours; it returns the total turn of g(L), the least |L| sampled, and
// false where a point fails to evaluate or refinement runs out.
func (p *nyquistPath) curveTurn(f func(float64) complex128, a, b float64, g func(complex128) complex128) (turn, minAbs float64, ok bool) {
	at := func(t float64) (complex128, bool) {
		v, err := p.at(f(t))
		if err != nil || cmplx.IsNaN(v) || cmplx.IsInf(v) {
			return 0, false
		}
		minAbs = min(minAbs, cmplx.Abs(v))
		return v, true
	}
	var walk func(ta, tb float64, va, vb complex128, depth int) bool
	walk = func(ta, tb float64, va, vb complex128, depth int) bool {
		ga, gb := g(va), g(vb)
		ra, rb := cmplx.Abs(ga), cmplx.Abs(gb)
		if phaseStep(ga, gb) <= math.Pi/4 && max(ra, rb) <= math.Sqrt2*min(ra, rb) {
			turn += cmplx.Phase(gb / ga)
			return true
		}
		if depth >= nyquistModulusDepth {
			return false
		}
		tm := (ta + tb) / 2
		vm, ok := at(tm)
		return ok && walk(ta, tm, va, vm, depth+1) && walk(tm, tb, vm, vb, depth+1)
	}
	minAbs = math.Inf(1)
	prev, ok := at(a)
	if !ok {
		return 0, 0, false
	}
	prevT := a
	for j := 1; j <= nyquistModulusSamples; j++ {
		t := a + (b-a)*float64(j)/nyquistModulusSamples
		v, ok := at(t)
		if !ok || !walk(prevT, t, prev, v, 0) {
			return 0, minAbs, false
		}
		prev, prevT = v, t
	}
	return turn, minAbs, true
}

// clearClosedLoop sets bd.widen so that each grown radius lies clear of the
// rounding disks of closed-loop poles that may lie outside the stability
// boundary (it grows past a disk it would cut); the poles it then leaves out
// are counted from the eigenvalues. A disk it cannot pass short of the other
// open-loop poles (indentLimit) leaves the radius where it is.
func (bd *nyquistBoundary) clearClosedLoop(cl closedLoopEigenvalues, poles []complex128) {
	if !cl.ok {
		return
	}
	g := *bd
	g.grow, g.widen = true, nil
	bd.widen = make([]float64, len(bd.clusters))
	for k, c := range bd.clusters {
		r, r0 := g.indentRadius(k, poles)
		if !(r > r0) {
			continue
		}
		ctr := bd.center(c.w0) * complex(cl.scale, 0)
		r, lim := r*cl.scale, bd.indentLimit(k, poles)*cl.scale
		for range len(cl.vals) + 1 {
			moved := false
			for i, z := range cl.vals {
				d, e := cmplx.Abs(foldUpper(z)-ctr), cl.errs[i]
				side := real(z)
				if !bd.continuous {
					side = cmplx.Abs(z) - cl.scale
				}
				if next := (d + e) * (1 + 4*eps()); side >= -e && math.Abs(d-r) <= e && next < lim {
					r, moved = next, true
				}
			}
			if !moved {
				break
			}
		}
		bd.widen[k] = r / cl.scale
	}
}

// closedLoopRing places the closed-loop eigenvalues against bd's rings.
func (bd nyquistBoundary) closedLoopRing(cl closedLoopEigenvalues, poles []complex128) closedLoopRing {
	type annulus struct {
		center complex128
		r, r0  float64
	}
	var grown []annulus
	for k, c := range bd.clusters {
		if r, r0 := bd.indentRadius(k, poles); r > r0 {
			grown = append(grown, annulus{bd.center(c.w0), r, r0})
		}
	}
	if len(grown) == 0 {
		return closedLoopRing{}
	}
	if !cl.ok {
		return closedLoopRing{failed: true}
	}
	scale := cl.scale
	var cr closedLoopRing
	for i, z := range cl.vals {
		e := cl.errs[i]
		side := real(z)
		if !bd.continuous {
			side = cmplx.Abs(z) - scale
		}
		for _, g := range grown {
			ctr, r0, r := g.center*complex(scale, 0), g.r0*scale, g.r*scale
			d := cmplx.Abs(foldUpper(z) - ctr)
			if !(d > r0-e && d < r+e) || side < -e {
				if d > r0+e && d < r-e {
					cr.inside = true
				}
				continue
			}
			switch {
			case math.Abs(d-r) <= e:
				cr.outerAmb = true
			case d > r0+e && side > e:
				cr.lo++
				cr.hi++
			default:
				cr.hi++
			}
			if d > r0+e && d < r-e {
				cr.inside = true
			}
		}
	}
	return cr
}

// uncoveredOutside counts the boundary poles outside the stability boundary
// that their cluster's indentation cannot cover without reaching another
// pole: the contour encloses them, so the argument principle counts them
// with the poles outside the boundary, while RHPPoles keeps the band verdict.
func (bd nyquistBoundary) uncoveredOutside(poles []complex128) int {
	n := 0
	for k, c := range bd.clusters {
		r, _ := bd.indentRadius(k, poles)
		center := bd.center(c.w0)
		for i, p := range poles {
			if bd.cluster[i] == k && poleOutsideStabilityBoundary(p, bd.continuous, 0) && !(cmplx.Abs(foldUpper(p)-center) < r) {
				n++
			}
		}
	}
	return n
}

func autoNyquistFreqs(sys *System, poles []complex128, bd nyquistBoundary, nPoints int) []float64 {
	if nPoints <= 0 {
		nPoints = 500
	}

	td := newTimeDomain(sys.Dt)
	natFreqs := make([]float64, 0, len(poles))
	for i, p := range poles {
		if k := bd.cluster[i]; k >= 0 && bd.clusters[k].w0 == 0 {
			continue
		}
		wn := td.naturalFrequency(p)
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

	for _, c := range bd.clusters {
		w0 := c.w0
		if w0 == 0 {
			continue
		}
		lo := max(w0*0.99, wMin)
		hi := min(w0*1.01, wMax)
		if lo < hi {
			omega = append(omega, logspace(math.Log10(lo), math.Log10(hi), 30)...)
		}
	}

	sort.Float64s(omega)
	deduped := omega[:1]
	for i := 1; i < len(omega); i++ {
		if omega[i]-deduped[len(deduped)-1] > 1e-12*omega[i] {
			deduped = append(deduped, omega[i])
		}
	}

	filtered := deduped[:0]
	for _, w := range deduped {
		tooClose := false
		for _, c := range bd.clusters {
			if c.w0 > 0 && math.Abs(w-c.w0) < 1e-4*c.w0 {
				tooClose = true
				break
			}
		}
		if !tooClose {
			filtered = append(filtered, w)
		}
	}
	return filtered
}

var errNeutralDelayTail = fmt.Errorf("delay loop tail |L(jω)| < 1 not certified (neutral, |L(j∞)| may reach 1): %w", errDelayLoopUnsupported)

var errNyquistIndent = fmt.Errorf("boundary poles too close to indent separately: %w", ErrSingularTransform)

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

const (
	nyquistIndentBase   = 1e-4
	nyquistMaxPhaseStep = math.Pi / 4
	nyquistMaxDepth     = 30
	nyquistTailRatio    = 0.1
	nyquistMaxFreq      = 1e15
	nyquistOnContourTol = 1e-12
	// nyquistDelayResolution is the ωτ past which a delay loop's closed-loop
	// roots near the axis, at Re s ~ 2π/(ωτ²) for a high-gain loop, fall
	// within the on-contour tolerance of 1+L.
	nyquistDelayResolution = 1e5
)

// nyquistPath samples the loop response along the positive-frequency half of
// the Nyquist contour, bisecting wherever arg(1+L) moves by more than
// nyquistMaxPhaseStep between neighbours so the winding count is not aliased.
type nyquistPath struct {
	sys   *System
	eval  func(frequencyPoint, []complex128) error
	buf   []complex128
	vals  []complex128
	seeds []float64
	// tau is seconds below wDelay in continuous time, samples on the discrete contour.
	tau, wDelay  float64
	unitCircle   bool
	checkChord   bool
	dynamicChord *nyquistDynamicChord
	tailLim      float64 // tail bound on limsup |L(jω)|, > 0 with LFT feedthrough D12·D21 even when D11 = 0
	// envelope bounds |L| at the last sample over all delay values, from
	// the delay-free channels; nil means |L|, exact for I/O delays.
	envelope func() float64
	env      float64 // envelope at the last sample
	samples  int     // evaluations, capped at delayNyquistMaxPoints for delay loops
	ioDelay  *mat.Dense
	// onContour records that 1+L vanished on the contour: a sample came
	// within nyquistOnContourTol of -1 or bisection could not resolve arg(1+L) at nyquistMaxDepth.
	onContour bool
	contourW  float64 // smallest |ω| where onContour was set
	arcFrom   int     // first sample of the closing arc at infinity
	// unverified is the first contour point whose value is not certified.
	unverified error
	retry      *loopPolys
}

// A close pair can turn a full circle between open-loop samples.
// Use the closed-loop roots only to place samples on the original contour.
func (p *nyquistPath) seedClosedRoots(continuous bool) {
	sys := p.sys
	if sys.HasDelay() {
		if continuous || float64(sys.n())+p.tau > maxAbsorbedStates {
			return
		}
		ab, err := sys.absorbDelay(AbsorbAll)
		if err != nil || ab.HasDelay() {
			return
		}
		sys = ab
	}
	if sys.n() < 2 || sys.LFT != nil {
		return
	}
	if sys.IsDescriptor() {
		if sys.n() > nyquistExactEMaxOrder {
			return
		}
		form, err := normExplicitForm(sys, "Nyquist")
		if err != nil || form.IsDescriptor() {
			return
		}
		sys = form
	}
	core := structuralCore(sys)
	if core == nil || core.n() < 2 || core.n() > maxAbsorbedStates {
		return
	}
	cl := newClosedLoopEigenvalues(core)
	if !cl.ok || !(cl.scale > 0) {
		return
	}
	for _, root := range cl.vals {
		if imag(root) < 0 {
			continue
		}
		if continuous {
			if imag(root) == 0 || math.Abs(real(root)) < imag(root)/8 {
				p.seedBand(imag(root)/cl.scale, math.Abs(real(root))/cl.scale)
			}
		} else if d := math.Abs(cmplx.Abs(root) - cl.scale); d < cl.scale/8 {
			p.seedBand(math.Abs(cmplx.Phase(root)), d/cl.scale)
		}
	}
}

// seedResonances adds contour parameters (ω, or θ = ωdt for discrete models)
// around each pole, where the response varies on the scale of the pole's
// distance to the boundary rather than of the base grid spacing.
func (p *nyquistPath) seedResonances(poles []complex128, continuous bool) {
	if p.tau > 0 {
		p.seeds = append(p.seeds, nyquistGainExtrema(p.sys)...)
	}
	if !continuous || p.tau == 0 {
		p.seedClosedRoots(continuous)
	}
	for _, pole := range poles {
		at, d := imag(pole), math.Abs(real(pole))
		if !continuous {
			at, d = cmplx.Phase(pole), math.Abs(1-cmplx.Abs(pole))
		}
		if at < 0 || d == 0 {
			continue
		}
		p.seedBand(at, d)
	}
	sort.Float64s(p.seeds)
	p.seeds = slices.Compact(p.seeds)
}

func (p *nyquistPath) seedBand(at, d float64) {
	if d == 0 {
		if at > 0 && isFinite(at) {
			p.seeds = append(p.seeds, at)
		}
		return
	}
	for _, k := range []float64{-16, -8, -4, -2, -1, -.5, -.25, 0, .25, .5, 1, 2, 4, 8, 16} {
		if x := at + k*d; x > 0 && isFinite(x) {
			p.seeds = append(p.seeds, x)
		}
	}
}

// withSeeds merges the seeds inside (a, b), mapped through toT, into ts.
func (p *nyquistPath) withSeeds(ts []float64, a, b float64, toT func(float64) float64) []float64 {
	lo := sort.SearchFloat64s(p.seeds, a)
	for _, x := range p.seeds[lo:] {
		if x >= b {
			break
		}
		if x > a {
			ts = append(ts, toT(x))
		}
	}
	sort.Float64s(ts)
	return ts
}

func (p *nyquistPath) markOnContour(s complex128) {
	w := math.Abs(imag(s))
	if p.onContour {
		w = min(w, p.contourW)
	}
	p.onContour, p.contourW = true, w
}

func (p *nyquistPath) at(s complex128) (complex128, error) {
	if p.samples++; p.tau > 0 && p.samples > delayNyquistMaxPoints {
		return 0, fmt.Errorf("delay loop winding needs more than %d samples: %w", delayNyquistMaxPoints, ErrDelayUnsupported)
	}
	pt := pointAt(s)
	if p.unitCircle {
		// Raising a rounded z to −tau can move even a subunit gain above one.
		pt = newTimeDomain(1).frequencyPoint(cmplx.Phase(s))
	}
	if err := p.eval(pt, p.buf); err != nil {
		return 0, err
	}
	if p.ioDelay != nil {
		if err := applyIODelayMatrixAtS(p.sys, pt, p.buf, 1, 1, p.ioDelay); err != nil {
			return 0, err
		}
	}
	if p.envelope != nil {
		p.env = p.envelope()
	} else {
		p.env = cmplx.Abs(p.buf[0])
	}
	if v := p.buf[0]; cmplx.Abs(1+v) <= nyquistOnContourTol*math.Max(1, cmplx.Abs(v)) {
		p.markOnContour(s)
	}
	return p.buf[0], nil
}

// piece samples f on ts (increasing parameters), refining adaptively.
func (p *nyquistPath) piece(f func(float64) complex128, ts []float64) error {
	prevT := ts[0]
	prev, err := p.at(f(prevT))
	if err != nil {
		return err
	}
	prevE := p.env
	p.vals = append(p.vals, prev)
	for _, t := range ts[1:] {
		v, err := p.at(f(t))
		if err != nil {
			return err
		}
		e := p.env
		if err := p.refine(f, nyquistSample{prevT, prev, prevE}, nyquistSample{t, v, e}, 0); err != nil {
			return err
		}
		p.vals = append(p.vals, v)
		prevT, prev, prevE = t, v, e
	}
	return nil
}

// nyquistSample is a contour parameter t with L and its envelope there.
type nyquistSample struct {
	t   float64
	v   complex128
	env float64
}

func (p *nyquistPath) refine(f func(float64) complex128, a, b nyquistSample, depth int) error {
	if p.onContour && (p.tau == 0 || p.sys.IsDiscrete()) {
		return nil
	}
	var rot bool
	if p.tau > 0 {
		var subunit bool
		if rot, subunit = p.delayAliases(f(a.t), f(b.t), a.env, b.env); subunit {
			return nil
		}
	}
	if !rot && !(phaseStep(1+a.v, 1+b.v) > nyquistMaxPhaseStep) {
		if !p.checkChord || p.delayChordClear(f, a, b) {
			return nil
		}
		if d := p.dynamicChord; d != nil {
			// A loose resolvent bound must not spend the whole walk's budget.
			if d.splits >= nyquistChordBudget || depth >= 2*nyquistMaxDepth || p.samples >= delayNyquistMaxPoints {
				p.unverified = cmp.Or(p.unverified, fmt.Errorf("Nyquist: delay chord unresolved: %w", ErrAccuracyUnverified))
				p.checkChord = false
				return nil
			}
			d.splits++
		}
		rot = true
	}
	if rot && depth >= 2*nyquistMaxDepth && p.sys.IsDiscrete() {
		return fmt.Errorf("sample delay exceeds unit-circle resolution: %w", ErrDelayUnsupported)
	}
	if depth >= nyquistMaxDepth && !rot && p.atFloor(f(a.t), f(b.t)) || depth >= 2*nyquistMaxDepth {
		p.markOnContour(f(a.t))
		return nil
	}
	tm := (a.t + b.t) / 2
	vm, err := p.at(f(tm))
	if err != nil {
		return err
	}
	m := nyquistSample{tm, vm, p.env}
	if err := p.refine(f, a, m, depth+1); err != nil {
		return err
	}
	p.vals = append(p.vals, vm)
	return p.refine(f, m, b, depth+1)
}

// atFloor reports that bisection past nyquistMaxDepth cannot resolve arg(1+L)
// between sa and sb. Delay loops keep bisecting down to float resolution of
// s: their closed-loop roots near ω sit within ~π/(ωτ²) of the axis, below
// the depth-30 width for ωτ near 1e5, and are not on the contour.
func (p *nyquistPath) atFloor(sa, sb complex128) bool {
	return p.tau == 0 || !(cmplx.Abs(sb-sa) > 4*eps()*math.Max(cmplx.Abs(sa), cmplx.Abs(sb)))
}

// delayAliases reports a step from sa to sb along which e^{-sτ} or z^{-τ} turns by
// more than nyquistMaxPhaseStep while |L| may reach 1: there arg(1+L) can
// turn by π or more between the samples, which phaseStep would alias. Where
// |L| < 1, 1+L stays in the right half-plane and cannot wind; subunit reports
// such a turning step, whose endpoints then give the exact arg(1+L) change.
// A discrete loop uses a frequency-independent bound or +Inf: even
// identical endpoint magnitudes can hide an interior peak above one.
// Continuous loops estimate the variation of the delay-free envelope by
// |eb-ea| on the seeded grid. Beyond wDelay the tail bound rules |L| >= 1 out.
func (p *nyquistPath) delayAliases(sa, sb complex128, ea, eb float64) (rot, subunit bool) {
	span := cmplx.Abs(sb - sa)
	if p.sys.IsDiscrete() {
		span = math.Abs(cmplx.Phase(sb / sa))
	} else if p.dynamicChord != nil && p.checkChord && real(sa) == 0 && real(sb) == 0 {
		// A fast subunit arc needs no bisection, even when its endpoint
		// arguments differ by more than the phase-step tolerance.
		lo := min(math.Abs(imag(sa)), math.Abs(imag(sb)))
		return false, p.dynamicChord.subunit(lo)
	} else if math.Min(math.Abs(imag(sa)), math.Abs(imag(sb))) >= p.wDelay {
		return false, false
	}
	if !(span*p.tau > nyquistMaxPhaseStep) {
		return false, false
	}
	hi := max(ea, eb)
	if p.sys.IsDiscrete() {
		subunit = hi < 1-nyquistOnContourTol
		return !subunit, subunit
	}
	if hi < 0.5 {
		return false, false
	}
	if hi+math.Abs(eb-ea) < 1 {
		return false, true
	}
	return true, false
}

// lftEnvelope bounds |L(s)| over |Δ| <= 1 by |H11| + |H12|·Σ_k |H22|^k·|H21|
// from the delay-free channels H at the last evaluation, for an acyclic delay
// network with nd delays (H22 nilpotent), or +Inf when H was not formed.
func lftEnvelope(ws *lftWorkspace, nd int) func() float64 {
	h := make([]float64, len(ws.h))
	work := make([]float64, 2*nd)
	var bound float64
	var cached bool
	return func() float64 {
		if !ws.hOK {
			return math.Inf(1)
		}
		if !cached {
			for i, v := range ws.h {
				h[i] = cmplx.Abs(v)
			}
			bound = delayPathBound(h, nd, work)
			cached = ws.bd.n == 0
		}
		return bound
	}
}

// delayTailFreq returns a frequency beyond which the rational tail bound
// certifies |L(s)| <= (1+|L(j∞)|)/2 < 1 on the closed right half-plane, or
// +Inf when it cannot, and the bound's limit lim at j∞ (+Inf when unknown).
func delayTailFreq(bound *rationalTailBound) (w, lim float64) {
	if bound == nil {
		return math.Inf(1), math.Inf(1)
	}
	lim = bound.at(math.Inf(1))
	if !(lim < 1) {
		return math.Inf(1), lim
	}
	target := (1 + lim) / 2
	hi := 1.0
	for hi < math.MaxFloat64 && !(bound.at(hi) <= target) {
		hi *= 2
	}
	if !(bound.at(hi) <= target) {
		return math.Inf(1), lim
	}
	lo := hi / 2
	for range 10 {
		mid := (lo + hi) / 2
		if bound.at(mid) <= target {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi, lim
}

func phaseStep(a, b complex128) float64 {
	if a == 0 || b == 0 {
		return 0
	}
	return math.Abs(cmplx.Phase(b / a))
}

func linspace(a, b float64, n int) []float64 {
	ts := make([]float64, n)
	for i := range ts {
		ts[i] = a + (b-a)*float64(i)/float64(n-1)
	}
	ts[n-1] = b
	return ts
}

// arc samples center*(1+eps*e^{jφ}) for discrete models or center+eps*e^{jφ}
// for continuous ones, φ from phi0 to phi1. The detour leaves the boundary pole
// on the stable side.
func (p *nyquistPath) arc(center complex128, eps, phi0, phi1 float64, discrete bool) error {
	return p.piece(func(phi float64) complex128 {
		d := complex(eps, 0) * cmplx.Exp(complex(0, phi))
		if discrete {
			return center * (1 + d)
		}
		return center + d
	}, linspace(phi0, phi1, 33))
}

// neutralLoopRoots counts the closed-loop RHP roots of a neutral delay loop
// by the delay Nyquist test of 1/(1+L), normalized by its difference
// operator 1 + L∞: with that operator certified free of zeros in Re s >= 0
// (for L = d1·e^{−s} + d2·e^{−2s}, the roots of 1 + d1·z + d2·z² outside
// the closed unit disk, as for d1 = d2 = 0.6 although |d1| + |d2| > 1), χ
// has finitely many RHP roots. Otherwise it returns errNeutralDelayTail.
func neutralLoopRoots(sys *System) (int, error) {
	eye, err := newGain(mat.NewDense(1, 1, []float64{1}), sys.Dt)
	if err != nil {
		return 0, err
	}
	cl, err := Feedback(eye, sys, -1)
	if err != nil || cl.LFT == nil {
		return 0, errNeutralDelayTail
	}
	e, err := newDelayLFT(cl)
	if err != nil || e.unstableDifferenceOperator() || math.IsInf(e.difference().rhp, 1) {
		return 0, errNeutralDelayTail
	}
	_, res, err := e.stability()
	if err != nil {
		return 0, err
	}
	if res.axisRoot {
		return 0, fmt.Errorf("closed loop has poles on the stability boundary (1+L = 0 on the contour): %w", ErrSingularTransform)
	}
	return res.roots, nil
}

// newNyquistPath returns a path evaluating the loop response of sys.
func newNyquistPath(sys *System) (*nyquistPath, error) {
	e, err := validFrequencyEvaluator(sys, "Nyquist")
	if err != nil {
		return nil, err
	}
	path := &nyquistPath{sys: sys, buf: make([]complex128, 1), ioDelay: effectiveIODelayMatrix(sys, 1, 1, true)}
	path.eval = path.pointEval(e)
	if path.tau = sisoLoopDelay(sys); path.tau > 0 {
		tail := sys
		if sys.IsContinuous() {
			tail, err = normExplicitForm(sys, "Nyquist")
			if err != nil {
				path.unverified = fmt.Errorf("Nyquist: cannot bound delayed descriptor tail: %w", ErrAccuracyUnverified)
				tail = sys
			}
			bound, berr := newRationalTailBound(tail)
			path.wDelay, path.tailLim = delayTailFreq(bound)
			if berr != nil {
				path.unverified = cmp.Or(path.unverified, fmt.Errorf("Nyquist: continuous internal delay feedback can have infinitely many poles: %w", ErrAccuracyUnverified))
			} else if tail.HasInternalDelay() && !tail.IsDescriptor() && nyquistGainPlant(tail) == nil {
				if !delayPathMayRepeat(tail) {
					path.dynamicChord = newNyquistDynamicChord(tail, bound)
				}
				if path.dynamicChord == nil {
					path.unverified = cmp.Or(path.unverified, fmt.Errorf("Nyquist: cannot bound continuous delay chords: %w", ErrAccuracyUnverified))
				} else {
					path.checkChord = true
				}
			}
		}
		n, _, _ := sys.Dims()
		cycle := sys.IsDiscrete() && sys.HasInternalDelay() && delayPathMayRepeat(sys)
		if cycle || sys.IsDiscrete() && n > 0 && (sys.E == nil || !allZeroDense(sys.E)) {
			limit := math.Inf(1)
			mixed := !cycle && nyquistGainPlant(sys) == nil
			if !cycle && !sys.IsDescriptor() && (mixed || path.tau > delayNyquistMaxPoints/8) {
				if bound, err := newRationalTailBound(sys); err == nil {
					limit = bound.at(1)
					if mixed && !(limit < 1-nyquistOnContourTol) {
						path.dynamicChord = newNyquistDynamicChord(sys, bound)
					}
				}
			}
			if d := path.dynamicChord; d != nil {
				path.checkChord = true
				if len(d.terms) == 0 {
					limit = d.static
				}
			} else if mixed && !(limit < 1-nyquistOnContourTol) {
				path.unverified = fmt.Errorf("Nyquist: cannot bound sample delay chords: %w", ErrAccuracyUnverified)
			}
			path.envelope = func() float64 { return limit }
		} else if sys.HasInternalDelay() && lftDelayLoopAcyclic(tail, tail.n()) {
			nd := sys.internalDelayCount()
			ws := newLFTWorkspace(sys, n, nd, 1, 1)
			path.eval = func(pt frequencyPoint, dst []complex128) error {
				if err := evalFrLFTInto(ws, sys, pt, nd, 1, 1); err != nil {
					return err
				}
				dst[0] = ws.g[0]
				return nil
			}
			path.envelope = lftEnvelope(ws, nd)
			path.checkChord = path.checkChord || sys.IsDiscrete() && (nd > 1 || path.ioDelay != nil)
		} else if sys.IsDiscrete() && sys.HasInternalDelay() {
			path.envelope = func() float64 { return math.Inf(1) }
		}
	}
	return path, nil
}

func nyquistEncirclements(sys *System, poles []complex128, bd nyquistBoundary) (enc int, unverified, err error) {
	path, verr := newNyquistPath(sys)
	if verr != nil {
		return 0, nil, verr
	}
	path.seedResonances(poles, sys.IsContinuous())

	inf := newNyquistInfinity(sys, poles)
	closed := inf.radius > 0 && !inf.clRootAtInf
	if !sys.IsContinuous() {
		if err := path.discreteHalf(poles, bd); err != nil {
			return 0, nil, err
		}
		if err := path.onContourErr(); err != nil {
			return 0, nil, err
		}
		if path.retry != nil {
			path.unverified = cmp.Or(path.unverified, errNyquistRetry)
		}
		enc = -windingNumber(mirrorContour(path.vals), -1)
		if !closed {
			return enc, cmp.Or(path.unverified, inf.unverified), nil
		}
		return path.outerCircle(enc, inf)
	}
	closure := complex(sys.D.At(0, 0), 0)
	radius := 0.0
	if closed {
		radius = inf.radius
	}
	if err := path.continuousHalf(poles, bd, closure, radius); err != nil {
		return 0, path.unverified, err
	}
	if err := path.onContourErr(); err != nil {
		return 0, nil, err
	}
	half := path.vals
	var arcErr error
	if closed {
		arcErr = inf.arcErr(half[path.arcFrom:])
	} else {
		half = append(half, closure)
	}
	return -windingNumber(mirrorContour(half), -1), cmp.Or(path.unverified, inf.unverified, arcErr), nil
}

// outerCircle adds to the unit-circle count enc the winding along |z| =
// inf.radius traversed clockwise (see nyquistInfinity).
func (p *nyquistPath) outerCircle(enc int, inf nyquistInfinity) (int, error, error) {
	unverified := cmp.Or(p.unverified, inf.unverified)
	outer, verr := newNyquistPath(p.sys)
	if verr != nil {
		return 0, nil, verr
	}
	r := inf.radius
	if err := outer.piece(func(theta float64) complex128 { return cmplx.Rect(r, theta) }, linspace(0, math.Pi, 65)); err != nil {
		return 0, nil, err
	}
	if err := outer.onContourErr(); err != nil {
		return 0, nil, err
	}
	return enc + windingNumber(mirrorContour(outer.vals), -1), cmp.Or(unverified, outer.unverified, inf.arcErr(outer.vals)), nil
}

func (p *nyquistPath) onContourErr() error {
	if p.onContour && p.tau > 0 && p.sys.IsContinuous() && p.contourW*p.tau > nyquistDelayResolution {
		return fmt.Errorf("delay loop closed-loop roots within resolution of the axis at ωτ = %.3g: %w", p.contourW*p.tau, errDelayLoopUnsupported)
	}
	if p.onContour {
		return fmt.Errorf("closed loop has poles on the stability boundary (1+L = 0 on the contour): %w", ErrSingularTransform)
	}
	return nil
}

// mirrorContour closes the upper half of a contour image by its conjugate.
func mirrorContour(half []complex128) []complex128 {
	full := make([]complex128, 0, 2*len(half))
	for _, h := range slices.Backward(half) {
		full = append(full, cmplx.Conj(h))
	}
	return append(full, half...)
}

// nyquistInfinity closes the Nyquist contour of a descriptor loop with poles
// at infinity, where L(∞) need not be D and an improper L grows like s^k.
// radius is 0 where the stored D closes the contour (no pole at infinity).
type nyquistInfinity struct {
	radius      float64
	clRootAtInf bool
	unverified  error
	// exact is a stored E exactly singular. Otherwise a rounding of E within
	// floor (4(n+5)ε‖Ê‖F, balanced) moves an infinite eigenvalue of index m
	// to |s| ~ (‖Â‖F/(floor·‖Ê‖F))^(1/m), and L on |s| = radius differs
	// from that of the singular-E model by about (radius·eOverA)^index·floor
	// relative, eOverA = ‖Ê‖F/‖Â‖F and index the longest Jordan chain the
	// dropped poles allow (dropped poles less the nullity of Ê within floor,
	// plus one).
	exact         bool
	eOverA, floor float64
	index         int
}

// arcErr reports a closing arc or outer circle whose samples vals bring 1+L
// within ten times that drift of 0, where the drift could change the winding.
func (inf nyquistInfinity) arcErr(vals []complex128) error {
	if inf.exact || inf.radius == 0 {
		return nil
	}
	minRel := math.Inf(1)
	for _, v := range vals {
		minRel = min(minRel, cmplx.Abs(1+v)/math.Max(1, cmplx.Abs(v)))
	}
	if drift := math.Pow(inf.radius*inf.eOverA, float64(inf.index)) * inf.floor; !(10*drift <= minRel) {
		return fmt.Errorf("Nyquist: 1 + L on the contour closed at radius %.3g comes within %.3g of 0, inside the drift %.3g between the stored and singular-E models: %w", inf.radius, minRel, drift, ErrAccuracyUnverified)
	}
	return nil
}

// newNyquistInfinity places the contour's closing arc (continuous) or outer
// circle (discrete) beyond the finite open- and closed-loop poles: 1e3
// times their largest modulus for an exactly singular E, 10 times within
// the floor (arcErr), the closed-loop poles being those of
// closedLoopPencil. L has poles at infinity when Poles drops poles as
// infinite (E exactly singular, decided exactly up to 64 states, or within
// the rounding floor of a singular E): the count is then that of the
// singular-E model. Fewer finite closed-loop than open-loop
// poles (clRootAtInf), or for an exactly singular E fewer than the exact
// degree of the closed-loop pencil, means a closed-loop root too large to
// resolve, which may lie on either side of the contour.
func newNyquistInfinity(sys *System, poles []complex128) nyquistInfinity {
	if !sys.IsDescriptor() || sys.HasDelay() || sys.LFT != nil {
		return nyquistInfinity{}
	}
	n, _, _ := sys.Dims()
	if len(poles) == n {
		if n <= nyquistExactEMaxOrder && exactDetIsZero(sys.E.RawMatrix()) {
			return nyquistInfinity{unverified: fmt.Errorf("Nyquist: Poles returns %d finite poles for an exactly singular E (rounding of E splits its infinite eigenvalues into finite ones): %w", n, ErrAccuracyUnverified)}
		}
		return nyquistInfinity{}
	}
	if n > nyquistExactEMaxOrder {
		return nyquistInfinity{unverified: fmt.Errorf("Nyquist: E of order %d > %d not tested exactly for singularity, so whether L(∞) is D or an infinite eigenvalue of E is genuine is undecided: %w", n, nyquistExactEMaxOrder, ErrAccuracyUnverified)}
	}
	exact := exactDetIsZero(sys.E.RawMatrix())
	a, e := sys.A, sys.E
	if bp, ok := newBalancedPencil(sys.A, sys.E, n); ok {
		a, e = bp.a, bp.e
	}
	floor := 4 * float64(n+5) * eps()
	cl, err := closedLoopPencil(sys)
	var clPoles []complex128
	if err == nil {
		clPoles, err = cl.Poles()
	}
	var inf nyquistInfinity
	switch {
	case errors.Is(err, ErrAccuracyUnverified) && clPoles != nil:
		inf.unverified = fmt.Errorf("Nyquist: closed-loop poles bounding the contour at infinity: %w", err)
	case err != nil:
		return nyquistInfinity{unverified: fmt.Errorf("Nyquist: closed-loop pencil at infinity (%v): %w", err, ErrAccuracyUnverified)}
	}
	if len(clPoles) < len(poles) {
		inf.clRootAtInf = true
		inf.unverified = fmt.Errorf("Nyquist: closed-loop Poles drops %d more roots as infinite than open-loop Poles (a closed-loop root too large to resolve within the rounding of E), so it may lie on either side of the contour: %w", len(poles)-len(clPoles), ErrAccuracyUnverified)
	}
	scale := 0.0
	for _, p := range slices.Concat(poles, clPoles) {
		scale = max(scale, cmplx.Abs(p))
	}
	inf.exact, inf.floor, inf.eOverA = exact, floor, mat.Norm(e, 2)/mat.Norm(a, 2)
	if scale == 0 {
		scale = 1 / inf.eOverA
		if !(scale > 0) || !isFinite(scale) {
			scale = 1
		}
	}
	if scale > math.MaxFloat64/1e3 {
		inf.unverified = cmp.Or(inf.unverified, fmt.Errorf("Nyquist: no representable radius beyond the finite poles: %w", ErrAccuracyUnverified))
		return inf
	}
	null := nyquistNullity(e, floor)
	inf.index = max(1, n-len(poles)-null+1, n-len(clPoles)-null+1)
	if exact {
		deg := exactPencilDegree(cl.A.RawMatrix(), cl.E.RawMatrix())
		switch {
		case !inf.clRootAtInf && deg > len(clPoles):
			inf.unverified = cmp.Or(inf.unverified, fmt.Errorf("Nyquist: closed-loop Poles drops %d of the %d finite closed-loop roots as infinite (too large to resolve), so they may lie on either side of the contour: %w", deg-len(clPoles), deg, ErrAccuracyUnverified))
		case deg < len(clPoles):
			inf.unverified = cmp.Or(inf.unverified, fmt.Errorf("Nyquist: closed-loop Poles returns %d poles where the exact closed-loop pencil has %d finite eigenvalues (rounding of E splits an infinite eigenvalue of index above 1 into finite ones): %w", len(clPoles), deg, ErrAccuracyUnverified))
		}
		if olDeg := exactPencilDegree(sys.A.RawMatrix(), sys.E.RawMatrix()); olDeg != len(poles) {
			inf.unverified = cmp.Or(inf.unverified, fmt.Errorf("Nyquist: Poles returns %d poles where the exact pencil has %d finite eigenvalues, so RHPPoles may miss a huge pole or count a spurious one: %w", len(poles), olDeg, ErrAccuracyUnverified))
		}
		inf.radius = 1e3 * scale
		return inf
	}
	if n-len(poles) > null {
		inf.unverified = cmp.Or(inf.unverified, fmt.Errorf("Nyquist: E is within rounding of a singular E with an infinite eigenvalue of index above 1 (%d poles dropped, nullity %d), whose improper L may have closed-loop roots beyond the resolved range: %w", n-len(poles), null, ErrAccuracyUnverified))
	}
	inf.radius = 10 * scale
	return inf
}

// exactPencilDegree returns the degree of det(s·e − a), the number of
// finite eigenvalues of the pencil. The scaled entries are integers; the
// degree is the highest nonzero forward difference of det at s = 0, …, r,
// taken modulo two 64-bit primes. That never exceeds the exact degree, and
// falls short only if both primes divide its leading coefficient.
func exactPencilDegree(a, e blas64.General) int {
	r := a.Rows
	emin := math.MaxInt
	for _, m := range []blas64.General{a, e} {
		for i := range r {
			for _, v := range m.Data[i*m.Stride : i*m.Stride+r] {
				if v != 0 {
					_, x := math.Frexp(v)
					emin = min(emin, x)
				}
			}
		}
	}
	if emin == math.MaxInt {
		return 0
	}
	deg := 0
	for _, p := range []uint64{0xffffffffffffffc5, 0xffffffff00000001} {
		mul := func(x, y uint64) uint64 {
			hi, lo := bits.Mul64(x, y)
			return bits.Rem64(hi, lo, p)
		}
		sub := func(x, y uint64) uint64 {
			if x >= y {
				return x - y
			}
			return x - y + p
		}
		pow := func(x, k uint64) uint64 {
			z := uint64(1)
			for ; k > 0; k >>= 1 {
				if k&1 == 1 {
					z = mul(z, x)
				}
				x = mul(x, x)
			}
			return z
		}
		res := func(v float64) uint64 {
			f, x := math.Frexp(v)
			z := mul(uint64(math.Abs(math.Ldexp(f, 53)))%p, pow(2, uint64(x-emin)))
			if v < 0 {
				z = sub(0, z)
			}
			return z
		}
		ra, re := make([]uint64, r*r), make([]uint64, r*r)
		for i := range r {
			for j := range r {
				ra[i*r+j], re[i*r+j] = res(a.Data[i*a.Stride+j]), res(e.Data[i*e.Stride+j])
			}
		}
		vals := make([]uint64, r+1)
		m := make([]uint64, r*r)
		for s := range uint64(r + 1) {
			for k := range m {
				m[k] = sub(mul(s, re[k]), ra[k])
			}
			det := uint64(1)
			for k := range r {
				piv := k
				for piv < r && m[piv*r+k] == 0 {
					piv++
				}
				if piv == r {
					det = 0
					break
				}
				if piv != k {
					for j := range r {
						m[k*r+j], m[piv*r+j] = m[piv*r+j], m[k*r+j]
					}
					det = sub(0, det)
				}
				det = mul(det, m[k*r+k])
				inv := pow(m[k*r+k], p-2)
				for i := k + 1; i < r; i++ {
					f := mul(m[i*r+k], inv)
					if f == 0 {
						continue
					}
					for j := k; j < r; j++ {
						m[i*r+j] = sub(m[i*r+j], mul(f, m[k*r+j]))
					}
				}
			}
			vals[s] = det
		}
		for j := range r + 1 {
			if vals[0] != 0 {
				deg = max(deg, j)
			}
			for i := range r - j {
				vals[i] = sub(vals[i+1], vals[i])
			}
		}
	}
	return deg
}

// nyquistNullity counts the singular values of e within floor·‖e‖F: the
// geometric multiplicity of the infinite eigenvalue of a singular E within
// that rounding. Dropped poles beyond it form Jordan chains (index above 1).
func nyquistNullity(e *mat.Dense, floor float64) int {
	var svd mat.SVD
	if !svd.Factorize(e, mat.SVDNone) {
		return 0
	}
	bar := floor * mat.Norm(e, 2)
	null := 0
	for _, v := range svd.Values(nil) {
		if v <= bar {
			null++
		}
	}
	return null
}

// nyquistExactEMaxOrder caps the order whose stored E newNyquistInfinity
// tests exactly (Bareiss) for singularity; above it a loop whose poles
// Poles drops comes with ErrAccuracyUnverified.
const nyquistExactEMaxOrder = 64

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

// pointEval retries a numerically singular point of the contour.
// The normwise test can fail far from a pole or overflow on a finite
// pencil. Small discrete delay-free explicit models retry the exact point,
// including on indentations. Descriptors use the closed-pencil evaluation
// of FreqResponse (descriptorPoint).
// A fallback point left unverified keeps its value and sets p.unverified.
func (p *nyquistPath) pointEval(e frequencyEvaluator) func(frequencyPoint, []complex128) error {
	eval := e.pointEval(1)
	if e.sys.HasInternalDelay() {
		return eval
	}
	if !e.sys.IsDescriptor() {
		if !e.sys.IsDiscrete() || e.sys.HasDelay() || e.n > exactDetMaxOrder {
			return eval
		}
		return func(pt frequencyPoint, dst []complex128) error {
			err := eval(pt, dst)
			if !errors.Is(err, errSingularPencil) || !finiteComplex(pt.value()) {
				return err
			}
			if p.retry == nil {
				p.retry = loopPolysOf(e.sys)
			}
			g, ok := nyquistExactPoint(p.retry, pt)
			if !ok {
				return err
			}
			dst[0] = g
			return nil
		}
	}
	sp := e.sweepPoint(1)
	return func(pt frequencyPoint, dst []complex128) error {
		err := eval(pt, dst)
		if !errors.Is(err, errSingularPencil) {
			return err
		}
		_, err = sp.undelayed(pt, dst)
		if errors.Is(err, ErrAccuracyUnverified) {
			p.unverified = cmp.Or(p.unverified, fmt.Errorf("Nyquist: contour point s = %v: %w", pt.value(), err))
			return nil
		}
		return err
	}
}

func (p *nyquistPath) continuousHalf(poles []complex128, bd nyquistBoundary, closure complex128, radius float64) error {
	wLo, wHi := 1e-3, 1e3
	scales := make([]float64, 0, len(poles))
	for _, pole := range poles {
		if a := cmplx.Abs(pole); a > 0 {
			scales = append(scales, a)
		}
	}
	for _, tau := range nyquistDelays(p.sys) {
		if tau > 0 {
			scales = append(scales, min(1/tau, math.MaxFloat64/2048))
		}
	}
	if len(scales) > 0 {
		wLo, wHi = math.Inf(1), 0
		for _, a := range scales {
			wLo = min(wLo, a/1e3)
			wHi = max(wHi, a*1e3)
		}
	}

	axis := func(w float64) complex128 { return complex(0, w) }
	logAxis := func(u float64) complex128 { return complex(0, math.Exp(u)) }
	segment := func(a, b float64) error {
		if !(b > a) || !isFinite(b) {
			return errNyquistIndent
		}
		if a == 0 {
			first := max(math.SmallestNonzeroFloat64, min(wLo, b/10))
			if err := p.piece(axis, p.withSeeds([]float64{0, first}, 0, first, func(w float64) float64 { return w })); err != nil {
				return err
			}
			p.vals = p.vals[:len(p.vals)-1]
			a = first
		}
		decades := math.Log10(b / a)
		if math.IsInf(decades, 1) {
			decades = math.Log10(b) - math.Log10(a)
		}
		n := max(int(math.Ceil(10*decades)), 2)
		return p.piece(logAxis, p.withSeeds(linspace(math.Log(a), math.Log(b), n), a, b, math.Log))
	}

	cur := 0.0
	for k, c := range bd.clusters {
		w0 := c.w0
		r, _ := bd.indentRadius(k, poles)
		if w0 == 0 {
			if err := p.arc(0, r, 0, math.Pi/2, false); err != nil {
				return err
			}
			cur = r
			continue
		}
		if err := segment(cur, w0-r); err != nil {
			return err
		}
		if err := p.arc(complex(0, w0), r, -math.Pi/2, math.Pi/2, false); err != nil {
			return err
		}
		cur = w0 + r
	}
	wHi = max(wHi, 10*cur)
	if radius > 0 {
		r := max(radius, 10*cur)
		if err := segment(cur, r); err != nil {
			return err
		}
		p.arcFrom = len(p.vals)
		return p.piece(func(t float64) complex128 { return cmplx.Rect(r, math.Pi/2-t) }, linspace(0, math.Pi/2, 33))
	}
	if err := segment(cur, wHi); err != nil {
		return err
	}

	// With at most one internal delay the tail bound's limit is the exact
	// limsup |L(jω)|; with more it can exceed it, so only a nonzero closure
	// rules out the rational tail below.
	if p.sys.HasDelay() && math.IsInf(p.wDelay, 1) && (closure != 0 || p.sys.internalDelayCount() <= 1) {
		return errNeutralDelayTail
	}
	// LFT feedthrough D12·D21 keeps limsup |L(jω)| > 0 with D = 0, so the
	// rational tail below never settles; the certified wDelay ends it instead.
	if p.sys.HasDelay() && (closure != 0 || p.tailLim > 0 && !math.IsInf(p.wDelay, 1)) {
		if w1 := p.wDelay; w1 > wHi {
			return segment(wHi, w1)
		}
		return nil
	}
	target := nyquistTailRatio * math.Max(cmplx.Abs(1+closure), eps())
	for cmplx.Abs(p.vals[len(p.vals)-1]-closure) > target && wHi < nyquistMaxFreq {
		if err := segment(wHi, wHi*10); err != nil {
			return err
		}
		wHi *= 10
	}
	if bd.unit != 0 && cmplx.Abs(p.vals[len(p.vals)-1]-closure) > target {
		p.unverified = cmp.Or(p.unverified, fmt.Errorf("Nyquist: loop still far from feedthrough at the contour limit: %w", ErrAccuracyUnverified))
	}
	return nil
}

func (p *nyquistPath) discreteHalf(poles []complex128, bd nyquistBoundary) error {
	dt := p.sys.Dt
	circle := func(theta float64) complex128 { return cmplx.Exp(complex(0, theta)) }
	segment := func(a, b float64) error {
		if !(b > a) {
			return errNyquistIndent
		}
		n := max(int(math.Ceil((b-a)/(math.Pi/200))), 2)
		p.unitCircle = p.tau > 0
		err := p.piece(circle, p.withSeeds(linspace(a, b, n), a, b, func(x float64) float64 { return x }))
		p.unitCircle = false
		return err
	}

	cur := 0.0
	closed := false
	for k, c := range bd.clusters {
		theta := min(c.w0*dt, math.Pi)
		center := bd.center(c.w0)
		r, _ := bd.indentRadius(k, poles)
		switch center {
		case 1:
			if err := p.arc(1, r, 0, math.Pi/2, true); err != nil {
				return err
			}
			cur = r
		case -1:
			if err := segment(cur, math.Pi-r); err != nil {
				return err
			}
			if err := p.arc(-1, r, -math.Pi/2, 0, true); err != nil {
				return err
			}
			closed = true
		default:
			if err := segment(cur, theta-r); err != nil {
				return err
			}
			if err := p.arc(center, r, -math.Pi/2, math.Pi/2, true); err != nil {
				return err
			}
			cur = theta + r
		}
	}
	if closed {
		return nil
	}
	return segment(cur, math.Pi)
}

func nyquistDelays(sys *System) []float64 {
	var taus []float64
	if d := effectiveIODelayMatrix(sys, 1, 1, true); d != nil {
		taus = append(taus, d.At(0, 0))
	}
	if sys.LFT != nil {
		taus = append(taus, sys.LFT.Tau...)
	}
	return taus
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
