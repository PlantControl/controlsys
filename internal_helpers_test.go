package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// balanceUncertified is Balreal without the certificate of TL·TR = I.
func balanceUncertified(sys *System) (*BalrealResult, error) {
	br, _, err := balanceResolved(sys)
	return br, err
}

// continuousNonStablePoleCount is the number of poles of the explicit
// continuous sys that IsStable classifies as not stable. The slow part of
// the pencil split is T11⁻¹·S11 of the generalized Schur form, upper
// quasi-triangular, whose poles are those of its diagonal blocks. integrators
// is the multiplicity of the pole at s = 0 (leastSquaresIntegratorLimit): a
// k-fold chain spreads by roundoff to eps^(1/k)·‖A‖, beyond the IsStable
// tolerance, so the k poles nearest s = 0 count as not stable by rank.
func continuousNonStablePoleCount(sys *System, integrators int) (int, error) {
	var poles []complex128
	if !sys.IsDescriptor() && upperQuasiTriangular(sys.A) {
		n, _ := sys.A.Dims()
		raw := sys.A.RawMatrix()
		data := raw.Data
		if raw.Stride != n {
			data = make([]float64, n*n)
			for i := range n {
				copy(data[i*n:(i+1)*n], raw.Data[i*raw.Stride:])
			}
		}
		poles = schurEigenvaluesRaw(data, n)
	} else {
		var err error
		if poles, err = sys.storedPencilPoles(); err != nil {
			return 0, err
		}
	}
	for k := range min(integrators, len(poles)) {
		nearest := k
		for i := k + 1; i < len(poles); i++ {
			if cmplx.Abs(poles[i]) < cmplx.Abs(poles[nearest]) {
				nearest = i
			}
		}
		poles[k], poles[nearest] = poles[nearest], poles[k]
	}
	count := min(integrators, len(poles))
	for _, p := range poles[count:] {
		if poleOnOrOutsideStabilityBoundary(p, true, poleStabilityTolerance(p)) {
			count++
		}
	}
	return count, nil
}

// leastSquaresPencilSlow returns, for a descriptor sys whose LU fold E⁻¹A
// of the delay-free core is inaccurate (foldInaccurateParts), the explicit
// slow part of that split, which holds any pole at s = 0; it is nil
// otherwise. When it is non-nil the least-squares fit samples the response
// of the pencil (sE−A)⁻¹ of that core, as MATLAB c2d fits the continuous
// response, instead of that of the fold, and counts the integrators on the
// slow part: the tolerance of leastSquaresIntegratorLimit scales with ‖A‖₁,
// which the fold inflates to the stiff pole (cond(E)), so a slow pole there
// passes for one. Coupling within rounding of the slow poles leaves them
// undetermined by the stored data: F=[-1,c,1;0,-2,1;0,0,-1], W(1,1,1e-13) at
// c ≥ 3e8 has them unstable under ±1 ulp of the pencil, so the fit is not
// right there on either split, and is returned with ErrAccuracyUnverified
// (the routed path).
func leastSquaresPencilSlow(sys *System) *System {
	slow, _ := leastSquaresPencilSplit(sys)
	return slow
}

func matchedCascadeFinite(zeros, poles []complex128, gain, dt float64) *System {
	sys, _, _ := matchedCascadeSections(zeros, poles, gain, dt)
	return sys
}

func newMatchedReference(ref *System) matchedReference {
	free := ioDelayFree(ref)
	g, err := free.DCGain()
	return matchedReferenceAt(free, g, err)
}

// matchedSingularLU is the matchedReference of dcBar.singular for the
// SISO sys of gain g0.
func matchedSingularLU(sys *System, g0, x0, u, normE, d float64) matchedReference {
	b := dcBar{m: 1, u: u, x0: x0, normE: dcScale(normE), normA: dcNorm(sys.A.RawMatrix()),
		normC: []dcMagnitude{dcNorm(sys.C.RawMatrix())}, normB: []dcMagnitude{dcNorm(sys.B.RawMatrix())},
		absD: []float64{d}, terms: make([]float64, 1)}
	return b.singular(sys).matched(g0)
}

func isStrictlyUpperTriangular(m *mat.Dense) bool {
	if m == nil {
		return true
	}
	raw := m.RawMatrix()
	for i := 0; i < raw.Rows; i++ {
		bound := min(raw.Cols-1, i)
		row := raw.Data[i*raw.Stride:]
		for j := 0; j <= bound; j++ {
			if row[j] != 0 {
				return false
			}
		}
	}
	return true
}

// stiffLFTExplicit returns, for a continuous descriptor sys with internal
// delays, the explicit model with the same delay feedback whose descriptor
// part G = (A, E, [B B2], [C; C2], [D D12; D21 D22]) is replaced by the
// parallel connection of the foldInaccurateParts of G, each in real Schur
// form: MATLAB keeps H = lft(G, delay) and G its pencil, so the poles are
// those of (A, E) rather than of the LU fold E⁻¹A. The I/O delays and names
// of sys carry over; state names are dropped. ok is false when sys has no
// internal delays or G does not need the split.
func stiffLFTExplicit(sys *System) (*System, bool) {
	out, ok, err := stiffLFTExplicitWithin(sys, 1, nil)
	return out, ok && err == nil
}

// stiffLFTSampled selects the fallback for a grid with no budget
// for the exact chain of the parts. For a common delay above the
// band, the LU fold wins when cond(E)·ε ≤ dt·ρ. With unequal delays
// both routes use a hold and the parts are kept.
func stiffLFTSampled(sys *System, x0 *mat.VecDense, dt float64) (*System, *mat.VecDense, bool) {
	out, xt, ok, _, err := stiffLFTSampledWithin(sys, x0, dt, 0)
	return out, xt, ok && err == nil
}

// stiffLFTExplicitState is stiffLFTExplicit that also maps a non-nil x0 to
// the coordinates of the returned model: each part takes its share of x0
// from the input columns E·x0 and A·x0 appended to G (freePartShare), so
// the free response of the returned model from xt is that of sys from x0.
func stiffLFTExplicitState(sys *System, x0 *mat.VecDense) (*System, *mat.VecDense, bool) {
	sp, ok, err := newStiffLFTSplitWithin(sys, x0, 1)
	if !ok || err != nil {
		return nil, nil, false
	}
	return sp.explicit()
}

// newStiffLFTSplitWithin splits G from an LU condition estimate of E of
// illConditionedECond; ok is false when the split does not apply, and err
// reports a split not certified within limit (stiffSplit.within),
// certified with G's own B and C. With ok false, sp is non-nil where E is
// of full rank, in the band (stiffLFTSplit.band) or at foldAccurateECond
// or more, and the parts do not apply (stiffSplit.foldUncertified, a part
// without a real Schur form, or in the band any exit): the LU fold is then
// outside its certificate. In the band a refused split returns sp with
// refused set, ok false and a nil err.
func newStiffLFTSplitWithin(sys *System, x0 *mat.VecDense, limit float64) (*stiffLFTSplit, bool, error) {
	return newStiffLFTSplitRiders(sys, x0, limit, nil)
}

const machineEps = 0x1p-52

func (r *descriptorResponse) sample(w float64) *descriptorSample {
	return r.sampleInto(r.newSample(), w)
}

// timeResponseForm returns sys without E for time-domain simulation, as
// MATLAB's step, impulse, initial and lsim do for dss models. Invertible E
// is folded by explicitForState. A continuous response may instead use
// separated modes of the original pencil. Both the state scaling and
// the change of basis, where used, also apply to x0.
// An unresolved fold returns the model with ErrAccuracyUnverified. Singular E is
// reduced by properExplicitForm, whose state is the slow subsystem only;
// as in MATLAB, a nonzero x0 is then rejected with ErrDescriptorInitialState
// and the returned x0 is nil. x0 must have the original state dimension.
func (sys *System) timeResponseForm(x0 *mat.VecDense) (*System, *mat.VecDense, bool, error) {
	out, x0, reduced, _, err := sys.timeResponseFormScaled(x0, false)
	return out, x0, reduced, err
}

// contain reports whether s lies in any window, pole or zero.
func (w tfWindows) contain(s complex128) bool {
	if w.pole.contain(s) {
		return true
	}
	for _, z := range w.zero {
		if z.contain(s) {
			return true
		}
	}
	return false
}

// descriptorTFPoints returns the points descriptorTFVerified judges for a
// transfer function with roots: descriptorTFProbes, the upward ladder to
// dominatedFrequency (continuous), the fixed fill rounds of
// zpkFillProbes(roots, 4·2^r), r = 0, 1, 2, and the downward ladder to
// belowLadderFloor; not the shortfall fills, ∞ nor the midpoints of
// stretches next to unverified points.
func descriptorTFPoints(sys *System, roots []complex128) []complex128 {
	pts := descriptorTFProbes(sys, roots, roots)
	push := func(s complex128) {
		if !slices.Contains(pts, s) {
			pts = append(pts, s)
		}
	}
	discrete := sys.Dt != 0
	if !discrete {
		_, hi := rootBand(sys, roots)
		sdom := dominatedFrequency(sys)
		for k := math.Ceil(2*math.Log10(1e3*hi)) + 1; math.Pow(10, k/2) <= sdom; k++ {
			push(complex(0, math.Pow(10, k/2)))
		}
	}
	for r := range 3 {
		for _, s := range zpkFillProbes(roots, nil, discrete, 4<<r) {
			push(s)
		}
	}
	lo, _ := rootBand(sys, roots)
	floor := belowLadderFloor(sys)
	for k := math.Floor(2*math.Log10(1e-3*lo)) - 1; math.Pow(10, k/2) > floor; k-- {
		push(axisPoint(discrete, math.Pow(10, k/2)))
	}
	return pts
}

// decomposeGeneralizedQZZeta is the certified decomposeGeneralizedQZ also
// returning the split's ζ″ (descriptorBudget.zeta), 0 when the modes do not
// split, for the stiff splits of stiffExplicitSplit, whose consumers take
// the parts at their own ζ″ limit. A non-nil recut maps the moduli |α/β|
// (β ≠ 0) of the first ordered QZ to the selection actually split, which
// reorders that QZ only when it moves a mode across the cut.
func decomposeGeneralizedQZZeta(sys *System, isGroup1 func(complex128) bool, recut func(mods []float64) func(complex128) bool) (group1, group2 *System, zeta float64, err error) {
	group1, group2, zeta, _, _, err = decomposeGeneralizedQZCore(sys, isGroup1, recut, qzSplitZeta, nil)
	return group1, group2, zeta, err
}

func fillComplexPencil(dst []complex128, a []float64, aStride int, e []float64, eStride int, s complex128, n int) {
	for i := range n {
		row := i * n
		aRow := i * aStride
		if e == nil {
			for j := range n {
				dst[row+j] = -complex(a[aRow+j], 0)
			}
			dst[row+i] += s
			continue
		}
		eRow := i * eStride
		for j := range n {
			dst[row+j] = s*complex(e[eRow+j], 0) - complex(a[aRow+j], 0)
		}
	}
}

// markovExact forms c·aᵏ·b, k < n, in integers. Each row of c·aᵏ is
// divided by the largest power of two common to its entries, which keeps
// every product's zero pattern.
func markovExact(a, b, c dyadicImage) exactZeroVerdict {
	return markovExactSteps(a, b, c, a.rows)
}

func newCrossingCounter(n int, a, b, c []float64, d, dt, gamma float64) (*crossingCounter, bool) {
	lp, ok := newLoopPolys(n, a, b, c, d, dt)
	if !ok {
		return nil, false
	}
	return lp.crossingCounter(gamma)
}

func denseCopyTo(dst, src *mat.Dense) {
	if src == nil {
		dRaw := dst.RawMatrix()
		for i := 0; i < dRaw.Rows; i++ {
			row := dRaw.Data[i*dRaw.Stride : i*dRaw.Stride+dRaw.Cols]
			for j := range row {
				row[j] = 0
			}
		}
		return
	}
	dst.Copy(src)
}

// pidDerivTail bounds |s·G(s)| for Re s ≥ 0, |s| ≥ w of a strictly proper
// SISO plant G, delays excluded.
func pidDerivTail(plant *System) func(float64) float64 {
	t := newPIDMarkovTail(plant)
	return func(w float64) float64 { return t.at(w, 1) }
}

// pidTuningFRDSmoothCrossing re-reads c's gain crossing w, read off the
// chord inside a step of the strict plant p's samples that no fit follows,
// along the cubic in ln ω through ln G at the step's samples and their
// outer neighbours, and returns the crossing of that interpolant nearest
// w, its margin wrapped as pidTuningMargins, and true; false when w sits
// on a sample, a step of the four samples is marked or turns G past 30°,
// the quadratics through the first and last three disagree at w by more
// than a quarter of the cubic's departure from the chord, as near a mode
// the samples barely resolve, or the cubic has no crossing there. Across
// a step where G turns smoothly but c's loop does not, as about a lightly
// damped zero pair of c that dips |L| through 1 between two samples far
// above it, the chord's error in G alone can put the margin 5° off; the
// cubic's is of fourth order in the step.
func pidTuningFRDSmoothCrossing(p pidTuningPlant, c PID2, w float64) (float64, float64, bool) {
	v, m, smooth, _, _ := pidTuningFRDStepReading(p, c, w)
	return v, m, smooth
}

func plantCrossoverFreq(plant *System) (float64, error) {
	wc, _, err := plantCrossoverFreqFrom(plant)
	return wc, err
}

// computePIDGains designs for sign·G and returns the gains scaled by sign,
// so a negative-DC plant gets the mirror of its positive twin's design.
// With stableFilter, a discrete forward-Euler derivative whose filter pole
// 1−Dt/Tf leaves the unit circle is redesigned with backward Euler.
func computePIDGains(plant *System, pidType PidtuneType, wc, pmDeg, sign float64, stableFilter bool) (*PID, error) {
	return pidtuneGains(plant, nil, pidType, wc, pmDeg, sign, stableFilter, false, pidtunePDLegacy, pidtunePIDFKeep)
}

func (td timeDomain) frequencyVariable(w float64) complex128 {
	if td.isContinuous() {
		return complex(0, w)
	}
	return cmplx.Exp(complex(0, w*td.dt))
}

// stiffPencilSplit is the split of stiffExplicitSplit before the fast part
// is folded: eq is the equilibrated sys, whose svdExplicit is the whole
// fold, slow the explicit slow part and fast the descriptor fast part (nil
// when the modes do not split), zeta the split's ζ″ and eCond the LU
// condition estimate of the E of sys (with ok false, set only when the
// equilibrated E is well conditioned). err reports a split with modes on
// both sides that failed or was not certified.
func stiffPencilSplit(sys *System) (eq, slow, fast *System, zeta, eCond float64, err error, ok bool) {
	eq, slow, fast, zeta, eCond, err, ok, _ = stiffPencilSplitRiders(sys, nil, splitDefault)
	return
}

// svdExplicit folds a full-rank E into the explicit realization
// (Σ⁻¹UᵀAV, Σ⁻¹UᵀB, CV, D) from E = UΣVᵀ. Row i is scaled by 1/σᵢ alone,
// so the result is the exact explicit form of a normwise nearby pencil,
// with the stiff directions confined to their own rows. The caller decides
// the rank of E; ok is false only for an exactly singular or non-finite E.
func svdExplicit(sys *System) (*System, bool) {
	out, _, ok := svdExplicitRiders(sys, nil)
	return out, ok
}

func reduceStaircase(sys *System) staircase {
	return reduceStaircaseWork(sys, new(zerosWork), 0)
}

// staircaseZeros returns the finite eigenvalues of the staircase-reduced
// pencil, the normal rank and the smallest rank-decision margin.
func staircaseZeros(sys *System) ([]complex128, int, float64, error) {
	st := reduceStaircase(sys)
	z, err := st.zeros()
	if err != nil {
		return nil, 0, 0, err
	}
	return z, st.rank, st.margin, nil
}

// plantCrossoverFreqFrom is plantCrossoverFreq, also reporting whether the
// crossover came from a pole fallback: G has no usable gain crossover,
// none above pidtuneMinCrossover, and a
// finite DC gain that is 0 (a zero at the integrator, whose rounded DC gain
// would give a -3 dB bandwidth at rounding level) or has no -3 dB
// bandwidth, as for a high-pass plant with |G| < 1, both taking half the
// slowest pole, or one pidtuneRolloffCrossover finds set by zeros near the
// integrator of a stable plant without a continuous delay; an unstable one
// needs the gain the bandwidth gives, which a crossover capped by its roots
// cannot reach, and a delay's lag at the capped crossover leaves a PDF
// needing phase lag where the delay-capped bandwidth has a robust design.
// A DC gain rounded to 0 on a pidtuneRoundedIntegrator plant is infinite.
// A finite DC gain whose every pole lies in pidtuneIntegratorCluster, as
// for poles and zeros 1e-9 off z = 1, leaves the pole fallback nothing, so
// it takes pidtuneIntegratingCrossover as the integrator it clusters into.
func plantCrossoverFreqFrom(plant *System) (float64, bool, error) {
	wc, src, err := plantCrossoverSource(plant)
	return wc, src != pidtuneCrossGain, err
}

// zeros returns the finite eigenvalues of the reduced pencil.
func (st staircase) zeros() ([]complex128, error) {
	return st.zerosWork(new(zerosWork))
}

func plantCrossoverSource(plant *System) (float64, pidtuneCrossover, error) {
	wc, src, _, _, err := plantCrossoverChoice(plant)
	return wc, src, err
}

// allowPeakAtInfinity drops the warning that a delayed feedthrough may give a
// higher peak as ω → ∞, so a test can check the value that comes with it.
func allowPeakAtInfinity(norm, omega float64, err error) (float64, float64, error) {
	if errors.Is(err, errDelayPeakAtInfinity) {
		err = nil
	}
	return norm, omega, err
}

func delayedPeak(sys *System) (float64, float64, error) {
	return allowPeakAtInfinity(HinfNorm(sys))
}

// farPeakTol is how far below a peak past the searched span the unverified
// value may lie.
const farPeakTol = 1e-5

// farPeakOK reports whether HinfNorm's result matches the peak want at wWant:
// to 1e-9 when verified, else from below to farPeakTol.
func farPeakOK(got, w, want, wWant float64, err error) bool {
	if errors.Is(err, errDelayPeakAtInfinity) {
		return got <= want*(1+1e-9) && got >= want*(1-farPeakTol)
	}
	return err == nil && math.Abs(got-want) <= 1e-9*want && math.Abs(w-wWant) <= 1e-3
}

// exactPencilAt solves (sE − A)U = B over the exact stored rationals.
// A singular pencil at s gives nil.
func exactPencilAt(sys *System, s complex128) (ur, ui [][]*big.Rat) {
	return solveExactPencil(sys, s, nil)
}

// solveExactPencil optionally fills inv with the rounded inverse. Solve
// [B I] together, keeping the inverse columns over the common determinant
// until rounding. Only the columns of U need reduced fractions.
func solveExactPencil(sys *System, s complex128, inv []complex128) (ur, ui [][]*big.Rat) {
	return solveExactPencilPoint(sys, pointAt(s), inv)
}

// exactEntry returns G_ij = Σ_l C_il·U_lj + D_ij from the exact U of
// exactPencilAt, rounded, and its terms T = Σ_l |C_il||U_lj| + |D_ij|,
// summed at exactCertPrec bits so that a |U_lj| beyond float64's range
// against a C_il that brings it back still counts, then rounded.
func exactEntry(sys *System, ur, ui [][]*big.Rat, i, j int) (complex128, float64) {
	if len(ur) == 0 {
		return complex(sys.D.At(i, j), 0), math.Abs(sys.D.At(i, j))
	}
	gr, gi := exactOutputEntry(sys, ur, ui, i, j)
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	T := nw().SetFloat64(math.Abs(sys.D.At(i, j)))
	for l, cl := range sys.C.RawRowView(i) {
		if cl == 0 {
			continue
		}
		a, b := nw().SetRat(ur[l][j]), nw().SetRat(ui[l][j])
		u := nw().Add(nw().Mul(a, a), nw().Mul(b, b))
		T.Add(T, u.Sqrt(u).Mul(u, nw().SetFloat64(math.Abs(cl))))
	}
	a, _ := gr.Float64()
	b, _ := gi.Float64()
	tv, _ := T.Float64()
	return complex(a, b), tv
}

func (w poleWindows) contain(s complex128) bool {
	for i, c := range w.centre {
		if cmplx.Abs(s-c) <= w.radius[i] {
			return true
		}
	}
	return false
}

// poleWindows are disks of the frequency plane.
type poleWindows struct {
	centre []complex128
	radius []float64
}

// finiteAll reports whether no v is NaN or ±Inf.
func finiteAll(v ...float64) bool {
	for _, x := range v {
		if !isFinite(x) {
			return false
		}
	}
	return true
}

// exactCertPrec is the precision at which descriptorTFVerified evaluates
// the returned coefficients.
const exactCertPrec = 320

// bigCoeffs converts c to exactCertPrec bits, exactly.
func bigCoeffs(c []float64) []*big.Float {
	out := make([]*big.Float, len(c))
	for i, v := range c {
		out[i] = new(big.Float).SetPrec(exactCertPrec).SetFloat64(v)
	}
	return out
}

// bigPolyAtOf is bigPolyAt of coefficients already at exactCertPrec bits.
func bigPolyAtOf(c []*big.Float, s complex128) (re, im *big.Float) {
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	sr, si := nw().SetFloat64(real(s)), nw().SetFloat64(imag(s))
	re, im = nw(), nw()
	var t1, t2 big.Float
	t1.SetPrec(exactCertPrec)
	t2.SetPrec(exactCertPrec)
	for _, v := range c {
		nr := nw().Sub(t1.Mul(re, sr), t2.Mul(im, si))
		ni := nw().Add(t1.Mul(re, si), t2.Mul(im, sr))
		re, im = nr.Add(nr, v), ni
	}
	return re, im
}

// quo returns num(s)/d at exactCertPrec bits, rounded once to complex128:
// rounding numerator and denominator first would overflow when only
// s^deg of one does (a false 0 or NaN). ok is false when d is zero.
func (d bigDen) quo(num []float64, s complex128) (complex128, bool) {
	return d.quoOf(bigCoeffs(num), s)
}

// quoOf is quo of a numerator already at exactCertPrec bits.
func (d bigDen) quoOf(num []*big.Float, s complex128) (complex128, bool) {
	if d.d2.Sign() == 0 {
		return 0, false
	}
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	nr, ni := bigPolyAtOf(num, s)
	re := nw().Add(nw().Mul(nr, d.dr), nw().Mul(ni, d.di))
	im := nw().Sub(nw().Mul(ni, d.dr), nw().Mul(nr, d.di))
	a, _ := re.Quo(re, d.d2).Float64()
	b, _ := im.Quo(im, d.d2).Float64()
	return complex(a, b), true
}

// bigDen is a denominator value d = dr + j·di at exactCertPrec bits with
// |d|², the divisor of bigDen.quo.
type bigDen struct{ dr, di, d2 *big.Float }

func newBigDen(den []float64, s complex128) bigDen {
	return newBigDenOf(bigCoeffs(den), s)
}

// newBigDenOf is newBigDen of coefficients already at exactCertPrec bits.
func newBigDenOf(den []*big.Float, s complex128) bigDen {
	dr, di := bigPolyAtOf(den, s)
	d2 := new(big.Float).SetPrec(exactCertPrec).Mul(dr, dr)
	d2.Add(d2, new(big.Float).SetPrec(exactCertPrec).Mul(di, di))
	return bigDen{dr, di, d2}
}

func descriptorTFVerified(sys *System, tf *TransferFunc) bool { return tfMatchesResponse(sys, tf) }

func descriptorZPKVerified(sys *System, _ *TransferFunc, z *ZPK) bool {
	return zpkMatchesResponse(sys, z)
}

func explicitTFVerified(sys *System, tf *TransferFunc) bool { return tfMatchesResponse(sys, tf) }

// tfWindows are the windows of tfPoleWindows: pole the windows of the
// row denominators' roots, which guard every entry, and zero, per entry
// (row-major i·m + j), the windows of that entry's numerator roots, which
// guard that entry only: a rounding-level zero of one numerator says
// nothing of the response of another.
type tfWindows struct {
	pole poleWindows
	zero []poleWindows
	m    int
}

// guards reports whether s lies in a window guarding entry (i, j): a pole
// window or a window of that entry's own numerator.
func (w tfWindows) guards(s complex128, i, j int) bool {
	if w.pole.contain(s) {
		return true
	}
	e := i*w.m + j
	return e < len(w.zero) && w.zero[e].contain(s)
}

// tfPoleWindows returns the windows of the roots of tf, the poles of every
// row's denominator and the zeros of every entry's numerator: per root λ of
// a polynomial c of degree d, the disk of radius β/tol about the centroid
// μ of the cluster of m roots about λ that rounding cannot separate, β =
// (Σ_k bound_k·|μ|^k / |c^(m)(μ)/m!|)^(1/m) its bound from coefficient
// bounds bound_k = (d + 1)·ε·‖c‖_∞, the rounding the reduction leaves in c:
// from m = 1 (μ = λ), the next nearest root of c joins while the radius
// recomputed for the merged cluster, with m + 1 about its centroid, still
// covers every member. The disk is capped at the distance from μ to the
// nearest pole of poles outside the cluster, and exists when β ≤ tol·|μ|
// or the cluster is rounding-level (|μ| ≤ β): there a rounding-level move
// of the roots changes the response by more than tol, so a point inside
// refutes nothing. A polynomial whose leading coefficient is within its own
// bound has no determined degree, and its roots get no window: a root
// that bound places anywhere would otherwise take its neighbours into
// a cluster with an unbounded disk.
func tfPoleWindows(tf *TransferFunc, poles []complex128, tol float64) tfWindows {
	var w poleWindows
	add := func(c []float64) {
		c = trimLeadingZeros(c)
		d := len(c) - 1
		if d < 1 {
			return
		}
		norm := 0.0
		for _, v := range c {
			norm = math.Max(norm, math.Abs(v))
		}
		bk := float64(d+1) * eps() * norm
		if bk >= math.Abs(c[0]) {
			return
		}
		r, err := Poly(c).Roots()
		if err != nil {
			return
		}
		radius := func(mu complex128, m int) float64 {
			sum, am := 0.0, cmplx.Abs(mu)
			for k := range d + 1 {
				sum += bk * math.Pow(am, float64(k))
			}
			return math.Pow(sum/cmplx.Abs(taylorCoef(c, mu, m)), 1/float64(m))
		}
		for _, lam := range r {
			members, mu := []complex128{lam}, lam
			beta := radius(mu, 1)
			for len(members) < d {
				next, best := complex(0, 0), math.Inf(1)
				for _, o := range r {
					if dist := cmplx.Abs(o - mu); !slices.Contains(members, o) && dist < best {
						next, best = o, dist
					}
				}
				cand := append(slices.Clone(members), next)
				var sum complex128
				for _, z := range cand {
					sum += z
				}
				nmu := sum / complex(float64(len(cand)), 0)
				nb := radius(nmu, len(cand))
				spread := 0.0
				for _, z := range cand {
					spread = math.Max(spread, cmplx.Abs(z-nmu))
				}
				if !(spread <= nb) {
					break
				}
				members, mu, beta = cand, nmu, nb
			}
			am := cmplx.Abs(mu)
			if !(beta <= tol*am || am <= beta) {
				continue
			}
			lim := math.Inf(1)
			for _, o := range poles {
				if !slices.Contains(members, o) {
					lim = math.Min(lim, cmplx.Abs(mu-o))
				}
			}
			w.centre = append(w.centre, mu)
			w.radius = append(w.radius, math.Min(beta/tol, lim))
		}
	}
	out := tfWindows{m: len(tf.Num[0])}
	for _, den := range tf.Den {
		add(den)
	}
	out.pole, w = w, poleWindows{}
	for i := range tf.Den {
		for _, num := range tf.Num[i] {
			add(num)
			out.zero = append(out.zero, w)
			w = poleWindows{}
		}
	}
	return out
}

// taylorCoef returns c^(m)(λ)/m! for the descending coefficients c.
func taylorCoef(c []float64, lam complex128, m int) complex128 {
	d := len(c) - 1
	var v complex128
	for k := m; k <= d; k++ {
		binom := 1.0
		for i := range m {
			binom = binom * float64(k-i) / float64(i+1)
		}
		v += complex(binom*c[d-k], 0) * cmplx.Pow(lam, complex(float64(k-m), 0))
	}
	return v
}

// dominatedFrequency is s_dom = max_l Σ_j|A_lj| / (ε·Σ_j|E_lj|) over the
// rows of the pencil with E nonzero: above it sE − A rounds to sE row by
// row, and the point at ∞ (descriptorTFInfinityRefutes) judges what is
// left of the band.
func dominatedFrequency(sys *System) float64 {
	n, _, _ := sys.Dims()
	sdom := 0.0
	for l := range n {
		var se, sa float64
		for j := range n {
			se += math.Abs(sys.E.At(l, j))
			sa += math.Abs(sys.A.At(l, j))
		}
		if se > 0 {
			sdom = math.Max(sdom, sa/(eps()*se))
		}
	}
	if sdom == 0 || math.IsInf(sdom, 0) {
		return math.MaxFloat64
	}
	return sdom
}

// belowLadderFloor is the frequency under which the continuation of the
// ladder below the roots of descriptorTFVerified stops: the largest w at
// which some row l of the pencil still tells s = jw from s = 0 to the data,
// w·Σ_j|E_lj| > ε·Σ_j|A_lj| (for a discrete model z = e^{jw} from z = 1,
// w·Σ_j|E_lj| > ε·Σ_j|E_lj − A_lj|), and at least the least positive
// normal number: below it the static probe covers the band.
func belowLadderFloor(sys *System) float64 {
	n, _, _ := sys.Dims()
	floor := 0.0
	for l := range n {
		var se, sa float64
		for j := range n {
			e, a := sys.E.At(l, j), sys.A.At(l, j)
			se += math.Abs(e)
			if sys.Dt != 0 {
				sa += math.Abs(e - a)
			} else {
				sa += math.Abs(a)
			}
		}
		if se > 0 {
			floor = math.Max(floor, eps()*sa/se)
		}
	}
	return math.Max(floor, 0x1p-1022)
}

// pow2ScaledSystem returns sys under the exact power-of-two scaling
// A_ij·2^(a+r_i−r_j), B_ij·2^(eb+r_i), C_ij·2^(ec−r_j), D·2^(eb+ec−a):
// G′(s) = 2^(eb+ec−a)·G(s/2^a), a diagonal similarity when a = 0.
func pow2ScaledSystem(t *testing.T, sys *System, a, eb, ec int, r []int) *System {
	t.Helper()
	n, m, p := sys.Dims()
	if r == nil {
		r = make([]int, n)
	}
	ld := func(v float64, e int) float64 {
		y := math.Ldexp(v, e)
		if math.Ldexp(y, -e) != v {
			t.Fatalf("scaling of %g by 2^%d is not exact", v, e)
		}
		return y
	}
	A, B, C, D := mat.NewDense(n, n, nil), mat.NewDense(n, m, nil), mat.NewDense(p, n, nil), mat.NewDense(p, m, nil)
	for i := range n {
		for j := range n {
			A.Set(i, j, ld(sys.A.At(i, j), a+r[i]-r[j]))
		}
		for j := range m {
			B.Set(i, j, ld(sys.B.At(i, j), eb+r[i]))
		}
	}
	for i := range p {
		for j := range n {
			C.Set(i, j, ld(sys.C.At(i, j), ec-r[j]))
		}
		for j := range m {
			D.Set(i, j, ld(sys.D.At(i, j), eb+ec-a))
		}
	}
	out, err := New(A, B, C, D, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// frozenSISOTF is the SISO transfer function num/den.
func frozenSISOTF(num, den []float64) *TransferFunc {
	return &TransferFunc{Num: [][][]float64{{num}}, Den: [][]float64{den}}
}

// zpkFillProbes returns k axis points log-spaced at the midpoints of k
// equal steps across the band of the model's eigenvalues and the zeros:
// for a continuous model ω over [lo/10, 10·hi], lo and hi the smallest and
// largest nonzero root modulus; for a discrete one θ over [lo/10, π], lo
// the smallest nonzero |r − 1| (at least √ε).
func zpkFillProbes(evals, zeros []complex128, discrete bool, k int) []complex128 {
	lo, hi := math.Inf(1), 0.0
	for _, set := range [][]complex128{evals, zeros} {
		for _, r := range set {
			w := cmplx.Abs(r)
			if discrete {
				w = cmplx.Abs(r - 1)
			}
			if w > 0 && !math.IsInf(w, 0) && !math.IsNaN(w) {
				lo, hi = math.Min(lo, w), math.Max(hi, w)
			}
		}
	}
	if hi == 0 {
		lo, hi = 1, 1
	}
	a, b := lo/10, 10*hi
	if discrete {
		a, b = math.Max(lo/10, math.Sqrt(eps())), math.Pi
		a = math.Min(a, b/10)
	}
	pts := make([]complex128, k)
	for i := range k {
		w := a * math.Pow(b/a, (float64(i)+0.5)/float64(k))
		if discrete {
			pts[i] = cmplx.Rect(1, w)
		} else {
			pts[i] = complex(0, w)
		}
	}
	return pts
}

func newBoundedResponse(sys *System, pts []complex128) boundedResponse {
	n, m, p := sys.Dims()
	return boundedResponseOf(newBalancedRealization(sys, n, m, p), pts)
}

// aberthRoots returns the roots of an ascending rational polynomial.
// Repeated roots stall Aberth. Split them exactly before iterating.
func aberthRoots(p []*big.Rat) ([]bigC, bool) {
	out := make([]bigC, 0, len(p)-1)
	q := integerDescending(p)
	for len(q) > 1 {
		f, g, ok := rootFactor(q)
		if !ok {
			return nil, false
		}
		z, ok := aberthFactor(f)
		if !ok {
			return nil, false
		}
		out = append(out, z...)
		q = g
	}
	return out, len(out) == len(p)-1
}

// zerosPolyRoots returns the roots of the ascending rational polynomial p
// of nonzero leading coefficient, those at the origin exactly.
func zerosPolyRoots(p []*big.Rat) ([]complex128, bool) {
	lo := 0
	for lo < len(p)-1 && p[lo].Sign() == 0 {
		lo++
	}
	var out []complex128
	if lo < len(p)-1 {
		roots, ok := aberthRoots(p[lo:])
		if !ok {
			return nil, false
		}
		out, ok = roundedPolyRoots(roots)
		if !ok {
			return nil, false
		}
	}
	for range lo {
		out = append(out, 0)
	}
	return out, true
}

// tfShape returns the roots of tf, the poles of every row's denominator
// and the zeros of every entry's numerator, the poles alone, its largest
// row denominator degree and the most by which an entry's numerator degree
// exceeds its row's; false when a root search fails.
func tfShape(tf *TransferFunc) (roots, poles []complex128, nf, polyDeg int, ok bool) {
	add := func(dst []complex128, c []float64) ([]complex128, bool) {
		c = trimLeadingZeros(c)
		if len(c) < 2 {
			return dst, true
		}
		r, err := Poly(c).Roots()
		if err != nil {
			return nil, false
		}
		for _, z := range r {
			if !slices.Contains(dst, z) {
				dst = append(dst, z)
			}
		}
		return dst, true
	}
	for i, den := range tf.Den {
		d := len(trimLeadingZeros(den)) - 1
		nf = max(nf, d)
		if poles, ok = add(poles, den); !ok {
			return nil, nil, 0, 0, false
		}
		for _, num := range tf.Num[i] {
			polyDeg = max(polyDeg, len(trimLeadingZeros(num))-1-d)
			if roots, ok = add(roots, num); !ok {
				return nil, nil, 0, 0, false
			}
		}
	}
	for _, z := range poles {
		if !slices.Contains(roots, z) {
			roots = append(roots, z)
		}
	}
	return roots, poles, nf, polyDeg, true
}

func exactCharPolySign(A *mat.Dense, s float64) int {
	raw := A.RawMatrix()
	n := raw.Rows
	M := make([][]*big.Rat, n)
	for i := range n {
		M[i] = make([]*big.Rat, n)
		for j := range n {
			M[i][j] = new(big.Rat).SetFloat64(-raw.Data[i*raw.Stride+j])
		}
		M[i][i].Add(M[i][i], new(big.Rat).SetFloat64(s))
	}
	return ratDet(M).Sign()
}

func ratDet(M [][]*big.Rat) *big.Rat {
	n := len(M)
	det := big.NewRat(1, 1)
	t := new(big.Rat)
	for k := range n {
		piv := -1
		for r := k; r < n; r++ {
			if M[r][k].Sign() != 0 {
				piv = r
				break
			}
		}
		if piv < 0 {
			return new(big.Rat)
		}
		if piv != k {
			M[k], M[piv] = M[piv], M[k]
			det.Neg(det)
		}
		det.Mul(det, M[k][k])
		for r := k + 1; r < n; r++ {
			if M[r][k].Sign() == 0 {
				continue
			}
			f := new(big.Rat).Quo(M[r][k], M[k][k])
			for c := k + 1; c < n; c++ {
				M[r][c].Sub(M[r][c], t.Mul(f, M[k][c]))
			}
		}
	}
	return det
}

func frexpExp(x float64) int {
	if be := int(math.Float64bits(x) >> 52 & 0x7ff); be != 0 {
		return be - 1022
	}
	_, e := math.Frexp(x)
	return e
}

// The discrete point is −p/q exactly. Form (pE + qA)U = −qB
// so no rounding of the point can turn a tiny response into zero.
func solveExactPencilPoint(sys *System, pt frequencyPoint, inv []complex128) (ur, ui [][]*big.Rat) {
	s := pt.p
	if !finiteComplex(s) || !finiteComplex(pt.q) || pt.q == 0 {
		return nil, nil
	}
	n, m, _ := sys.Dims()
	if n == 0 {
		return [][]*big.Rat{}, [][]*big.Rat{}
	}
	N, rhs := n, m
	if imag(s) != 0 || imag(pt.q) != 0 {
		N += n
	}
	if inv != nil {
		rhs += n
	}
	w := N + rhs
	ss := floatScale([]float64{real(s), imag(s)})
	qs := 0
	var qr, qi *big.Int
	if !pt.isPlain() {
		qs = floatScale([]float64{real(pt.q), imag(pt.q)})
		qr, qi = scaledInt(-real(pt.q), qs), scaledInt(-imag(pt.q), qs)
	}
	shift := max(ss, qs)
	for i := range n {
		shift = max(shift, ss+floatScale(sys.E.RawRowView(i)))
		shift = max(shift, qs+floatScale(sys.A.RawRowView(i)))
		if m != 0 {
			shift = max(shift, qs+floatScale(sys.B.RawRowView(i)))
		}
	}
	sr, si := scaledInt(real(s), ss), scaledInt(imag(s), ss)
	a := make([]*big.Int, N*w)
	slab := make([]big.Int, N*(w+rhs))
	for i := range a {
		a[i] = &slab[i]
	}
	var tmp big.Int
	put := func(row, col int, b *big.Int) {
		if qr != nil {
			if N != n {
				a[(row+n)*w+col].Mul(qi, b)
			}
			b.Mul(b, qr)
		}
		a[row*w+col] = b
	}
	for i := range n {
		ar, er := sys.A.RawRowView(i), sys.E.RawRowView(i)
		for j := range n {
			re := a[i*w+j]
			e := scaledInt(er[j], shift-ss)
			re.Mul(sr, e)
			v := scaledInt(ar[j], shift-qs)
			if qr == nil {
				re.Sub(re, v)
			} else {
				re.Sub(re, tmp.Mul(qr, v))
			}
			if N != n {
				im := a[(n+i)*w+j]
				im.Mul(si, e)
				if qi != nil {
					im.Sub(im, tmp.Mul(qi, v))
				}
				a[i*w+n+j].Neg(im)
				a[(n+i)*w+n+j].Set(re)
			}
		}
		if m != 0 {
			for j, b := range sys.B.RawRowView(i) {
				put(i, N+j, scaledInt(b, shift-qs))
			}
		}
		if inv != nil {
			unit := a[i*w+N+m+i]
			put(i, N+m+i, unit.SetBit(unit, shift-qs, 1))
		}
	}
	y := make([]*big.Int, N*rhs)
	for i := range y {
		y[i] = &slab[N*w+i]
	}
	det, ok := bareissSolve(a, y, N, rhs, new(big.Int))
	if !ok {
		return nil, nil
	}
	ur, ui = make([][]*big.Rat, n), make([][]*big.Rat, n)
	for i := range n {
		ur[i], ui[i] = make([]*big.Rat, m), make([]*big.Rat, m)
		for j := range m {
			ur[i][j] = new(big.Rat).SetFrac(y[i*rhs+j], det)
			ui[i][j] = new(big.Rat)
			if N != n {
				ui[i][j].SetFrac(y[(i+n)*rhs+j], det)
			}
		}
		if inv != nil {
			for j := range n {
				re := dyadicQuoFloat64(y[i*rhs+m+j], det, 0, 0)
				im := 0.0
				if N != n {
					im = dyadicQuoFloat64(y[(i+n)*rhs+m+j], det, 0, 0)
				}
				inv[i*n+j] = complex(re, im)
			}
		}
	}
	return ur, ui
}

func exactOutputEntry(sys *System, ur, ui [][]*big.Rat, i, j int) (re, im big.Rat) {
	var c, t big.Rat
	re.SetFloat64(sys.D.At(i, j))
	for k, w := range sys.C.RawRowView(i) {
		if w == 0 {
			continue
		}
		c.SetFloat64(w)
		re.Add(&re, t.Mul(&c, ur[k][j]))
		im.Add(&im, t.Mul(&c, ui[k][j]))
	}
	return re, im
}
