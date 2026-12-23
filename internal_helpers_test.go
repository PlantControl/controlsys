package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"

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

const sincosPairErr = 1.25 * termsEps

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

// tfEntryAt is num(s)/den(s) of descending float64 coefficients, divided
// at exactCertPrec bits and rounded once (bigDen.quo).
func tfEntryAt(num, den []float64, s complex128) (complex128, bool) {
	return newBigDen(den, s).quo(num, s)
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

// judgeDescriptorTF judges tf against full, the bounded pencil response of
// sys at pts (see descriptorTFVerified), with win the windows: an entry
// inside a window guarding it (tfWindows.guards: a pole window, or a zero
// window of its own numerator) neither refutes nor triggers exact
// evaluation.
func judgeDescriptorTF(sys *System, tf *TransferFunc, pts []complex128, full pencilBoundedResp, win tfWindows) []descriptorTFPoint {
	return judgeDescriptorTFCached(sys, tf, pts, full, win, nil)
}

// judgeDescriptorCached is judgeDescriptorTFCached for any model rows
// evaluate, with the bound 4ε·|tf| replaced by 4ε·mag. A row rows cannot
// evaluate finitely, a row whose scale is not finite, or an entry with a
// NaN or ±Inf quantity of the test keeps the point from verifying and
// refutes nothing itself; the finite entries are judged as ever, so their
// refutations stand whatever the order of the rows.
func judgeDescriptorCached(sys *System, rows descriptorRows, pts []complex128, full pencilBoundedResp, win tfWindows, c *pencilCache) []descriptorTFPoint {
	return judgeDescriptorPoints(sys, rows, pts, full, win, c, true)
}

// descriptorTFVerify is descriptorTFVerified without the memo.
func descriptorTFVerify(sys *System, tf *TransferFunc) bool {
	v, _ := descriptorTFJudge(sys, tf)
	return v
}

// descriptorTFPoints returns the points descriptorTFVerified judges for a
// transfer function with roots: descriptorTFProbes, the upward ladder to
// dominatedFrequency (continuous), the fixed fill rounds of
// zpkFillProbes(roots, 4·2^r), r = 0, 1, 2, and the downward ladder to
// belowLadderFloor; not the shortfall fills, ∞ nor the midpoints of
// stretches next to unverified points.
func descriptorTFPoints(sys *System, roots []complex128) []complex128 {
	pts := descriptorTFProbes(sys, roots)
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

// descriptorTFInfinityRefutes judges tf of the continuous descriptor sys at
// s = ∞ through the swapped pencil tA − E at t = 0. Its determinacy η_∞
// (pencilDeterminacy of GEPP on −E) at or above 1 concedes ∞ (false).
// Otherwise E is robustly invertible, every model within terms of the data
// is proper with G(∞) = D, and an entry refutes tf when tf has an s-term
// (polyDeg ≥ 1) or |t₀ − D| > √ε·max(|t₀|, |D|) + ε|D|/(1 − η_∞), t₀ = tf(∞)
// in exact rationals. When D = 0 = t₀ the Markov parameters decide: g_k =
// C(E⁻¹A)^(k−1)E⁻¹B exactly, t_k the s^(−k) coefficient of tf exactly, T_k
// = Σ_l |C_il||(E⁻¹A)^(k−1)E⁻¹B|_lj, and δ_1 the data bound of the swapped
// pencil's response at t = 0 (pencilBoundedResp, D = 0); order k refutes when |t_k − g_k| > √ε·max(|t_k|,
// |g_k|, T_k) + δ_k, and the next order is judged while t_k, g_k and T_k
// are all 0, up to n orders. δ_k above order 1 is markovBounds.bound over
// (1 − η_∞)^k.
func descriptorTFInfinityRefutes(sys *System, tf *TransferFunc) bool {
	return descriptorTFInfinityRefutesCached(sys, tf, nil)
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

// zerosVerdict judges the zeros and normal rank of the explicit square
// sys within terms: at full rank m the candidate det form (zerosCertify);
// rank 0 entrywise (every G_ij ≡ 0 within its terms), its zeros not
// judged (a departure, follow-up 6UHLZO) except where G ≡ 0 exactly,
// whose zero count must match the exact one (zerosExactZeroCount);
// otherwise (i) det G ≡ 0 (rank < m, skipped above zerosCertMaxRank,
// where (ii) and (iii) suffice), (ii) the rows of [C D] and columns of
// [B; D] of the balanced model dependent on rank of them to rounding
// (dependentRowBasis, rank ≤ k), and (iii) the candidate on the k×k
// sub-data of those rows and columns (rank ≥ k and the zeros). It is
// refuted when any part is, verified when every part is, else open,
// including a dynamic dependence (ii) does not show.
func zerosVerdict(sys *System, zeros []complex128, rank int) zerosCertVerdict {
	return zerosVerdictB(sys, zeros, rank, newZerosBudget())
}

// judgeDescriptorTFCached is judgeDescriptorTF taking exact evaluations of
// open points from c (nil: none cached).
func judgeDescriptorTFCached(sys *System, tf *TransferFunc, pts []complex128, full pencilBoundedResp, win tfWindows, c *pencilCache) []descriptorTFPoint {
	return judgeDescriptorCached(sys, newTFRows(tf), pts, full, win, c)
}

// descriptorTFJudge is descriptorTFVerify also returning, when a point
// refutes tf, the entries (row-major i·m + j) refuted there; none when tf
// is only short of verified points or the point at ∞ refutes it.
func descriptorTFJudge(sys *System, tf *TransferFunc) (bool, []int) {
	return descriptorTFJudgeCached(sys, tf, nil)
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
