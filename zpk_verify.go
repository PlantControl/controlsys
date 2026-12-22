package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

type zpkVerdict int

const (
	zpkOpen zpkVerdict = iota
	zpkVerified
	zpkRefuted
)

type zpkPointVerdict int

const (
	zpkPointOpen zpkPointVerdict = iota
	zpkPointVerified
	// zpkPointUndetermined is a point where an entry fails against
	// tol·scale and the data do not determine its terms (δ_ap ≥ T̂).
	zpkPointUndetermined
	zpkPointRefuted
	// zpkPointConceded is a structured point where double-double GEPP
	// pivots exactly zero: an exact pole of the stored matrices.
	zpkPointConceded
)

// zpkRowCheck verifies candidate zero-pole-gain forms of one output row
// against ref, the row's structurally minimal part (Sminreal), an explicit
// single-output model of order n_r: the stored model's response restricted
// exactly. ref is held I/O-normalised (ioNormalized): all of B and the C
// row scaled exactly by powers of two and D to match, every candidate gain
// compared rescaled by 2^−gainExp as rounded, so exact power-of-two
// scalings of B and of the C row give the same verdict to the same
// candidate; where a scaling is inexact the stored row is used. evals are
// the eigenvalues of ref's A (no eigenvectors); ρ₀ =
// n_r·ε·‖Â‖_F, Â the power-of-two balanced A of boundedResponse; the
// rounding bounds β (eigenRoundingBounds) and the per-pole resolutions
// ρ_k = min(ρ₀, 2n_r·β_k) of the poles resolved from zero (modelPoles) are
// formed only when a point lies within n_r·ε·|s| + ρ₀ of an eigenvalue, a
// shared-pole window is needed or a spectral gap is found. br is that
// balanced realization, shared by every solve of the row; the
// double-double and exact responses at a point depend on ref alone, so
// they are formed once per point across the candidates (ddMemo, exMemo).
type zpkRowCheck struct {
	peakPoint            complex128
	peakRatio            float64
	ref                  *System
	n, m                 int
	discrete             bool
	tol                  float64
	ab                   *mat.Dense
	scale                []float64
	evals                []complex128
	exact                zpkExactRoots
	rho0                 float64
	mp                   modelPoles
	betaDone             bool
	betaOK               bool
	gapDone              bool
	cutoff               float64
	gapOK                bool
	pf                   zpkPointFactors
	br                   balancedRealization
	dinv                 []float64
	ddMemo               map[[2]uint64]zpkResponseMemo
	exMemo               map[[2]uint64]zpkResponseMemo
	zv                   []complex128
	zb                   []float64
	ddw                  zpkDDWork
	gainExp              int
	d0                   []float64
	shw                  zpkDDWork
	ddShare              []zpkDDShare
	brChecked, brIsExact bool
}

// zpkResponseMemo is the candidate-independent outcome of a response
// evaluation at one point, D included.
type zpkResponseMemo struct {
	e        []zpkEntryBounds
	zero, ok bool
}

func zpkPointKey(s complex128) [2]uint64 {
	return [2]uint64{math.Float64bits(real(s)), math.Float64bits(imag(s))}
}

func newZPKRowCheck(ref *System) (*zpkRowCheck, bool) {
	n, m, _ := ref.Dims()
	c := &zpkRowCheck{ref: ref, n: n, m: m, discrete: ref.Dt != 0, tol: math.Sqrt(eps())}
	if n == 0 {
		return c, false
	}
	dr := ref.D.RawMatrix()
	c.d0 = append([]float64(nil), dr.Data[:m]...)
	if nr, eb, ec, ok := ioNormalized(ref); ok && nr != ref {
		c.ref, ref = nr, nr
		c.gainExp = eb + ec[0]
	}
	raw := ref.A.RawMatrix()
	a := make([]float64, n*n)
	for i := range n {
		copy(a[i*n:i*n+n], raw.Data[i*raw.Stride:i*raw.Stride+n])
	}
	ab, scale := balance(a, n)
	c.ab, c.scale = mat.NewDense(n, n, ab), scale
	var eig storedEigen
	if !eig.Factorize(c.ab, mat.EigenNone) {
		return c, false
	}
	c.evals = eig.Values(nil)
	c.br = newRealizationCopy(ref, n, m, 1)
	c.dinv = make([]float64, n)
	for i := range c.dinv {
		c.dinv[i] = 1
	}
	c.br.balance(c.dinv)
	norm := 0.0
	for _, a := range c.br.a {
		norm = math.Hypot(norm, a)
	}
	c.rho0 = float64(n) * eps() * norm
	return c, true
}

// ensureBeta forms the rounding bounds and resolutions of evals.
func (c *zpkRowCheck) ensureBeta() bool {
	if c.betaDone {
		return c.betaOK
	}
	c.betaDone = true
	ev, beta, ok := eigenRoundingBounds(c.ab)
	if !ok {
		return false
	}
	nk := len(c.evals)
	mp := modelPoles{evals: c.evals, beta: make([]float64, nk), resolved: make([]bool, nk), rho: make([]float64, nk), rho0: c.rho0}
	for k, e := range c.evals {
		if j := zpkNearest(ev, e); j >= 0 {
			mp.beta[k] = beta[j]
		}
		mp.resolved[k] = e != 0 && mp.beta[k] < cmplx.Abs(e)
		mp.rho[k] = c.rho0
		if mp.resolved[k] {
			mp.rho[k] = math.Min(c.rho0, 2*float64(c.n)*mp.beta[k])
		}
	}
	c.mp, c.betaOK = mp, true
	return true
}

// dropped reports whether s lies within n_r·ε·|s| + ρ_k of eigenvalue λ_k,
// where sI − A is singular to the precision the solve reaches (axisProbes);
// ok is false when the bounds it needs do not converge.
func (c *zpkRowCheck) dropped(s complex128) (drop, ok bool) {
	rs := float64(c.n) * eps() * cmplx.Abs(s)
	near := false
	for _, e := range c.evals {
		if cmplx.Abs(s-e) <= rs+c.rho0 {
			near = true
			break
		}
	}
	if !near {
		return false, true
	}
	if !c.ensureBeta() {
		return false, false
	}
	for k, e := range c.evals {
		if cmplx.Abs(s-e) <= rs+c.mp.rho[k] {
			return true, true
		}
	}
	return false, true
}

// windows forms the shared-pole windows of the candidate's poles
// (zpkSharedPoleWindows), none when the bounds do not converge. A
// candidate pole is shared only with a certified exact eigenvalue of ref's
// A (zpkExactRoots) that has the model pole as its nearest computed one.
func (c *zpkRowCheck) windows(cand *zpkCandidate) *poleWindows {
	if cand.win == nil {
		if !c.ensureBeta() {
			cand.win = &poleWindows{}
			return cand.win
		}
		w := zpkSharedPoleWindows(c.mp, cand.poles, c.tol, c.discrete, func(lr complex128, k int, r float64) bool {
			return c.shares(k, lr, r)
		})
		cand.win = &w
	}
	return cand.win
}

// inWindow reports whether the axis point s lies in a shared-pole window
// of the candidate's poles.
func (c *zpkRowCheck) inWindow(cand *zpkCandidate, s complex128) bool {
	if zpkWindowPointHook != nil {
		zpkWindowPointHook(c.discrete, s)
	}
	return c.windows(cand).contain(s)
}

// zpkWindowPointHook is a test-only seam, nil outside tests: it sees every
// point inWindow is asked about.
var zpkWindowPointHook func(discrete bool, s complex128)

// gap returns the cutoff of a resolved spectral gap of ref (resolvedGap),
// 0 when there is none or the model is discrete; ok is false when the
// bounds it needs do not converge.
func (c *zpkRowCheck) gap() (float64, bool) {
	if c.gapDone {
		return c.cutoff, c.gapOK
	}
	c.gapDone, c.gapOK = true, true
	if c.discrete || c.n < 2 {
		return 0, true
	}
	if _, ok := topGap(c.evals, nil); !ok {
		return 0, true
	}
	if !c.ensureBeta() {
		c.gapOK = false
		return 0, false
	}
	if cutoff, ok := topGap(c.evals, c.mp.resolved); ok {
		c.cutoff = cutoff
	}
	return c.cutoff, true
}

// check verifies cand against ref. The contract, per entry G_j − Z_j of the
// row at every axis point s where the stored realization determines its
// terms in floating point, outside the shared-pole windows of its poles,
// is |G_j(s) − Z_j(s)| ≤ tol·max(scale, T_j), tol = √ε, scale the largest
// |G_j|, |Z_j| of the row and T_j = Σ_l |C_l||X_lj(s)| + |D_j| the entry's
// terms, X = (sI − A)⁻¹B: the terms exceed |G_j| only where the response
// cancels, below which no roots computed in floating point place a zero.
//
// At a point, with computed Ĝ (boundedResponse plus D, its addition
// rounded by γ₁·|Ĝ|) and Ẑ (zpkEvalBounded), an entry verifies when
// |Ĝ − Ẑ| + δ_G + δ_Z ≤ tol·max(scale, T̂ − δ_T), δ the verification
// bounds and δ_T the bound on |T̂ − T| (zpkPointFactors), and refutes cand
// when |Ĝ − Ẑ| − δ_G,comp − δ_Z > tol·max(scale, T̂ + δ_T) outside a
// window: the exact deviation is then within, or beyond, the contract. An
// entry with δ_T ≥ T̂ has only scale as a lower bound of its contract:
// failing against it, the point is undetermined, neither verifying nor
// refuting. An entry left open is judged again with the compensated bounds
// (sharpenAt), refining Û only where η < 1 (zpkPointFactors), and the
// terms bound of the refined Û is used with that of the plain one.
//
// The structured points are the axis points beside every root of cand and
// every eigenvalue of ref (eigenAxisProbes), the static point (s = 0, z =
// 1) and, for a discrete model, z = −1. Each must verify or be conceded: a
// point within n_r·ε·|s| + ρ_k of eigenvalue λ_k (dropped), an undetermined
// point, or an open one inside a shared-pole window. A structured point
// where double GEPP meets an exactly zero pivot is judged in double-double
// (zpkDDPoint), and conceded only where that pivots exactly zero too, at
// an exact pole of the stored matrices. The verified points,
// conjugate-weighted (probeWeight), must give at least n_r + d + 1
// interpolation conditions, d the largest root count of the row's
// channels: G_j − Z_j has a numerator of degree at most n_r + d, so
// agreement at n_r + d + 1 points fixes it in exact arithmetic, but bounds
// it nowhere between them. While short of the count, up to three rounds of
// zpkFillProbes add a geometric fill of ⌈s/2⌉·2^r points in round r, s the
// shortfall after the structured points. Across a resolved spectral gap of
// a continuous ref (gap) each side needs its own count, by
// frequencyAxisCutAcrossGap's rule, with the eigenvalues of ref and the
// poles of cand in the roles of the model's and the cut's.
//
// Every structured point double leaves undetermined is judged in
// double-double before the row is accepted: a refutation there drops cand,
// and one still undetermined is open, so no structured point is conceded
// for undetermined terms. A row still short or open is judged again in
// double-double at its remaining open and undetermined points, structured
// and fill.
//
// A candidate verified so far is then judged, refute-only, at points where
// a missing or misplaced pole shows between the sampled ones (probe): the
// contract leaves out the windows and the check the drop disks, so the
// first point outside each is where the nil first claims agreement.
func (c *zpkRowCheck) check(cand *zpkCandidate) zpkVerdict {
	c.peakRatio = 0
	nc := c.normalised(cand)
	v, structured, pts, verdicts := c.checkPoints(nc)
	if v == zpkVerified {
		v, pts, verdicts = c.probe(nc, structured, pts, verdicts)
	}
	if v == zpkVerified && c.infinityRefutes(cand) {
		v = zpkRefuted
	}
	if v == zpkVerified {
		v, pts, verdicts = c.probePeak(nc, pts, verdicts)
	}
	v = c.done(nc, v, pts, verdicts)
	cand.win = nc.win
	return v
}

// infinityRefutes judges cand at s = ∞, the limit of the contract on a
// continuous row without E, exactly: G_j(∞) = D_j, and Z_j(∞) = K_j when
// channel j has as many zeros as poles, 0 when it has fewer, unbounded when
// it has more; T_j(∞) = |D_j| and scale(∞) the largest |D_l|, |Z_l(∞)|.
// cand is refuted when a channel has more zeros than poles, or when
// |Z_j(∞) − D_j| > tol·scale(∞): both sides are stored numbers, cand's own
// gains and the stored D, so only the subtraction and the product round.
// The point is in no window and no drop disk and is not an interpolation
// condition of the count.
func (c *zpkRowCheck) infinityRefutes(cand *zpkCandidate) bool {
	if c.discrete || c.ref.E != nil {
		return false
	}
	zi := make([]float64, c.m)
	scale := 0.0
	for j := range c.m {
		switch nz, np := len(cand.zeros[j]), len(cand.poles[j]); {
		case nz > np:
			return true
		case nz == np:
			zi[j] = cand.gains[j]
		}
		if math.IsNaN(zi[j]) || math.IsInf(zi[j], 0) {
			return false
		}
		scale = math.Max(scale, math.Max(math.Abs(zi[j]), math.Abs(c.d0[j])))
	}
	bar := c.tol * scale * (1 + 2*eps())
	for j := range c.m {
		if math.Abs(zi[j]-c.d0[j])*(1-2*eps()) > bar {
			return true
		}
	}
	return false
}

// normalised is cand as compared with the I/O-normalised ref: every gain
// rescaled by 2^−gainExp, as rounded; cand itself when gainExp is 0.
func (c *zpkRowCheck) normalised(cand *zpkCandidate) *zpkCandidate {
	if c.gainExp == 0 {
		return cand
	}
	g := make([]float64, len(cand.gains))
	for j, x := range cand.gains {
		g[j] = math.Ldexp(x, -c.gainExp)
	}
	return &zpkCandidate{zeros: cand.zeros, poles: cand.poles, gains: g, win: cand.win}
}

// checkPoints is check up to the probes: its verdict, the structured
// points before the drop rule, and the judged points with their verdicts.
func (c *zpkRowCheck) checkPoints(cand *zpkCandidate) (zpkVerdict, []complex128, []complex128, []zpkPointVerdict) {
	var roots, zeros, poles []complex128
	d := 0
	for j := range c.m {
		roots = append(roots, cand.zeros[j]...)
		roots = append(roots, cand.poles[j]...)
		zeros = append(zeros, cand.zeros[j]...)
		d = max(d, len(cand.poles[j]), len(cand.zeros[j]))
		if len(cand.poles[j]) > len(poles) {
			poles = cand.poles[j]
		}
	}
	structured := eigenAxisProbes(roots, c.discrete)
	structured = append(structured, eigenAxisProbes(c.evals, c.discrete)...)
	if c.discrete {
		structured = append(structured, 1, -1)
	} else {
		structured = append(structured, 0)
	}
	pts, ok := c.kept(nil, structured)
	if !ok {
		return zpkOpen, structured, nil, nil
	}
	nStruct := len(pts)
	verdicts, refuted := c.judge(cand, pts, true, false)
	if refuted {
		return zpkRefuted, structured, pts, verdicts
	}
	cutoff, ok := c.gap()
	if !ok {
		return zpkOpen, structured, pts, verdicts
	}
	need, needSlow, needFast, slowScale := c.n+d+1, 1, 1, 0.0
	sided := cutoff > 0
	if sided {
		for _, set := range [][]complex128{c.evals, poles} {
			for _, ev := range set {
				if a := cmplx.Abs(ev); a >= cutoff {
					needFast++
				} else {
					needSlow++
					slowScale = math.Max(slowScale, a)
				}
			}
		}
	}
	var verified, slow, fast int
	tally := func() {
		verified, slow, fast = 0, 0, 0
		for k, v := range verdicts {
			if v != zpkPointVerified {
				continue
			}
			w := probeWeight(pts[k])
			verified += w
			switch a := cmplx.Abs(pts[k]); {
			case !sided:
			case a >= cutoff:
				fast += w
			case a <= slowScale:
				slow += w
			}
		}
	}
	short := func() int {
		s := need - verified
		if sided {
			s = max(s, needSlow-slow, needFast-fast)
		}
		return s
	}
	structuredOK := func(concedeUndetermined bool) bool {
		for k, v := range verdicts[:nStruct] {
			switch {
			case v == zpkPointVerified || v == zpkPointConceded:
			case v == zpkPointUndetermined && concedeUndetermined:
			case v == zpkPointOpen && c.inWindow(cand, pts[k]):
			default:
				return false
			}
		}
		return true
	}
	tally()
	base := (short() + 1) / 2
	for round := 0; round < 3 && short() > 0; round++ {
		fill, ok := c.kept(pts, zpkFillProbes(c.evals, zeros, c.discrete, base<<round))
		if !ok {
			return zpkOpen, structured, pts, verdicts
		}
		v, refuted := c.judge(cand, fill[len(pts):], false, false)
		if refuted {
			return zpkRefuted, structured, fill, append(verdicts, v...)
		}
		pts = fill
		verdicts = append(verdicts, v...)
		tally()
	}
	if zpkSkipDD {
		if short() <= 0 && structuredOK(true) {
			return zpkVerified, structured, pts, verdicts
		}
		return zpkOpen, structured, pts, verdicts
	}
	dd := make([]bool, len(pts))
	rowLevel := false
	redo := func(k int) bool {
		dd[k] = true
		if zpkDDHook != nil {
			zpkDDHook(rowLevel)
		}
		v, ok := c.ddPoint(cand, pts[k], k < nStruct, false)
		if v == zpkPointRefuted {
			verdicts[k] = v
			return false
		}
		if ok {
			verdicts[k] = v
		}
		return true
	}
	for k, v := range verdicts[:nStruct] {
		if v == zpkPointUndetermined && !redo(k) {
			return zpkRefuted, structured, pts, verdicts
		}
	}
	tally()
	if short() <= 0 && structuredOK(false) {
		return zpkVerified, structured, pts, verdicts
	}
	rowLevel = true
	for k, v := range verdicts {
		if !dd[k] && (v == zpkPointOpen || v == zpkPointUndetermined) && !redo(k) {
			return zpkRefuted, structured, pts, verdicts
		}
	}
	tally()
	if short() <= 0 && structuredOK(false) {
		return zpkVerified, structured, pts, verdicts
	}
	return zpkOpen, structured, pts, verdicts
}

// zpkEdgeProbe is an axis point at the boundary of a dropped or windowed
// zone, at parameter tb, the zone's structured point at t0 (ω on the
// imaginary axis, θ on the unit circle).
type zpkEdgeProbe struct {
	s      complex128
	t0, tb float64
}

// probe judges the verified cand, refute-only, at:
//   - the edge points: for every structured point that is dropped or inside
//     a shared-pole window of cand, the first axis point on each side that
//     is neither (zpkZoneEdges);
//   - Reduce's decade points (decadeAxisProbes);
//   - continuous, that grid continued to its first point above the largest
//     eigenvalue or root of cand;
//
// skipping points already judged, dropped or inside a window. A probe
// refutes when |Ĝ − Ẑ| − δ_G,comp − δ_Z − γ₁|Ĝ| > tol·max(scale, T̂ + δ_T)
// + δ_data, δ_data the change of the response under a componentwise
// ε-rounding of the stored A, B and C, formed by the tier that judges the
// point: double, and double-double where double leaves it open or
// undetermined. A tier that cannot form δ_data does not refute.
//
// Between an edge and the first point a tier verifies the deviation can
// exceed the bar's data term, so from every edge probe no tier verifies
// probes continue outward at t0 + (tb − t0)·10^(k/2), the half-decade
// ladder of descriptorTFLadder, until a tier verifies one (a point already
// verified counts), one refutes, or the axis ends: θ > π, or continuous
// t > 10× the largest eigenvalue or root. Points inside a zone or already
// judged and not verified are skipped. Continuous with no finite nonzero
// eigenvalue or root, the walk ends at its first point a tier judges. A
// probe never verifies, counts or blocks: cand stays verified unless one
// refutes it.
func (c *zpkRowCheck) probe(cand *zpkCandidate, structured, pts []complex128, verdicts []zpkPointVerdict) (zpkVerdict, []complex128, []zpkPointVerdict) {
	if !c.ensureBeta() {
		return zpkVerified, pts, verdicts
	}
	usable := func(s complex128) bool {
		if slices.Contains(pts, s) || c.inWindow(cand, s) {
			return false
		}
		drop, ok := c.dropped(s)
		return ok && !drop
	}
	edges := c.zpkZoneEdges(cand, structured)
	var probes []complex128
	add := func(s complex128) {
		if !slices.Contains(probes, s) && usable(s) {
			probes = append(probes, s)
		}
	}
	for _, e := range edges {
		add(e.s)
	}
	resolved := true
	for _, r := range c.mp.resolved {
		resolved = resolved && r
	}
	grid := decadeAxisProbes(c.evals, resolved, c.discrete)
	for _, s := range grid {
		add(s)
	}
	top := 0.0
	if !c.discrete {
		for _, e := range c.evals {
			top = math.Max(top, cmplx.Abs(e))
		}
		for j := range c.m {
			for _, set := range [][]complex128{cand.zeros[j], cand.poles[j]} {
				for _, r := range set {
					top = math.Max(top, cmplx.Abs(r))
				}
			}
		}
	}
	if !c.discrete && len(grid) > 0 {
		w := imag(grid[len(grid)-1])
		for w <= top && w > 0 && !math.IsInf(w, 0) {
			w *= 10
			if !math.IsInf(w, 0) {
				add(complex(0, w))
			}
		}
		// Both strictly proper responses vanish at infinity even if their
		// leading terms disagree. Check finite frequencies beyond the roots.
		for _, factor := range [...]float64{1 / math.Sqrt(c.tol), 1 / c.tol} {
			if w > 0 && w <= math.MaxFloat64/factor {
				add(complex(0, w*factor))
			}
		}
	}
	vs, refuted := c.judge(cand, probes, false, true)
	if refuted {
		k := slices.Index(vs, zpkPointRefuted)
		return zpkRefuted, append(pts, probes[:k+1]...), append(verdicts, vs[:k+1]...)
	}
	base := len(pts)
	pts, verdicts = append(pts, probes...), append(verdicts, vs...)
	for k := range probes {
		if _, ok := c.settle(cand, pts, verdicts, base+k); !ok {
			return zpkRefuted, pts, verdicts
		}
	}
	hiT, bounded := math.Pi, true
	if !c.discrete {
		hiT, bounded = 10*top, top > 0 && !math.IsInf(top, 0)
		if !bounded {
			hiT = math.Inf(1)
		}
	}
	for _, e := range edges {
		k := slices.Index(probes, e.s)
		if k < 0 || verdicts[base+k] == zpkPointVerified {
			continue
		}
		for p := math.Sqrt(10); ; p *= math.Sqrt(10) {
			t := e.t0 + (e.tb-e.t0)*p
			if !(t >= 0 && t <= hiT) || math.IsInf(t, 0) {
				break
			}
			s := complex(0, t)
			if c.discrete {
				s = cmplx.Rect(1, t)
			}
			if j := slices.Index(pts, s); j >= 0 {
				if verdicts[j] == zpkPointVerified {
					break
				}
				continue
			}
			if !usable(s) {
				continue
			}
			v, _ := c.judge(cand, []complex128{s}, false, true)
			pts, verdicts = append(pts, s), append(verdicts, v[0])
			judged, ok := c.settle(cand, pts, verdicts, len(pts)-1)
			if !ok {
				return zpkRefuted, pts, verdicts
			}
			if verdicts[len(pts)-1] == zpkPointVerified || !bounded && judged {
				break
			}
		}
	}
	return zpkVerified, pts, verdicts
}

// settle finishes the probe at pts[k], judged in double as verdicts[k]:
// a point double leaves open or undetermined is judged in double-double
// too. ok is false when a tier refutes cand; judged reports that a tier
// formed its bounds there.
func (c *zpkRowCheck) settle(cand *zpkCandidate, pts []complex128, verdicts []zpkPointVerdict, k int) (judged, ok bool) {
	v := verdicts[k]
	switch v {
	case zpkPointRefuted:
		return true, false
	case zpkPointVerified:
		return true, true
	}
	dv, dok := c.ddPoint(cand, pts[k], false, true)
	if dok {
		verdicts[k] = dv
	}
	if dv == zpkPointRefuted {
		return true, false
	}
	return v == zpkPointOpen || dok && (dv == zpkPointVerified || dv == zpkPointOpen), true
}

// zpkZoneEdges returns, for every structured point that is dropped or
// inside a shared-pole window of cand, the first axis point on each side
// that is neither, found by doubling the step from the point and then
// bisecting the last step.
func (c *zpkRowCheck) zpkZoneEdges(cand *zpkCandidate, structured []complex128) []zpkEdgeProbe {
	c.windows(cand)
	n := float64(c.n)
	hiT := math.Inf(1)
	if c.discrete {
		hiT = math.Pi
	}
	at := func(t float64) complex128 {
		if c.discrete {
			return cmplx.Rect(1, t)
		}
		return complex(0, t)
	}
	inside := func(t float64) (bool, float64) {
		s := at(t)
		rs := n * eps() * cmplx.Abs(s)
		for k, e := range c.evals {
			if cmplx.Abs(s-e) <= rs+c.mp.rho[k] {
				return true, rs + c.mp.rho[k]
			}
		}
		for i, ctr := range cand.win.centre {
			if cmplx.Abs(s-ctr) <= cand.win.radius[i] {
				return true, cand.win.radius[i]
			}
		}
		return false, 0
	}
	var out []zpkEdgeProbe
	for _, s := range structured {
		t0 := math.Abs(imag(s))
		if c.discrete {
			t0 = math.Abs(cmplx.Phase(s))
		}
		in, r := inside(t0)
		if !in || math.IsInf(r, 0) {
			continue
		}
		for _, dir := range []float64{1, -1} {
			h := eps() * math.Max(t0, r)
			a, b, found := t0, t0, false
			for it := 0; it < 2200 && h > 0; it++ {
				b = t0 + dir*h
				if b < 0 || b > hiT || math.IsInf(b, 0) {
					break
				}
				if in, _ := inside(b); !in {
					found = true
					break
				}
				a = b
				h *= 2
			}
			if !found {
				continue
			}
			for range 64 {
				mid := a + (b-a)/2
				if mid == a || mid == b {
					break
				}
				if in, _ := inside(mid); in {
					a = mid
				} else {
					b = mid
				}
			}
			e := at(b)
			if !slices.ContainsFunc(out, func(x zpkEdgeProbe) bool { return x.s == e }) {
				out = append(out, zpkEdgeProbe{s: e, t0: t0, tb: b})
			}
		}
	}
	return out
}

// done reports the verdict of cand with its points to zpkCheckHook.
func (c *zpkRowCheck) done(cand *zpkCandidate, v zpkVerdict, pts []complex128, verdicts []zpkPointVerdict) zpkVerdict {
	if zpkCheckHook != nil {
		zpkCheckHook(c.ref, cand, v, pts, verdicts)
	}
	return v
}

// zpkCheckHook is a test-only seam, nil outside tests: it sees the verdict
// of every candidate check judges, with its points and their verdicts so
// far.
var zpkCheckHook func(ref *System, cand *zpkCandidate, v zpkVerdict, pts []complex128, verdicts []zpkPointVerdict)

// zpkDDShareOff is a test-only seam, false outside tests: true sends every
// shares question past the anchors to the exact polynomial.
var zpkDDShareOff bool

// zpkSkipDD is a test-only seam, false outside tests: true leaves out the
// double-double stage of check.
var zpkSkipDD bool

// kept appends to pts the points of extra not already in it and not
// dropped; ok is false when the drop rule's bounds do not converge.
func (c *zpkRowCheck) kept(pts, extra []complex128) ([]complex128, bool) {
	out := pts
	for _, s := range extra {
		if slices.Contains(out, s) {
			continue
		}
		drop, ok := c.dropped(s)
		if !ok {
			return nil, false
		}
		if !drop {
			out = append(out, s)
		}
	}
	return out, true
}

// zpkEntryBounds are the values check judges an entry by: the computed
// response Ĝ (with D), its verification and computational bounds, the
// lower and upper bounds lo ≤ T ≤ hi on its terms, and, where hasData,
// data, the bound a probe refutes beyond (check.probe).
type zpkEntryBounds struct {
	g          complex128
	ver, comp  float64
	lo, hi     float64
	data       float64
	determined bool
	hasData    bool
	terms      float64
}

// zpkJudgeEntries classifies a point from its entry bounds e and the
// candidate's values zv with their bounds zb (check). An entry with a
// non-finite quantity is undetermined, neither verifying nor refuting, and
// a point whose tol·scale is not finite is undetermined. At a probe the
// refutation bound adds the entry's data, and an entry without data that
// does not verify is undetermined. So is a point whose scale and entry
// terms all lie below the normal float64 range (R2.8): every bound here is
// a rounding bound relative to them, and bounds nothing once they
// underflow; at a response that underflowed to 0 they are 0.
func (c *zpkRowCheck) zpkJudgeEntries(cand *zpkCandidate, s complex128, e []zpkEntryBounds, zv []complex128, zb []float64, probe bool) zpkPointVerdict {
	scale := 0.0
	for j := range e {
		scale = math.Max(scale, math.Max(cmplx.Abs(e[j].g), cmplx.Abs(zv[j])))
	}
	ts := c.tol * scale
	if !isFinite(ts) {
		return zpkPointUndetermined
	}
	tm := scale
	for j := range e {
		tm = math.Max(tm, e[j].terms)
	}
	if tm < 0x1p-1022 {
		return zpkPointUndetermined
	}
	v := zpkPointVerified
	undetermined := func() {
		if v == zpkPointVerified || probe {
			v = zpkPointUndetermined
		}
	}
	for j, x := range e {
		gr := cmplx.Abs(x.g) * gammaN(1)
		diff := cmplx.Abs(x.g - zv[j])
		if diff > ts*.5 {
			margin := c.tol * math.Max(scale, x.terms)
			if x.hasData {
				margin += x.data
			}
			if margin > 0 && diff-x.comp-gr-zb[j] > math.Max(.5, c.peakRatio)*margin {
				c.peakRatio = (diff - x.comp - gr - zb[j]) / margin
				c.peakPoint = s
			}
		}

		lhs := diff + x.ver + gr + zb[j]
		if !finiteAll(lhs, x.comp, x.lo, x.hi) {
			undetermined()
			continue
		}
		if lhs <= ts {
			continue
		}
		if !x.determined || !(x.lo > 0) {
			undetermined()
			continue
		}
		if lhs <= c.tol*math.Max(scale, x.lo) {
			continue
		}
		bar := c.tol * math.Max(scale, x.hi)
		if probe {
			if !x.hasData || !isFinite(x.data) {
				undetermined()
				continue
			}
			bar += x.data
		}
		if diff-x.comp-gr-zb[j] > bar && !c.inWindow(cand, s) {
			return zpkPointRefuted
		}
		if v != zpkPointUndetermined || !probe {
			v = zpkPointOpen
		}
	}
	return v
}

// judge classifies every point of pts for cand in double (check), as
// probes (check.probe) when probe; refuted reports a refuting point, at
// which judging stops.
func (c *zpkRowCheck) judge(cand *zpkCandidate, pts []complex128, structured, probe bool) ([]zpkPointVerdict, bool) {
	out := make([]zpkPointVerdict, len(pts))
	if len(pts) == 0 {
		return out, false
	}
	full := boundedResponseKeep(c.br, pts, true)
	defer full.release()
	m, n := c.m, c.n
	zv := make([]complex128, m)
	zb := make([]float64, m)
	e := make([]zpkEntryBounds, m)
	dRaw := c.ref.D.RawMatrix()
	gc := zpkGEPPConstant(n, eps())
	scaleAP := math.Max(1, gc/gammaN(18*n))
	for k, s := range pts {
		finite := true
		for j := range m {
			var ok bool
			zv[j], zb[j], ok = zpkEvalBounded(cand.zeros[j], cand.poles[j], cand.gains[j], s)
			finite = finite && ok
		}
		if !finite {
			continue
		}
		pf := &c.pf
		pivotZero := func() ([]zpkPointVerdict, bool, bool) {
			out[k] = zpkPointUndetermined
			if structured && !zpkSkipDD {
				v, ok := c.ddPoint(cand, s, true, false)
				if v == zpkPointRefuted {
					out[k] = v
					return out, true, true
				}
				if ok {
					out[k] = v
				}
			}
			return nil, false, false
		}
		if !full.ok[k] {
			if r, refuted, stop := pivotZero(); stop {
				return r, refuted
			}
			continue
		}
		f := 1.0
		o := k * m
		build := func(lo, hi []float64) {
			for j := range m {
				dj := dRaw.Data[j]
				e[j] = zpkEntryBounds{
					g:     full.g[o+j] + complex(dj, 0),
					ver:   f * (full.comp[o+j] + scaleAP*(full.ver[o+j]-full.comp[o+j])),
					comp:  f * full.comp[o+j],
					terms: full.terms[o+j] + math.Abs(dj),
				}
				if lo != nil {
					e[j].lo, e[j].hi, e[j].determined = lo[j]+math.Abs(dj), hi[j]+math.Abs(dj), true
					e[j].data, e[j].hasData = f*full.data[o+j], true
				}
			}
		}
		build(nil, nil)
		v := c.zpkJudgeEntries(cand, s, e, zv, zb, probe)
		if v != zpkPointVerified {
			pf.factorFrom(full.ev.factorsAt(k))
			if !(pf.eta < 1) {
				out[k] = zpkPointUndetermined
				continue
			}
			f = 1 / (1 - pf.eta)
			lo, hi := pf.termsBounds(&full.ev.br, full.ev.u[k*n*m:(k+1)*n*m], full.terms[o:o+m], f)
			build(lo, hi)
			v = c.zpkJudgeEntries(cand, s, e, zv, zb, probe)
			if v == zpkPointOpen && !full.sharp[k] {
				full.sharpenAt(k, true)
				lo1, hi1 := pf.refinedTermsBounds(full.ev, s, full.ev.u[k*n*m:(k+1)*n*m], full.terms[o:o+m], f)
				for j := range m {
					lo[j], hi[j] = math.Max(lo[j], lo1[j]), math.Min(hi[j], hi1[j])
				}
				build(lo, hi)
				v = c.zpkJudgeEntries(cand, s, e, zv, zb, probe)
			}
		}
		out[k] = v
		if v == zpkPointRefuted {
			return out, true
		}
	}
	return out, false
}

// zpkGEPPConstant is the constant γ_{3n+20}, at unit roundoff u, of the
// backward error of complex GEPP and the two triangular solves as
// cgeppFactor and cgeppSolve form them: (M + ΔM)x̂ = b with |ΔM| ≤
// γ·Pᵀ|L_f||U_f|. Following Higham (Accuracy and Stability, Thms 9.3 and
// 9.4) with complex arithmetic: a complex sum errs by u componentwise, a
// product by √2·γ₂ ≤ γ₃ relative (Lemma 3.5), and crecip, the reciprocal
// the multipliers and the back substitution use, by γ₄. An entry of U is
// formed by at most n − 1 updates of a product and a difference, γ_{n+2};
// a multiplier adds its reciprocal and product, γ₇, so LU has γ_{n+9};
// the forward solve with unit L has γ_{n+2}, the back solve γ_{n+9}; and
// (L + ΔL)(U + ΔU) = M + ΔM_LU + ΔL·U + L·ΔU + ΔL·ΔU gives γ_{3n+20}.
func zpkGEPPConstant(n int, u float64) float64 {
	k := float64(3*n+20) * u
	return k / (1 - k)
}

// zpkPointFactors are the GEPP factors PM̂ = L_fU_f of M̂ = sI − Â at one
// point (Â the balanced A of boundedResponse), W = U_f⁻¹L_f⁻¹ = M̂⁻¹Pᵀ
// computed, and η = γ·‖|W|‖_∞·‖|L_f||U_f|‖_∞, γ zpkGEPPConstant: where
// η < 1, M = M̂ with the factorization's backward error ΔM, |ΔM| ≤
// γ·Pᵀ|L_f||U_f|, has |M⁻¹| ≤ |W|P/(1 − η) to first order in W's own
// rounding, so every bound formed with the computed inverse — comp, the
// a-priori term of ver and the terms bounds — carries 1/(1 − η), and only
// there is the refined Û bounded. They are formed only at the points the
// plain bounds of boundedResponse, first order as documented there, leave
// unverified.
type zpkPointFactors struct {
	n            int
	x, w         []complex128
	piv          []int
	absLU        []float64
	v1, v2, v3   []float64
	eta          float64
	uh, ul       []float64
	absU, au, rb []float64
	r            []complex128
}

// factor forms the factors, W and η at s; false at an exactly zero pivot.
func (pf *zpkPointFactors) factor(br *balancedRealization, s complex128) bool {
	n := br.n
	pf.reset(n)
	for i, a := range br.a {
		pf.x[i] = complex(-a, 0)
	}
	for i := range n {
		pf.x[i*n+i] += s
	}
	if !cgeppFactor(pf.x, n, pf.piv) {
		return false
	}
	pf.inverse()
	return true
}

// factorFrom forms W and η from the GEPP factors lu and pivots piv of a
// point (responseEvaluator.factorsAt), as factor would form them.
func (pf *zpkPointFactors) factorFrom(lu []complex128, piv []int) {
	pf.reset(len(piv))
	copy(pf.x, lu)
	copy(pf.piv, piv)
	pf.inverse()
}

func (pf *zpkPointFactors) reset(n int) {
	pf.n = n
	pf.x, pf.w = zeroed(pf.x, n*n), zeroed(pf.w, n*n)
	pf.piv, pf.absLU = zeroed(pf.piv, n), zeroed(pf.absLU, n*n)
	pf.v1, pf.v2, pf.v3 = zeroed(pf.v1, n), zeroed(pf.v2, n), zeroed(pf.v3, n)
}

// inverse forms W and η from the factors in pf.x.
func (pf *zpkPointFactors) inverse() {
	n := pf.n
	x, w := pf.x, pf.w
	for col := range n {
		for i := col; i < n; i++ {
			v := complex(0, 0)
			if i == col {
				v = 1
			}
			for l := col; l < i; l++ {
				v -= x[i*n+l] * w[l*n+col]
			}
			w[i*n+col] = v
		}
		for i := n - 1; i >= 0; i-- {
			v := w[i*n+col]
			for l := i + 1; l < n; l++ {
				v -= x[i*n+l] * w[l*n+col]
			}
			w[i*n+col] = v / x[i*n+i]
		}
	}
	nw, nlu := 0.0, 0.0
	for i := range n {
		rw, rlu := 0.0, 0.0
		for j := range n {
			rw += cabs(w[i*n+j])
			t := 0.0
			for l := 0; l <= min(i, j); l++ {
				li := 1.0
				if l != i {
					li = cabs(x[i*n+l])
				}
				t += li * cabs(x[l*n+j])
			}
			pf.absLU[i*n+j] = t
			rlu += t
		}
		nw, nlu = math.Max(nw, rw), math.Max(nlu, rlu)
	}
	pf.eta = zpkGEPPConstant(n, eps()) * nw * nlu
	if math.IsNaN(pf.eta) {
		pf.eta = math.Inf(1)
	}
}

// inverseTerms returns Σ_l |ĉ_l|·(|W|v)_l for the single-output br.
func (pf *zpkPointFactors) inverseTerms(br *balancedRealization, v []float64) float64 {
	n := pf.n
	t := 0.0
	for l := range n {
		wl := 0.0
		for q := range n {
			wl += cabs(pf.w[l*n+q]) * v[q]
		}
		t += math.Abs(br.c[l]) * wl
	}
	return t
}

// termsBounds returns, per input j, lower and upper bounds T̂_j ∓ δ_j on the
// exact terms T_j = Σ_l |C_l||U_lj| for the unrefined GEPP solution Û (u)
// with computed terms T̂ (terms): δ = f·γ·|Ĉ||W|(|L_f||U_f||Û|) + γ_{n+3}·T̂,
// γ zpkGEPPConstant, f = 1/(1 − η). The backward error gives |U − Û| ≤
// |M⁻¹||ΔM||Û| ≤ f·γ·|W||L_f||U_f||Û|, |M⁻¹|Pᵀ = |W| to first order; the
// second term bounds the rounding of forming T̂ from Û: n products and sums
// and the complex moduli.
func (pf *zpkPointFactors) termsBounds(br *balancedRealization, u []complex128, terms []float64, f float64) (lo, hi []float64) {
	n, m := pf.n, br.m
	lo, hi = make([]float64, m), make([]float64, m)
	g, gf := zpkGEPPConstant(n, eps()), gammaN(n+3)
	for j := range m {
		for i := range n {
			pf.v1[i] = 0
			for l := range n {
				pf.v1[i] += pf.absLU[i*n+l] * cabs(u[l*m+j])
			}
		}
		d := f*g*pf.inverseTerms(br, pf.v1) + gf*terms[j]
		lo[j], hi[j] = terms[j]-d, terms[j]+d
	}
	return lo, hi
}

// refinedTermsBounds is termsBounds for the refined û of sharpen: U − û =
// M⁻¹r exactly, r the residual of û, bounded componentwise by the
// compensated R of ev.residual, so δ = f·|Ĉ||W|(P·R) + γ_{n+3}·T̂.
func (pf *zpkPointFactors) refinedTermsBounds(ev *responseEvaluator, s complex128, u []complex128, terms []float64, f float64) (lo, hi []float64) {
	n, m := pf.n, ev.br.m
	nm := n * m
	pf.uh, pf.ul = zeroed(pf.uh, 2*nm), zeroed(pf.ul, 2*nm)
	pf.absU, pf.au, pf.rb = zeroed(pf.absU, nm), zeroed(pf.au, nm), zeroed(pf.rb, nm)
	pf.r = zeroed(pf.r, nm)
	if ev.scratch == nil {
		ev.prepareSharpen()
	}
	ev.residual(s, u, pf.uh, pf.ul, pf.absU, pf.au, pf.r, pf.rb, m)
	lo, hi = make([]float64, m), make([]float64, m)
	gf := gammaN(n + 3)
	for j := range m {
		for i := range n {
			pf.v1[i] = pf.rb[i*m+j]
		}
		for k := range n {
			if p := pf.piv[k]; p != k {
				pf.v1[k], pf.v1[p] = pf.v1[p], pf.v1[k]
			}
		}
		d := f*pf.inverseTerms(&ev.br, pf.v1) + gf*terms[j]
		lo[j], hi[j] = terms[j]-d, terms[j]+d
	}
	return lo, hi
}

// ddPoint judges cand at s in double-double: GEPP of sI − Â in complex
// double-double with the bounds of judge at unit roundoff ddOpErr, the
// documented error of one double-double operation (zpkDDResponse). ok is
// false where the double-double factorization fails to bound the point
// (η ≥ 1); a point where it pivots exactly zero, an exact pole of the
// stored matrices, is conceded. At a structured point double-double leaves
// open or undetermined with a verification bound above tol·max(scale,
// T̂ − δ_T), as beside a multi-fold zero, the response is evaluated exactly
// (zpkExactResponse) and judged by that; above its cap the point stays as
// double-double left it.
func (c *zpkRowCheck) ddPoint(cand *zpkCandidate, s complex128, structured, probe bool) (zpkPointVerdict, bool) {
	m := c.m
	c.zv, c.zb = zeroed(c.zv, m), zeroed(c.zb, m)
	zv, zb := c.zv, c.zb
	for j := range m {
		var ok bool
		zv[j], zb[j], ok = zpkEvalBounded(cand.zeros[j], cand.poles[j], cand.gains[j], s)
		if !ok {
			return zpkPointOpen, false
		}
	}
	key := zpkPointKey(s)
	r, seen := c.ddMemo[key]
	if !seen {
		r.e, r.zero, r.ok = zpkDDResponseWork(&c.br, s, &c.ddw)
		if r.ok {
			c.addD(r.e)
			c.ddData(r.e)
		}
		if c.ddMemo == nil {
			c.ddMemo = map[[2]uint64]zpkResponseMemo{}
		}
		c.ddMemo[key] = r
	}
	e := r.e
	if r.zero {
		return zpkPointConceded, true
	}
	if !r.ok {
		return zpkPointOpen, false
	}
	v := c.zpkJudgeEntries(cand, s, e, zv, zb, probe)
	if !structured || (v != zpkPointOpen && v != zpkPointUndetermined) || !c.unresolved(e, zv) {
		return v, true
	}
	if zpkExactHook != nil {
		zpkExactHook()
	}
	x, seen := c.exMemo[key]
	if !seen {
		x.e, x.zero, x.ok = zpkExactResponse(c.ref, s)
		if x.ok {
			c.addD(x.e)
		}
		if c.exMemo == nil {
			c.exMemo = map[[2]uint64]zpkResponseMemo{}
		}
		c.exMemo[key] = x
	}
	if x.zero {
		return zpkPointConceded, true
	}
	if !x.ok {
		if zpkExactCapHook != nil {
			zpkExactCapHook()
		}
		return v, true
	}
	return c.zpkJudgeEntries(cand, s, x.e, zv, zb, probe), true
}

// ddData sets the data bound of the double-double entries e at the point
// c.ddw was last solved at (zpkDDResponseWork): ε·(|L̂||Â||X̂| + |Ĉ||X̂| +
// |L̂||B̂|)/(1 − η), X̂ = M̂⁻¹B̂ and L̂ = ĈM̂⁻¹ from the double-double solve
// and inverse, the first-order change of the response under a
// componentwise ε-rounding of A, B and C, invariant under the balancing.
// η is the larger of the factorization's and η_d = ε·‖|M⁻¹||A|‖_∞ of the
// stored A, M = sI − A: the bound the refutation must not fall below carries
// 1/(1 − η_d), and the factorization's η of double-double is too small to
// cover it. None is set where η ≥ 1.
func (c *zpkRowCheck) ddData(e []zpkEntryBounds) {
	w, br := &c.ddw, &c.br
	n, m := br.n, br.m
	nInv, nLU := 0.0, 0.0
	for i := range n {
		ri, rl := 0.0, 0.0
		for j := range n {
			ri += w.inv[i*n+j].abs()
			rl += w.absLU[i*n+j]
		}
		nInv, nLU = math.Max(nInv, ri), math.Max(nLU, rl)
	}
	eta := math.Max(zpkGEPPConstant(n, ddOpErr)*nInv*nLU, c.ddEtaD())
	if !(eta < 1) {
		return
	}
	v := zeroed(w.v, n)
	f := eps() / (1 - eta)
	for l := range n {
		var acc ddComplex
		for i := range n {
			acc = acc.add(ddComplex{re: dd{br.c[i], 0}}.mul(w.inv[i*n+l]))
		}
		v[l] = acc.abs()
	}
	for j := range e {
		d := 0.0
		for l := range n {
			ax := math.Abs(br.b[l*m+j])
			for q := range n {
				ax += math.Abs(br.a[l*n+q]) * w.x[q*m+j].abs()
			}
			// f inside the sum: v and |c| can exceed MaxFloat64/ε while δ does not.
			d += (f*v[l])*ax + (f*math.Abs(br.c[l]))*w.x[l*m+j].abs()
		}
		if isFinite(d) {
			e[j].data, e[j].hasData = d, true
		}
	}
}

// ddEtaD returns η_d = ε·‖|M̂⁻¹||Â|‖_∞ in the frame of the solve, M̂ =
// D⁻¹(sI − A)D the balanced matrix whose double-double inverse c.ddw holds
// at the point it was last solved at. The roundings of a row are the same
// set in every frame an exact power-of-two diagonal similarity reaches, and
// in each such frame ε·max_i (|R||A|x)_i/x_i bounds the Perron root of
// ε|R||A|; the balanced frame is the one the tier solves in (R3.9).
func (c *zpkRowCheck) ddEtaD() float64 {
	w, br := &c.ddw, &c.br
	n := br.n
	v := zeroed(w.v, n)
	for l := range n {
		for q := range n {
			v[l] += math.Abs(br.a[l*n+q])
		}
	}
	etaD := 0.0
	for i := range n {
		x := 0.0
		for l := range n {
			x += w.inv[i*n+l].abs() * v[l]
		}
		etaD = math.Max(etaD, x)
	}
	return eps() * etaD
}

// addD adds the feedthrough D of ref to the entry bounds e.
func (c *zpkRowCheck) addD(e []zpkEntryBounds) {
	dRaw := c.ref.D.RawMatrix()
	for j := range e {
		dj := dRaw.Data[j]
		e[j].g += complex(dj, 0)
		e[j].lo += math.Abs(dj)
		e[j].hi += math.Abs(dj)
		e[j].terms += math.Abs(dj)
	}
}

// unresolved reports whether some entry's verification bound exceeds
// tol·max(scale, lo), so that no candidate verifies against it.
func (c *zpkRowCheck) unresolved(e []zpkEntryBounds, zv []complex128) bool {
	scale := 0.0
	for j := range e {
		scale = math.Max(scale, math.Max(cmplx.Abs(e[j].g), cmplx.Abs(zv[j])))
	}
	for _, x := range e {
		if x.ver > c.tol*math.Max(scale, x.lo) {
			return true
		}
	}
	return false
}

// zpkDDHook is a test-only seam, nil outside tests: it is called at every
// double-double judgement check makes after the fill, rowLevel false for
// the undetermined structured points, true for the row-level stage.
var zpkDDHook func(rowLevel bool)

// zpkExactHook is a test-only seam, nil outside tests: it is called at
// every exact evaluation (zpkExactResponse).
var zpkExactHook func()

// zpkExactCapHook is a test-only seam, nil outside tests: it is called at
// every structured point zpkExactResponse declines for its cap.
var zpkExactCapHook func()

// zpkExactCapBits caps the size of the rationals zpkExactResponse forms.
const zpkExactCapBits = 1 << 15

// zpkExactResponse evaluates the strictly proper single-output response
// C(sI − A)⁻¹B of the stored data at the floating-point s exactly, by
// Gaussian elimination in complex rationals, and returns it rounded with
// its bounds: ver = comp = 2ε|Ĝ| plus two units of the smallest subnormal
// (the rounding of each part), and the terms T̂ = Σ|c_l||X_l| formed in
// double from X rounded, within γ_{n+5}·T̂ of the exact ones. zero reports
// an exactly singular sI − A, s an exact eigenvalue; ok is false when an
// entry's numerator or denominator exceeds zpkExactCapBits bits (the cap)
// or a value is not finite in double.
func zpkExactResponse(ref *System, s complex128) (e []zpkEntryBounds, zero, ok bool) {
	n, m, _ := ref.Dims()
	x, _, zero, ok := exactSolveAt(ref.A, ref.B, s)
	if !ok {
		return nil, zero, false
	}
	cRaw := ref.C.RawMatrix()
	e = make([]zpkEntryBounds, m)
	for j := range m {
		g := ratC{new(big.Rat), new(big.Rat)}
		t := 0.0
		for l := range n {
			c := cRaw.Data[l]
			if c == 0 {
				continue
			}
			d := x[l*m+j].mulReal(c)
			g.re.Add(g.re, d.re)
			g.im.Add(g.im, d.im)
			xr, _ := x[l*m+j].re.Float64()
			xi, _ := x[l*m+j].im.Float64()
			t += math.Abs(c) * cabs(complex(xr, xi))
		}
		gr, _ := g.re.Float64()
		gi, _ := g.im.Float64()
		gv := complex(gr, gi)
		if cmplx.IsNaN(gv) || cmplx.IsInf(gv) || math.IsInf(t, 0) || math.IsNaN(t) {
			return nil, false, false
		}
		vb := 2*eps()*cmplx.Abs(gv) + 2*math.SmallestNonzeroFloat64
		dT := gammaN(n+5)*t + float64(n)*math.SmallestNonzeroFloat64
		e[j] = zpkEntryBounds{g: gv, ver: vb, comp: vb, lo: t - dT, hi: t + dT, determined: true, terms: t}
	}
	return e, false, true
}

// ratC is a complex rational.
type ratC struct{ re, im *big.Rat }

func newRatC(re, im float64) ratC {
	return ratC{new(big.Rat).SetFloat64(re), new(big.Rat).SetFloat64(im)}
}

func (x ratC) mul(y ratC) ratC {
	var t big.Rat
	re := new(big.Rat).Mul(x.re, y.re)
	re.Sub(re, t.Mul(x.im, y.im))
	im := new(big.Rat).Mul(x.re, y.im)
	im.Add(im, t.Mul(x.im, y.re))
	return ratC{re, im}
}

func (x ratC) mulReal(c float64) ratC {
	r := new(big.Rat).SetFloat64(c)
	return ratC{new(big.Rat).Mul(x.re, r), new(big.Rat).Mul(x.im, r)}
}

func (x ratC) inv() ratC {
	var t big.Rat
	d := new(big.Rat).Mul(x.re, x.re)
	d.Add(d, t.Mul(x.im, x.im))
	return ratC{new(big.Rat).Quo(x.re, d), new(big.Rat).Quo(new(big.Rat).Neg(x.im), d)}
}

func (x ratC) isZero() bool { return x.re.Sign() == 0 && x.im.Sign() == 0 }

func (x ratC) complex128() complex128 {
	re, _ := x.re.Float64()
	im, _ := x.im.Float64()
	return complex(re, im)
}

// exactSolveAt returns X = (sI − A)⁻¹B and χ = det(sI − A) of the stored
// data at the floating-point s exactly, by Gaussian elimination in complex
// rationals. zero reports an exactly singular sI − A, s an exact
// eigenvalue; ok is false then or when a numerator or denominator exceeds
// zpkExactCapBits bits.
func exactSolveAt(A, B *mat.Dense, s complex128) (x []ratC, chi ratC, zero, ok bool) {
	return exactSolveAtSpend(A, B, s, nil)
}

// ratCWords is the size of x in 64-bit words, numerators and denominators.
func ratCWords(x ratC) int64 {
	return int64(x.re.Num().BitLen()+x.re.Denom().BitLen()+x.im.Num().BitLen()+x.im.Denom().BitLen())/64 + 1
}

// ratSubCost is the work charged for v − f·a with operands of wf, wa and
// wv words: the product, the quadratic gcd that normalizes the result and
// a fixed cost per rational operation.
func ratSubCost(wf, wa, wv int64) int64 {
	w := wf + wa + wv
	return wf*wa + w*w + 40
}

// exactSolveAtSpend is exactSolveAt charging spend, when non-nil,
// ratSubCost for every update of the elimination and the back
// substitution, and stopping (ok false) once spend refuses.
func exactSolveAtSpend(A, B *mat.Dense, s complex128, spend func(int64) bool) (x []ratC, chi ratC, zero, ok bool) {
	n, m := B.Dims()
	big1 := func(x *big.Rat) bool {
		return x.Num().BitLen() > zpkExactCapBits || x.Denom().BitLen() > zpkExactCapBits
	}
	aRaw, bRaw := A.RawMatrix(), B.RawMatrix()
	w := n + m
	a := make([]ratC, n*w)
	for i := range n {
		for j := range n {
			v := -aRaw.Data[i*aRaw.Stride+j]
			if i == j {
				a[i*w+j] = ratC{new(big.Rat).SetFloat64(v), new(big.Rat).SetFloat64(imag(s))}
				a[i*w+j].re.Add(a[i*w+j].re, new(big.Rat).SetFloat64(real(s)))
			} else {
				a[i*w+j] = newRatC(v, 0)
			}
		}
		for j := range m {
			a[i*w+n+j] = newRatC(bRaw.Data[i*bRaw.Stride+j], 0)
		}
	}
	chi = newRatC(1, 0)
	for k := range n {
		p := -1
		for i := k; i < n; i++ {
			if !a[i*w+k].isZero() {
				p = i
				break
			}
		}
		if p < 0 {
			return nil, ratC{}, true, false
		}
		if p != k {
			for j := range w {
				a[k*w+j], a[p*w+j] = a[p*w+j], a[k*w+j]
			}
			chi = ratC{new(big.Rat).Neg(chi.re), new(big.Rat).Neg(chi.im)}
		}
		if spend != nil {
			wp := ratCWords(a[k*w+k])
			if !spend(ratSubCost(ratCWords(chi), wp, 0) + ratSubCost(wp, wp, 0)) {
				return nil, ratC{}, false, false
			}
		}
		chi = chi.mul(a[k*w+k])
		ip := a[k*w+k].inv()
		for i := k + 1; i < n; i++ {
			if a[i*w+k].isZero() {
				continue
			}
			if spend != nil && !spend(ratSubCost(ratCWords(a[i*w+k]), ratCWords(ip), 0)) {
				return nil, ratC{}, false, false
			}
			f := a[i*w+k].mul(ip)
			if spend != nil {
				fw, u := ratCWords(f), int64(0)
				for j := k + 1; j < w; j++ {
					if !a[k*w+j].isZero() {
						u += ratSubCost(fw, ratCWords(a[k*w+j]), ratCWords(a[i*w+j]))
					}
				}
				if !spend(u) {
					return nil, ratC{}, false, false
				}
			}
			for j := k + 1; j < w; j++ {
				if a[k*w+j].isZero() {
					continue
				}
				d := f.mul(a[k*w+j])
				a[i*w+j].re.Sub(a[i*w+j].re, d.re)
				a[i*w+j].im.Sub(a[i*w+j].im, d.im)
				if big1(a[i*w+j].re) || big1(a[i*w+j].im) {
					return nil, ratC{}, false, false
				}
			}
		}
	}
	x = make([]ratC, n*m)
	for j := range m {
		for i := n - 1; i >= 0; i-- {
			v := ratC{new(big.Rat).Set(a[i*w+n+j].re), new(big.Rat).Set(a[i*w+n+j].im)}
			for l := i + 1; l < n; l++ {
				if a[i*w+l].isZero() || x[l*m+j].isZero() {
					continue
				}
				if spend != nil && !spend(ratSubCost(ratCWords(a[i*w+l]), ratCWords(x[l*m+j]), ratCWords(v))) {
					return nil, ratC{}, false, false
				}
				d := a[i*w+l].mul(x[l*m+j])
				v.re.Sub(v.re, d.re)
				v.im.Sub(v.im, d.im)
			}
			if spend != nil {
				wp := ratCWords(a[i*w+i])
				if !spend(ratSubCost(wp, wp, 0) + ratSubCost(ratCWords(v), wp, 0)) {
					return nil, ratC{}, false, false
				}
			}
			x[i*m+j] = v.mul(a[i*w+i].inv())
			if big1(x[i*m+j].re) || big1(x[i*m+j].im) {
				return nil, ratC{}, false, false
			}
		}
	}
	return x, chi, false, true
}

// zpkDDResponse evaluates the strictly proper single-output response
// ĉ(sI − Â)⁻¹B̂ of br at s by complex double-double GEPP, per input the
// rounded response with bounds: with u = ddOpErr, γ = zpkGEPPConstant(n,
// u), the inverse M̂⁻¹ formed in double-double, η = γ·‖|M̂⁻¹|‖_∞·
// ‖|L_f||U_f|‖_∞ and f = 1/(1 − η), δ_U = f·γ·|M̂⁻¹|Pᵀ(|L_f||U_f||Û|) bounds
// |U − Û|, so ver = comp = |ĉ|δ_U + γ_{n+3}(u)·|ĉ||Û| + 2ε|Ĝ| (the product
// in double-double, then the rounding to double) and the terms T̂ = Σ|ĉ||Û|,
// formed in double from Û rounded, lie within |ĉ|δ_U + γ_{n+5}(ε)·T̂ of
// the exact ones. zero reports an exactly zero pivot; ok is false when
// η ≥ 1 or a value is not finite.
func zpkDDResponse(br *balancedRealization, s complex128) (e []zpkEntryBounds, zero, ok bool) {
	return zpkDDResponseWork(br, s, &zpkDDWork{})
}

// zpkDDResponseWork is zpkDDResponse with the buffers of w.
func zpkDDResponseWork(br *balancedRealization, s complex128, w *zpkDDWork) (e []zpkEntryBounds, zero, ok bool) {
	n, m := br.n, br.m
	if zero, ok := zpkDDSolve(br, s, w); !ok {
		return nil, zero, false
	}
	if !zpkDDBound(n, m, w) {
		return nil, false, false
	}
	e = make([]zpkEntryBounds, m)
	for j := range m {
		if e[j], ok = zpkDDEntryBounds(br.c, w, n, m, j); !ok {
			return nil, false, false
		}
	}
	return e, false, true
}

// zpkDDSolve is zpkDDResponse's solve stage: the double-double LU of
// sI − Â with partial pivoting and X̂ = (sI − Â)⁻¹B̂, left in w for
// zpkDDEntry and zpkDDBound. zero reports an exactly zero pivot.
func zpkDDSolve(br *balancedRealization, s complex128, w *zpkDDWork) (zero, ok bool) {
	n, m := br.n, br.m
	w.a, w.x = zeroed(w.a, n*n), zeroed(w.x, n*m)
	w.perm = zeroed(w.perm, n)
	a := w.a
	for i := range n {
		for j := range n {
			if i == j {
				re, lo := twoSum(real(s), -br.a[i*n+j])
				a[i*n+j] = ddComplex{re: quickTwoSum(re, lo), im: dd{imag(s), 0}}
			} else {
				a[i*n+j] = ddComplex{re: dd{-br.a[i*n+j], 0}}
			}
		}
	}
	perm := w.perm
	for k := range n {
		p, best := k, a[k*n+k].abs1()
		for i := k + 1; i < n; i++ {
			if v := a[i*n+k].abs1(); v > best {
				p, best = i, v
			}
		}
		if best == 0 {
			return true, false
		}
		if math.IsNaN(best) || math.IsInf(best, 0) {
			return false, false
		}
		perm[k] = p
		if p != k {
			for j := range n {
				a[k*n+j], a[p*n+j] = a[p*n+j], a[k*n+j]
			}
		}
		for i := k + 1; i < n; i++ {
			if a[i*n+k].abs1() == 0 {
				continue
			}
			f := a[i*n+k].div(a[k*n+k])
			a[i*n+k] = f
			for j := k + 1; j < n; j++ {
				a[i*n+j] = a[i*n+j].sub(f.mul(a[k*n+j]))
			}
		}
	}
	x := w.x
	for i := range n {
		for j := range m {
			x[i*m+j] = ddComplex{re: dd{br.b[i*m+j], 0}}
		}
	}
	ddLUSolve(a, perm, x, n, m)
	return false, true
}

// zpkDDEntry is the response Ĝ of output row c to input j from the solve
// stage and its terms T̂ = Σ|c||X̂|, formed as zpkDDEntryBounds forms them.
func zpkDDEntry(c []float64, w *zpkDDWork, n, m, j int) (complex128, float64) {
	x := w.x
	var gs ddComplex
	t := 0.0
	for l := range n {
		gs = gs.add(ddComplex{re: dd{c[l], 0}}.mul(x[l*m+j]))
		t += math.Abs(c[l]) * cabs(x[l*m+j].complex128())
	}
	return gs.complex128(), t
}

// zpkDDBound is zpkDDResponse's bound stage, continuing from zpkDDSolve's
// w: the inverse M̂⁻¹, |L_f||U_f| and η, and per input j the bound δ_U on
// |U − Û| in w.du; false when η ≥ 1.
func zpkDDBound(n, m int, w *zpkDDWork) bool {
	w.inv, w.absLU = zeroed(w.inv, n*n), zeroed(w.absLU, n*n)
	w.v, w.du = zeroed(w.v, n), zeroed(w.du, n*m)
	a, perm, x := w.a, w.perm, w.x
	inv := w.inv
	for i := range n {
		inv[i*n+i] = ddComplex{re: dd{1, 0}}
	}
	ddLUSolve(a, perm, inv, n, n)
	g := zpkGEPPConstant(n, ddOpErr)
	nInv, nLU := 0.0, 0.0
	absLU := w.absLU
	for i := range n {
		ri, rl := 0.0, 0.0
		for j := range n {
			ri += inv[i*n+j].abs()
			t := 0.0
			for l := 0; l <= min(i, j); l++ {
				li := 1.0
				if l != i {
					li = a[i*n+l].abs()
				}
				t += li * a[l*n+j].abs()
			}
			absLU[i*n+j] = t
			rl += t
		}
		nInv, nLU = math.Max(nInv, ri), math.Max(nLU, rl)
	}
	eta := g * nInv * nLU
	if !(eta < 1) {
		return false
	}
	f := 1 / (1 - eta)
	v := w.v
	for j := range m {
		for i := range n {
			v[i] = 0
			for l := range n {
				v[i] += absLU[i*n+l] * x[l*m+j].abs()
			}
		}
		for k := n - 1; k >= 0; k-- {
			if p := perm[k]; p != k {
				v[k], v[p] = v[p], v[k]
			}
		}
		for l := range n {
			wl := 0.0
			for q := range n {
				wl += inv[l*n+q].abs() * v[q]
			}
			w.du[l*m+j] = f * g * wl
		}
	}
	return true
}

// zpkDDEntryBounds is the response of output row c to input j with
// zpkDDResponse's bounds, from both stages; false when it is not finite.
func zpkDDEntryBounds(c []float64, w *zpkDDWork, n, m, j int) (zpkEntryBounds, bool) {
	x := w.x
	var gs ddComplex
	cu, du, t := 0.0, 0.0, 0.0
	for l := range n {
		cl := math.Abs(c[l])
		gs = gs.add(ddComplex{re: dd{c[l], 0}}.mul(x[l*m+j]))
		cu += cl * x[l*m+j].abs()
		du += cl * w.du[l*m+j]
		t += cl * cabs(x[l*m+j].complex128())
	}
	gv := gs.complex128()
	if cmplx.IsNaN(gv) || cmplx.IsInf(gv) || math.IsInf(du, 0) || math.IsNaN(du) {
		return zpkEntryBounds{}, false
	}
	vb := du + gammaDD(n+3)*cu + 2*eps()*cmplx.Abs(gv)
	dT := du + gammaN(n+5)*t
	return zpkEntryBounds{g: gv, ver: vb, comp: vb, lo: t - dT, hi: t + dT, determined: true, terms: t}, true
}

// zpkDDWork holds the buffers zpkDDResponse reuses across points.
type zpkDDWork struct {
	a, inv, x    []ddComplex
	perm         []int
	absLU, v, du []float64
}

// gammaDD is γ_k at the double-double unit ddOpErr.
func gammaDD(k int) float64 {
	ku := float64(k) * ddOpErr
	return ku / (1 - ku)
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

// zpkSharedPoleWindows is sharedPoleWindows for poles, the per-channel poles
// of a candidate row, exact data
// with no rounding bound or resolution of their own: a pole of z shares a
// model pole λ_G within β_G + ρ_G of it, and its window, the disk of
// radius β_G/tol capped at the distance to the nearest other model pole,
// exists when every pole it shares is determined to tol or is a
// rounding-level zero. A window's radius is at most R = max β_G/tol, so a
// pole farther than R from the axis (|Re|, or ||z| − 1| discrete, with 4ε
// for the rounding of an axis point of the unit circle) owns none that
// holds an axis point, and is skipped before shares.
func zpkSharedPoleWindows(mp modelPoles, poles [][]complex128, tol float64, discrete bool, shares func(lr complex128, k int, r float64) bool) poleWindows {
	var w poleWindows
	var seen []complex128
	reach := 0.0
	for _, b := range mp.beta {
		reach = math.Max(reach, b/tol)
	}
	for _, ps := range poles {
		for _, lr := range ps {
			if slices.Contains(seen, lr) {
				continue
			}
			seen = append(seen, lr)
			if discrete && math.Abs(cmplx.Abs(lr)-1) > reach+4*eps() || !discrete && math.Abs(real(lr)) > reach {
				continue
			}
			shared, ok, rad, lim := false, true, 0.0, math.Inf(1)
			for jj, lg := range mp.evals {
				rj, bG := mp.rho[jj], mp.beta[jj]
				if !shares(lr, jj, bG+rj) {
					continue
				}
				unresolved := cmplx.Abs(lg) <= bG && bG <= rj && cmplx.Abs(lr) <= bG
				if !(bG <= tol*math.Max(cmplx.Abs(lg), rj) || unresolved) {
					ok = false
					break
				}
				shared = true
				rad = math.Max(rad, bG)
				for k, lo := range mp.evals {
					if k != jj {
						lim = math.Min(lim, cmplx.Abs(lr-lo))
					}
				}
			}
			if ok && shared && rad > 0 {
				w.centre = append(w.centre, lr)
				w.radius = append(w.radius, math.Min(rad/tol, lim))
			}
		}
	}
	return w
}

// zpkEvalBounded returns k·Π(s − zᵢ)/Π(s − pᵢ) evaluated in floating
// point, a bound on its error for the given roots and gain, and false where
// s is a pole or the value is not finite. Each factor w = s − r is formed
// with relative error at most u; a pole's reciprocal is w̄/|w|², w first
// scaled by a power of two, with relative error at most γ₃; each complex
// product errs by at most √5·u ≤ γ₃ relative (Brent, Percival and
// Zimmermann; 2u with a fused multiply-add). The gain, every zero factor
// and every pole factor are scaled by an exact power of two into [1/2, 1)
// before they enter a product, and the running product after it, the
// exponents carried, so no operand or product is subnormal and the
// relative bounds hold. A zero factor costs γ₄ and a pole factor γ₇, so
// the computed v satisfies |v − Z| ≤ γ_K·|Z|, K = 4·n_z + 7·n_p, hence
// |v − Z| ≤ γ_K·|v|/(1 − γ_K); two units of the smallest subnormal cover
// the final unscaling.
func zpkEvalBounded(zs, ps []complex128, k float64, s complex128) (complex128, float64, bool) {
	if k == 0 {
		return 0, 0, true
	}
	acc, ex := complex(k, 0), 0
	norm := func() {
		if e, ok := complexExp(acc); ok {
			acc = complex(ldexpNeg(real(acc), e), ldexpNeg(imag(acc), e))
			ex += e
		}
	}
	norm()
	for i := 0; i < len(zs) || i < len(ps); i++ {
		if i < len(zs) {
			w := s - zs[i]
			if e, ok := complexExp(w); ok {
				w = complex(ldexpNeg(real(w), e), ldexpNeg(imag(w), e))
				ex += e
			}
			acc *= w
			norm()
		}
		if i < len(ps) {
			w := s - ps[i]
			e, ok := complexExp(w)
			if !ok {
				return 0, 0, false
			}
			a, b := ldexpNeg(real(w), e), ldexpNeg(imag(w), e)
			q := a*a + b*b
			acc *= complex(a/q, -b/q)
			ex -= e
			norm()
		}
	}
	v := complex(math.Ldexp(real(acc), ex), math.Ldexp(imag(acc), ex))
	if cmplx.IsNaN(v) || cmplx.IsInf(v) {
		return 0, 0, false
	}
	g := gammaN(4*len(zs) + 7*len(ps))
	return v, g*cmplx.Abs(v)/(1-g) + 2*math.SmallestNonzeroFloat64, true
}

// complexExp returns frexpExp(max(|re w|, |im w|)), and false where w is 0
// or has an infinite or NaN part.
func complexExp(w complex128) (int, bool) {
	ea := int(math.Float64bits(real(w)) >> 52 & 0x7ff)
	eb := int(math.Float64bits(imag(w)) >> 52 & 0x7ff)
	if ea == 0x7ff || eb == 0x7ff {
		return 0, false
	}
	if be := max(ea, eb); be != 0 {
		return be - 1022, true
	}
	mx := math.Max(math.Abs(real(w)), math.Abs(imag(w)))
	if mx == 0 {
		return 0, false
	}
	return frexpExp(mx), true
}

// frexpExp is the exponent math.Frexp returns for the finite x > 0.
func frexpExp(x float64) int {
	if be := int(math.Float64bits(x) >> 52 & 0x7ff); be != 0 {
		return be - 1022
	}
	_, e := math.Frexp(x)
	return e
}

// ldexpNeg is math.Ldexp(x, −e): both are the correctly rounded product of
// x and 2^−e, here formed as one multiplication where 2^−e is normal.
func ldexpNeg(x float64, e int) float64 {
	if e == 0 {
		return x
	}
	if e >= -1022 && e <= 1022 {
		return x * math.Float64frombits(uint64(1023-e)<<52)
	}
	return math.Ldexp(x, -e)
}

// descriptorZPKVerified reports whether z, the zero-pole-gain form of tf
// (TransferFunc.ZPK), verifies against the descriptor sys by the
// certificate of descriptorTFVerified with z in place of tf's
// coefficients: z evaluated by zpkEvalBounded at the points of tf's roots,
// which are z's, with tf's windows, verified count and verdict at ∞, z's
// gain and degree excess being tf's.
func descriptorZPKVerified(sys *System, tf *TransferFunc, z *ZPK) bool {
	v, _, _ := descriptorJudgeWhy(sys, tf, zpkRows{z}, newPencilCache())
	return v
}

// A small residual at the grid points does not rule out a maximum
// between them. Bracket the largest near-limit discrepancy and sample
// on either side. Only a point satisfying the ordinary probe rule
// can refute the row.
func (c *zpkRowCheck) probePeak(cand *zpkCandidate, pts []complex128, vs []zpkPointVerdict) (zpkVerdict, []complex128, []zpkPointVerdict) {
	if c.peakRatio <= .5 {
		return zpkVerified, pts, vs
	}
	// Compare the centre and both neighbours with the same arithmetic bounds.
	s0 := c.peakPoint
	c.peakRatio = 0
	centre, ok := c.ddPoint(cand, s0, false, true)
	if ok && centre == zpkPointRefuted {
		return zpkRefuted, append(pts, s0), append(vs, centre)
	}
	if !ok || centre != zpkPointVerified || c.peakRatio <= .5 {
		return zpkVerified, pts, vs
	}
	axis := func(s complex128) float64 {
		if c.discrete {
			return math.Abs(cmplx.Phase(s))
		}
		return math.Abs(imag(s))
	}
	t := axis(c.peakPoint)
	lo, hi := 0., math.Inf(1)
	if c.discrete {
		hi = math.Pi
	}
	for _, s := range pts {
		x := axis(s)
		if x < t {
			lo = math.Max(lo, x)
		} else if x > t {
			hi = math.Min(hi, x)
		}
	}
	if math.IsInf(hi, 1) {
		hi = math.Min(math.MaxFloat64, 10*t)
	}
	mid := func(a, b float64) float64 {
		if a > 0 && a < b/2 {
			return math.Sqrt(a) * math.Sqrt(b)
		}
		return a + (b-a)/2
	}
	for range 7 {
		left, right := mid(lo, t), mid(t, hi)
		for _, x := range [...]float64{left, right} {
			if !(lo < x && x < hi) || x == t {
				continue
			}
			s := complex(0, x)
			if c.discrete {
				s = cmplx.Rect(1, x)
			}
			if drop, ok := c.dropped(s); drop || !ok || c.inWindow(cand, s) {
				continue
			}
			v, ok := c.ddPoint(cand, s, false, true)
			if !ok {
				continue
			}
			pts, vs = append(pts, s), append(vs, v)
			if v == zpkPointRefuted {
				return zpkRefuted, pts, vs
			}
		}
		u := axis(c.peakPoint)
		switch {
		case u < t:
			hi = t
		case u > t:
			lo = t
		default:
			lo, hi = left, right
		}
		t = u
	}
	return zpkVerified, pts, vs
}
