package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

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

// stiffLFTExplicitWithin is stiffLFTExplicit returning the error of a
// split of G not certified within limit (stiffSplit.within), for C2D. A
// non-nil rec records the map of the descriptor state into the state of
// the result (c2dCoords.setSchurParts).
func stiffLFTExplicitWithin(sys *System, limit float64, rec *c2dCoords) (*System, bool, error) {
	sp, ok, err := newStiffLFTSplitRiders(sys, nil, limit, rec.riders(sys))
	if !ok && sp != nil && sp.refused != nil {
		return nil, false, bandSplitRefused{sp.refused}
	}
	if !ok || err != nil {
		return nil, ok, err
	}
	out, _, ok := sp.explicit()
	if ok && rec != nil {
		rec.setSchurParts(stiffSplit{parts: sp.pre, riders: sp.riders}, sp.zs)
	}
	return out, ok, nil
}

// bandSplitRefused is the error of a split of G refused in the band
// (stiffLFTSplit.band): C2D takes the LU fold, always unverified.
type bandSplitRefused struct{ err error }

func (e bandSplitRefused) Error() string { return e.err.Error() }

func (e bandSplitRefused) Unwrap() error { return e.err }

func activeDelayFeedback(sys *System) bool {
	lft := sys.LFT
	return lft != nil && !allZeroDense(lft.B2) && !allZeroDense(lft.C2)
}

// A feedback delay can amplify hold error even with a well-resolved
// slow subsystem. Use the chain of the certified split when it fits.
func stiffLFTChain(sys *System) bool {
	if activeDelayFeedback(sys) {
		return true
	}
	stiff, cond := stiffLFTFold(sys)
	return stiff && cond < foldAccurateECond
}

// stiffLFTSampled selects the fallback for a grid with no budget
// for the exact chain of the parts. For a common delay above the
// band, the LU fold wins when cond(E)·ε ≤ dt·ρ. With unequal delays
// both routes use a hold and the parts are kept.
func stiffLFTSampled(sys *System, x0 *mat.VecDense, dt float64) (*System, *mat.VecDense, bool) {
	out, xt, ok, _, err := stiffLFTSampledWithin(sys, x0, dt, 0)
	return out, xt, ok && err == nil
}

// A feedback delay can amplify the O(dt) hold error far beyond dt·ρ.
// Prefer the chain of the certified split on a grid that can fit it.
func stiffLFTSampledWithin(sys *System, x0 *mat.VecDense, dt float64, steps int) (*System, *mat.VecDense, bool, foldVerdict, error) {
	sp, ok, err := newStiffLFTSplitCore(sys, x0, 1, nil, true)
	if !ok || err != nil {
		return nil, nil, false, sp.foldVerdict(false), err
	}
	_, m, _ := sys.Dims()
	chain := steps > 0 && activeDelayFeedback(sys) && delayChainWithinBudget(sys, dt, steps, m, delayShiftCount(sys))
	if !sp.band() && !chain && sp.foldAccurate(dt) {
		return nil, nil, false, sp.foldVerdict(true), nil
	}
	out, xt, ok, v := sp.sampledParts()
	return out, xt, ok, v, nil
}

// stiffLFTSampledAuto is stiffLFTSampled for a response sampled at the
// spacing dtOf(out) of the automatic grid of the returned model out (Step,
// Initial), so the parts are assembled before the gate decides. The fold
// also needs chainFits on its automatic grid (delayChainWithinBudget).
// When the full chain already exceeds the work budget at its initial
// order, keep the parts. A split of G that is not certified returns its
// error; with ok false, fold is the verdict on the LU fold's response.
func stiffLFTSampledAuto(sys *System, x0 *mat.VecDense, dtOf func(out *System) float64, chainFits func() bool) (*System, *mat.VecDense, bool, foldVerdict, error) {
	sp, ok, err := newStiffLFTSplitCore(sys, x0, 1, nil, true)
	if !ok || err != nil {
		return nil, nil, false, sp.foldVerdict(false), err
	}
	out, xt, ok, v := sp.sampledParts()
	if !ok {
		return nil, nil, false, v, nil
	}
	if !sp.band() && !activeDelayFeedback(sys) && sp.foldAccurate(dtOf(out)) && chainFits() {
		return nil, nil, false, sp.foldVerdict(true), nil
	}
	return out, xt, true, foldVerdict{}, nil
}

// sampledParts is explicit for a sampled response: where the parts cannot
// be assembled, ok is false with the verdict on the LU fold's response.
func (sp *stiffLFTSplit) sampledParts() (*System, *mat.VecDense, bool, foldVerdict) {
	sp.refineSampledSlow()
	out, xt, ok := sp.explicit()
	if !ok {
		return nil, nil, false, sp.foldVerdict(false)
	}
	return out, xt, true, foldVerdict{}
}

// foldVerdict is the verdict on the response of the LU fold that sp leaves
// sys to, chosen over the parts' hold by the gate (chosen) or because the
// parts do not apply: from illConditionedECond only the certified parts
// return a nil error, so the fold's response is unverified. A nil sp (no
// split of a full-rank E at that condition) gives no verdict.
func (sp *stiffLFTSplit) foldVerdict(chosen bool) foldVerdict {
	if sp == nil {
		return foldVerdict{}
	}
	if sp.refused != nil {
		return foldVerdict{refused: sp.refused}
	}
	if chosen {
		return foldVerdict{uncertified: true, why: "LU fold's exact delay chain taken over the hold of the pencil parts"}
	}
	return foldVerdict{uncertified: true}
}

// delayChainWithinBudget reports whether newDelayChain of the internal-delay
// model sys over steps samples of dt, with k input columns and shifts
// source shifts, can pass its delayChainMaxWork check: it passes the check
// at the first truncation order tried, min(K, 4). A model outside
// delayChainModel reports true, leaving the decision to its caller's route.
func delayChainWithinBudget(sys *System, dt float64, steps, k, shifts int) bool {
	explicit, tau, ok := delayChainModel(sys)
	if !ok {
		return true
	}
	n, _, _ := explicit.Dims()
	blocks := math.Floor(float64(steps-1)*dt/tau+gridTol) + 1
	return delayChainWork(blocks, float64(steps), math.Min(blocks-1, 4), float64(n+k), float64(shifts)) <= delayChainMaxWork
}

// foldAccurate applies the dt·ρ heuristic in stiffLFTSampled.
// In the band the fold's error depends on ε·‖E⁻¹A‖, which can exceed
// cond(E)·ε, so the band always uses the parts where available.
func (sp *stiffLFTSplit) foldAccurate(dt float64) bool {
	_, _, chain := delayChainModel(sp.sys)
	return chain && sp.cond*0x1p-52 <= dt*schurSpectralRadius(sp.parts[0].A)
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

// stiffLFTSplit is the generalized Schur split of the descriptor part G of
// stiffLFTExplicitState, with the LU condition estimate of E; the slow
// (first) part is in real Schur form. With riders, pre holds the parts
// before their real Schur forms, riders their riders and zs their Schur
// vectors (realSchurPartZ), set by explicit for the fast parts.
type stiffLFTSplit struct {
	sys    *System
	x0     *mat.VecDense
	parts  []*System
	cols   int
	cond   float64
	pre    []*System
	riders []*mat.Dense
	zs     []*mat.Dense
	// refused is the error of a split of G refused in the band.
	refused error
}

// band reports an LU condition estimate of E under foldAccurateECond: the
// band [illConditionedECond, foldAccurateECond), where only the certified
// parts return nil and they take the exact delay chain where it fits.
func (sp *stiffLFTSplit) band() bool {
	return sp.cond < foldAccurateECond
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

// newStiffLFTSplitRiders is newStiffLFTSplitWithin taking riders through
// the split of G (stiffExplicitSplitRiders), which leave it bitwise as is.
func newStiffLFTSplitRiders(sys *System, x0 *mat.VecDense, limit float64, riders *mat.Dense) (*stiffLFTSplit, bool, error) {
	return newStiffLFTSplitCore(sys, x0, limit, riders, false)
}

func newStiffLFTSplitCore(sys *System, x0 *mat.VecDense, limit float64, riders *mat.Dense, sampled bool) (*stiffLFTSplit, bool, error) {
	if !sys.IsContinuous() || !sys.HasInternalDelay() || !sys.IsDescriptor() {
		return nil, false, nil
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	cond := lu.Cond()
	band := cond < foldAccurateECond
	if cond < illConditionedECond {
		return nil, false, nil
	}
	n, m, _ := sys.Dims()
	g := conversionAugmentedRational(sys)
	g.E = sys.E
	cols := m + len(sys.LFT.Tau)
	appendFreeInputs(g, x0)
	if sampled && band && n <= 24 {
		var rec c2dCoords
		riders = rec.riders(sys)
	}
	use := splitDelayConversion
	if sampled {
		use = splitDefault
		// A small residual in G alone cannot bound the amplification of a growing feedback response.
		if activeDelayFeedback(sys) {
			use = splitFeedbackResponse
		}
	}
	split, ok := stiffDescriptorPartsCore(g, riders, use)
	// Sampling can still use the original split if only the extra columns fail.
	if sampled && riders != nil && (!ok || split.err != nil) {
		riders = nil
		split, ok = stiffDescriptorPartsCore(g, nil, use)
	}
	if !ok {
		if band || split.foldUncertified {
			return &stiffLFTSplit{sys: sys, x0: x0, cond: cond}, false, nil
		}
		return nil, false, nil
	}
	if err := split.within(limit); err != nil {
		if band {
			return &stiffLFTSplit{sys: sys, x0: x0, cond: cond, refused: err}, false, nil
		}
		return nil, true, err
	}
	out := &stiffLFTSplit{sys: sys, x0: x0, parts: split.parts, cols: cols, cond: cond}
	if riders != nil {
		out.pre, out.riders = slices.Clone(split.parts), split.riders
		out.zs = make([]*mat.Dense, len(split.parts))
	}
	if !out.schurPart(0) {
		return out, false, nil
	}
	return out, true, nil
}

// schurPart puts part i in real Schur form, recording its Schur vectors
// when sp has riders.
func (sp *stiffLFTSplit) schurPart(i int) bool {
	part, z, ok := realSchurPartZ(sp.parts[i])
	if !ok {
		return false
	}
	sp.parts[i] = part
	if sp.zs != nil {
		sp.zs[i] = z
	}
	return true
}

// explicit assembles the parts, each in real Schur form, into the model of
// stiffLFTExplicitState.
func (sp *stiffLFTSplit) explicit() (*System, *mat.VecDense, bool) {
	for i := 1; i < len(sp.parts); i++ {
		if !sp.schurPart(i) {
			return nil, nil, false
		}
	}
	sys, parts := sp.sys, sp.parts
	n, m, p := sys.Dims()
	var xt *mat.VecDense
	if sp.x0 != nil {
		xt, parts = splitFreeShareColumns(parts, sp.cols, n)
	}
	explicit, err := parallelExplicit(parts)
	if err != nil {
		return nil, nil, false
	}
	out := explicit
	if sys.LFT != nil {
		out = splitConversionRational(explicit, m, p, sys.LFT.Tau)
	}
	delays := sys.Copy()
	out.Delay, out.InputDelay, out.OutputDelay = delays.Delay, delays.InputDelay, delays.OutputDelay
	propagateNames(out, sys)
	out.StateName = nil
	return out, xt, true
}

// schurSpectralRadius returns the largest eigenvalue modulus of the upper
// quasi-triangular a.
func schurSpectralRadius(a *mat.Dense) float64 {
	if a == nil || a.IsEmpty() {
		return 0
	}
	n, _ := a.Dims()
	raw := a.RawMatrix()
	if raw.Stride != n {
		raw = mat.DenseCopyOf(a).RawMatrix()
	}
	rho := 0.0
	for _, l := range schurEigenvaluesRaw(raw.Data, n) {
		rho = math.Max(rho, cmplx.Abs(l))
	}
	return rho
}

// splitFreeShareColumns returns the shares of x0 (freePartShare) of parts
// whose input columns cols and cols+1 are E·x0 and A·x0, and the parts
// without those two columns.
func splitFreeShareColumns(parts []*System, cols, n int) (*mat.VecDense, []*System) {
	views := make([]*System, len(parts))
	for i, part := range parts {
		v := *part
		if pn, _, _ := part.Dims(); pn > 0 {
			v.B = part.B.Slice(0, pn, cols, cols+2).(*mat.Dense)
		}
		views[i] = &v
	}
	shares := make([]float64, 0, n)
	for i := range views {
		shares = append(shares, freePartShare(views, i)...)
	}
	trimmed := make([]*System, len(parts))
	for i, part := range parts {
		c := *part
		if pn, _, _ := part.Dims(); pn > 0 {
			c.B = part.B.Slice(0, pn, 0, cols).(*mat.Dense)
		}
		rows, _ := part.D.Dims()
		c.D = part.D.Slice(0, rows, 0, cols).(*mat.Dense)
		trimmed[i] = &c
	}
	return mat.NewVecDense(len(shares), shares), trimmed
}

// In a well-separated pencil the normwise error of the Schur split
// can dominate the slow block. Reproject the original pencil in the
// accepted coordinates, keeping the original split decision.
func (sp *stiffLFTSplit) refineSampledSlow() {
	if len(sp.pre) != 2 || !sp.band() {
		return
	}
	n := sp.sys.n()
	norm := func(a mat.Matrix) float64 { return mat.Norm(a, math.Inf(1)) }
	slow := sp.parts[0]
	r, _, _ := slow.Dims()
	scale := norm(slow.A)
	limit := math.Sqrt(eps())
	below := sp.cond < illConditionedECond
	if below {
		limit = math.Cbrt(eps())
	}
	if !(scale > 0 && scale < limit*norm(sp.parts[1].A)) {
		return
	}

	var rec c2dCoords
	rec.setSchurParts(stiffSplit{parts: sp.pre, riders: sp.riders}, sp.zs)
	if !allFiniteDense(rec.t) {
		return
	}

	// T maps descriptor states to the split coordinates. Compute
	// H = T (E⁻¹ A) T⁻¹ before rounding any of the factors.
	ar := encArenas.Get().(*encArena)
	ar.reset()
	defer encArenas.Put(ar)
	t := encBigOf(ar, rec.t)
	a, ok := encBigOf(ar, sp.sys.E).solve(encBigOf(ar, sp.sys.A))
	if !ok {
		return
	}
	ht, ok := t.t().solve(t.mul(a, false).t())
	if !ok {
		return
	}
	h := ht.t().round()
	if !allFiniteDense(h) {
		return
	}
	// Only keep the slow diagonal block when the off-diagonal
	// feedback through the fast block is below roundoff.
	fast := h.Slice(r, n, r, n)
	sf := norm(h.Slice(0, r, r, n))
	fs := norm(h.Slice(r, n, 0, r))
	inv := mat.Cond(fast, math.Inf(1)) / norm(fast)
	if !(inv*(scale+sf+fs) < limit) {
		return
	}
	if below && sp.projectTimeParts(t, a, h) {
		return
	}
	if !(sf*inv*fs <= float64(n)*eps()*scale) {
		return
	}

	p := *slow
	p.A = mat.DenseCopyOf(h.Slice(0, r, 0, r))
	if refined, _, ok := realSchurPartZ(&p); ok {
		sp.parts[0] = refined
	}
}

func appendFreeInputs(g *System, x0 *mat.VecDense) {
	if x0 == nil {
		return
	}
	n, cols, rows := g.Dims()
	b, d := newDense(n, cols+2), newDense(rows, cols+2)
	setBlock(b, 0, 0, g.B)
	setBlock(d, 0, 0, g.D)
	var ex, ax mat.VecDense
	ex.MulVec(g.E, x0)
	ax.MulVec(g.A, x0)
	b.SetCol(cols, ex.RawVector().Data)
	b.SetCol(cols+1, ax.RawVector().Data)
	g.B, g.D = b, d
}

// The LU fold may lose a slow pole at the rounding scale of E⁻¹A even
// for a well-conditioned E. Expose separated fast modes of the original
// pencil before sampling, in the same coordinates for every delay path.
func separatedTimeFold(sys, fold *System, x0 *mat.VecDense) (*System, *mat.VecDense, bool) {
	n, _, _ := sys.Dims()
	if !sys.IsDescriptor() || !sys.IsContinuous() || n < 2 || n > 24 || upperQuasiTriangular(fold.A) || eps()*mat.Norm(fold.A, 1) < 1e-8 {
		return nil, nil, false
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	cond := lu.Cond()
	if !(cond < illConditionedECond || sys.HasInternalDelay() && cond < foldAccurateECond) {
		return nil, nil, false
	}
	g := ioDelayFreeCore(sys)
	if sys.LFT != nil {
		g = conversionAugmentedRational(sys)
		g.E = sys.E
	}
	_, cols, _ := g.Dims()
	appendFreeInputs(g, x0)
	if x0 != nil && !allFiniteDense(g.B) {
		return nil, nil, false
	}
	var rec c2dCoords
	parts, zeta, err, ok, riders := splitFastPencilRiders(g, rec.riders(sys))
	if !ok || err != nil || !(zeta <= 1) || len(parts) < 2 {
		return nil, nil, false
	}
	sp := stiffLFTSplit{sys: sys, x0: x0, parts: parts, cols: cols, cond: cond,
		pre: slices.Clone(parts), riders: riders, zs: make([]*mat.Dense, len(parts))}
	if !sp.schurPart(0) {
		return nil, nil, false
	}
	out, xt, ok, _ := sp.sampledParts()
	if !ok || xt != nil && !allFinite(xt.RawVector().Data) {
		return nil, nil, false
	}
	return out, xt, true
}

// With a small slow input or output, an accurate pole alone is
// insufficient. In H = T E⁻¹ A T⁻¹ the first-order row correction is
// [-Hsf Hff⁻¹ Tf; Hff⁻¹ Hfs Ts]. Reproject before rounding B, C or x0.
func (sp *stiffLFTSplit) projectTimeParts(t, a encBig, h *mat.Dense) bool {
	n, r := t.r, sp.parts[0].n()
	_, _, p := sp.parts[0].Dims()
	if p == 0 || sp.cols == 0 || max(p, sp.cols) > 4*24 {
		return false
	}
	ar := t.ar
	block := func(i, k, j, l int) *mat.Dense { return h.Slice(i, k, j, l).(*mat.Dense) }
	for range 2 {
		ff := encBigOf(ar, block(r, n, r, n))
		u, ok := ff.t().solve(encBigOf(ar, block(0, r, r, n)).t())
		if !ok {
			return false
		}
		v, ok := ff.solve(encBigOf(ar, block(r, n, 0, r)))
		if !ok {
			return false
		}
		change := eyeDense(n)
		setBlock(change, 0, r, u.t().scale(-1).round())
		setBlock(change, r, 0, v.round())
		if !allFiniteDense(change) {
			return false
		}
		t = encBigOf(ar, change).mul(t, false)
		w, ok := t.t().solve(t.mul(a, false).t())
		if !ok {
			return false
		}
		h = w.t().round()
		if !allFiniteDense(h) {
			return false
		}
	}
	norm := func(m *mat.Dense) float64 { return mat.Norm(m, math.Inf(1)) }
	if max(norm(block(0, r, r, n)), norm(block(r, n, 0, r))) > float64(n)*eps()*norm(block(0, r, 0, r)) {
		return false
	}
	g := sp.sys
	if g.LFT != nil {
		g = conversionAugmentedRational(g)
	}
	l, ok := encBigOf(ar, sp.sys.E).t().solve(t.t())
	if !ok {
		return false
	}
	ct, ok := t.t().solve(encBigOf(ar, g.C).t())
	if !ok {
		return false
	}
	b := l.mul(encBigOf(ar, g.B), true).round()
	c := ct.t().round()
	m := sp.cols
	if sp.x0 != nil {
		x := newDense(n, 1)
		x.SetCol(0, mat.Col(nil, 0, sp.x0))
		col := encBigOf(ar, x)
		cols := newDense(n, m+2)
		setBlock(cols, 0, 0, b)
		setBlock(cols, 0, m, t.mul(col, false).round())
		setBlock(cols, 0, m+1, t.mul(a.mul(col, false), false).round())
		b = cols
		m += 2
	}
	if !allFiniteDense(b) || !allFiniteDense(c) {
		return false
	}
	part := func(idx, i, k int) *System {
		q := *sp.parts[idx]
		q.A = mat.DenseCopyOf(block(i, k, i, k))
		q.B = b.Slice(i, k, 0, m).(*mat.Dense)
		q.C = c.Slice(0, p, i, k).(*mat.Dense)
		return &q
	}
	slow, _, ok := realSchurPartZ(part(0, 0, r))
	if !ok {
		return false
	}
	sp.parts[0], sp.parts[1] = slow, part(1, r, n)
	return true
}
