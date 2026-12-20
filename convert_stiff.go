package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// holdLeaf discretizes one mode cluster (a, b) over dt: e^{a·dt} and the
// input integrals of the hold. fast reports |λ|·dt ≥ 1/qzLargeRatio for
// every eigenvalue λ of a. b has no columns when the hold needs e^{a·dt}
// only.
type holdLeaf func(a, b *mat.Dense, dt float64, fast bool) (ad *mat.Dense, gammas []*mat.Dense, ok bool)

// stiffModalHold is the hold discretization of (A, B) by its mode
// clusters: the real Schur form of A is split, by the ratio of
// stiffExplicitParts, into modes with |λ| < qzLargeRatio·ρ(A) and the rest,
// recursively, the clusters are decoupled by a Sylvester equation and each
// is discretized by leaf. The slow cluster is reordered to lead, except
// where the fast modes already lead in one run (fastLeadingRun). Ad and the integrals are returned in the
// coordinates of A. One exponential of A·dt with ‖A·dt‖ ≫ 1 rounds every
// mode to ε·‖A·dt‖ in its squarings, which swamps the slow ones beside a
// stiff one (|λ|·dt ~ 1e13: 1e-3). The split needs A upper
// quasi-triangular (the parts of a descriptor, the E⁻¹A of a diagonal E
// and triangular A), whose Schur form is A itself and keeps the slow
// eigenvalues exactly; a dense A has them only to ε·‖A‖, as the single
// exponential does, and keeps it unless all its modes are stiff (one fast
// cluster, leaf without a split). ok is false when ‖A‖₁·dt or ρ(A)·dt is
// below 1/qzLargeRatio, so callers keep their single exponential, or when
// no stiff leaf applies. swapFree, for the ZOH and FOH hold of an explicit
// model's own A only, replaces the slow-first swap by swapFreeDecoupling;
// forms built from descriptor parts or by the delay discretization keep
// the swap (46DBRP; their trade is CG3W27).
func stiffModalHold(a, b *mat.Dense, dt float64, leaf holdLeaf, swapFree bool) (ad *mat.Dense, gammas []*mat.Dense, ok bool) {
	n, _ := a.Dims()
	if n == 0 || !(mat.Norm(a, 1)*dt*qzLargeRatio >= 1) {
		return nil, nil, false
	}
	ad, gammas, ok = splitModalHold(a, b, dt, leaf, true, swapFree)
	if ok {
		if o, found := newIntegratorOrder(a, 0); found {
			o.exactHold(b, dt, ad, gammas)
		}
	}
	return ad, gammas, ok
}

func splitModalHold(a, b *mat.Dense, dt float64, leaf holdLeaf, root, swapFree bool) (*mat.Dense, []*mat.Dense, bool) {
	n, _ := a.Dims()
	if n == 1 {
		fast := math.Abs(a.At(0, 0))*dt*qzLargeRatio >= 1
		if root && !fast {
			return nil, nil, false
		}
		return leaf(a, b, dt, fast)
	}
	slowLeaf := func() (*mat.Dense, []*mat.Dense, bool) {
		if root {
			return nil, nil, false
		}
		return leaf(a, b, dt, false)
	}
	slowMode := func(rho float64) func(complex128) bool {
		return func(l complex128) bool { return cmplx.Abs(l) < qzLargeRatio*rho }
	}
	if !upperQuasiTriangular(a) {
		var eig mat.Eigen
		if !eig.Factorize(a, mat.EigenNone) {
			return slowLeaf()
		}
		vals := eig.Values(nil)
		rho := 0.0
		for _, l := range vals {
			rho = math.Max(rho, cmplx.Abs(l))
		}
		if !(rho*dt*qzLargeRatio >= 1) || slices.ContainsFunc(vals, slowMode(rho)) {
			return slowLeaf()
		}
		return leaf(a, b, dt, true)
	}
	t, z, ok := realSchur(a)
	if !ok {
		return slowLeaf()
	}
	rho := 0.0
	for _, l := range schurEigenvaluesRaw(t, n) {
		rho = math.Max(rho, cmplx.Abs(l))
	}
	if !(rho*dt*qzLargeRatio >= 1) {
		return slowLeaf()
	}
	slow := slowMode(rho)
	n1, fastLeading := fastLeadingRun(t, n, slow)
	if swapFree && !fastLeading && slowAfterFast(t, n, slow) {
		ta := mat.DenseCopyOf(a).RawMatrix().Data
		if v, w, grp, ok := swapFreeDecoupling(ta, n, slow); ok {
			return groupModalHold(ta, n, v, w, grp, b, dt, leaf, slowLeaf)
		}
	}
	if !fastLeading {
		var err error
		if n1, err = orderSchurGroupFirst(t, z, n, slow); err != nil {
			return slowLeaf()
		}
	}
	if n1 == 0 {
		return leaf(a, b, dt, true)
	}
	x, err := separateSchurBlocks(t, n, n1, "stiff hold")
	if err != nil {
		return slowLeaf()
	}
	n2 := n - n1
	zm := mat.NewDense(n, n, z)
	xm := mat.NewDense(n1, n2, x)
	z1 := zm.Slice(0, n, 0, n1)
	z2 := zm.Slice(0, n, n1, n)
	v1 := mat.DenseCopyOf(z1)
	v2 := mat.DenseCopyOf(z2)
	v2.Mul(z1, xm)
	v2.Add(v2, z2)
	p1 := mat.DenseCopyOf(z1.T())
	var xz mat.Dense
	xz.Mul(xm, z2.T())
	p1.Sub(p1, &xz)
	p2 := mat.DenseCopyOf(z2.T())
	return decoupledHold(extractModalBlock(t, n, 0, n1, 0, n1), extractModalBlock(t, n, n1, n, n1, n), v1, v2, p1, p2, b, dt, leaf, swapFree, slowLeaf)
}

// decoupledHold holds the clusters t1 and t2 of a mode split
// a = v1·t1·p1 + v2·t2·p2 (p = v⁻¹) by splitModalHold and assembles e^{a·dt}
// and the integrals in the coordinates of a.
func decoupledHold(t1, t2, v1, v2, p1, p2, b *mat.Dense, dt float64, leaf holdLeaf, swapFree bool, slowLeaf func() (*mat.Dense, []*mat.Dense, bool)) (*mat.Dense, []*mat.Dense, bool) {
	n, n1 := v1.Dims()
	_, n2 := v2.Dims()
	_, m := b.Dims()
	b1, b2 := newDense(n1, m), newDense(n2, m)
	if m > 0 {
		b1.Mul(p1, b)
		b2.Mul(p2, b)
	}
	ad1, g1, ok := splitModalHold(t1, b1, dt, leaf, false, swapFree)
	if !ok {
		return slowLeaf()
	}
	ad2, g2, ok := splitModalHold(t2, b2, dt, leaf, false, swapFree)
	if !ok {
		return slowLeaf()
	}
	ad := mat.NewDense(n, n, nil)
	var vp, tmp mat.Dense
	vp.Mul(v1, ad1)
	ad.Mul(&vp, p1)
	vp.Reset()
	vp.Mul(v2, ad2)
	tmp.Mul(&vp, p2)
	ad.Add(ad, &tmp)
	gammas := make([]*mat.Dense, len(g1))
	for k := range g1 {
		g := newDense(n, m)
		if m > 0 {
			var h mat.Dense
			g.Mul(v1, g1[k])
			h.Mul(v2, g2[k])
			g.Add(g, &h)
		}
		gammas[k] = g
	}
	return ad, gammas, true
}

// slowAfterFast reports that a slow diagonal block of the real Schur form t
// follows a fast one, so the slow-first order needs a swap.
func slowAfterFast(t []float64, n int, slow func(complex128) bool) bool {
	fast := false
	for i := 0; i < n; i += schurBlockSize(t, n, i) {
		if !slow(schurBlockEigenvalue(t, n, i)) {
			fast = true
		} else if fast {
			return true
		}
	}
	return false
}

// swapFreeDecoupling decouples the slow modes of an upper-triangular t
// (1×1 blocks only) from the fast ones in place, without a reorder: it
// returns the unit upper-triangular v, nonzero off the diagonal only
// between a slow and a fast mode, with t ← v⁻¹·t·v free of slow–fast
// coupling, w = v⁻¹, and the slow flag of each mode. v and t are solved
// column by column from t·v = v·t', bottom row first. The slow-first swap of
// orderSchurGroupFirst rotates a slow mode past stiff rows (coupling
// ~|λ|) and mixes their B, ε·‖b‖ absolute, into it; here each v entry is a
// coupling over an eigenvalue gap, so a slow row keeps its own scale. ok
// is false on a 2×2 block (4MZ7IO).
func swapFreeDecoupling(t []float64, n int, slow func(complex128) bool) (v, w []float64, grp []bool, ok bool) {
	for i := 0; i+1 < n; i++ {
		if t[(i+1)*n+i] != 0 {
			return nil, nil, nil, false
		}
	}
	grp = make([]bool, n)
	for i := range n {
		grp[i] = slow(complex(t[i*n+i], 0))
	}
	v = make([]float64, n*n)
	tp := make([]float64, n*n)
	for j := range n {
		v[j*n+j] = 1
		tp[j*n+j] = t[j*n+j]
		for i := j - 1; i >= 0; i-- {
			s := 0.0
			if grp[i] != grp[j] {
				for k := i + 1; k < j; k++ {
					s += v[i*n+k]*tp[k*n+j] - t[i*n+k]*v[k*n+j]
				}
				s -= t[i*n+j]
				v[i*n+j] = s / (t[i*n+i] - t[j*n+j])
				continue
			}
			s = t[i*n+j]
			for k := i + 1; k < j; k++ {
				s += t[i*n+k]*v[k*n+j] - v[i*n+k]*tp[k*n+j]
			}
			tp[i*n+j] = s
		}
	}
	copy(t, tp)
	w = make([]float64, n*n)
	for j := range n {
		w[j*n+j] = 1
		for i := j - 1; i >= 0; i-- {
			s := 0.0
			for k := i + 1; k <= j; k++ {
				s -= v[i*n+k] * w[k*n+j]
			}
			w[i*n+j] = s
		}
	}
	return v, w, grp, true
}

// groupModalHold holds the slow and the fast modes of the decoupled t
// (swapFreeDecoupling of a itself, upper triangular) as two clusters,
// a = v·t·w.
func groupModalHold(t []float64, n int, v, w []float64, grp []bool, b *mat.Dense, dt float64, leaf holdLeaf, slowLeaf func() (*mat.Dense, []*mat.Dense, bool)) (*mat.Dense, []*mat.Dense, bool) {
	vm, wm := mat.NewDense(n, n, v), mat.NewDense(n, n, w)
	var idx [2][]int
	for i, s := range grp {
		if s {
			idx[0] = append(idx[0], i)
		} else {
			idx[1] = append(idx[1], i)
		}
	}
	var tb, vc, pr [2]*mat.Dense
	for g, ix := range idx {
		k := len(ix)
		tb[g], vc[g], pr[g] = mat.NewDense(k, k, nil), mat.NewDense(n, k, nil), mat.NewDense(k, n, nil)
		for r, i := range ix {
			for c, j := range ix {
				tb[g].Set(r, c, t[i*n+j])
			}
			for c := range n {
				vc[g].Set(c, r, vm.At(c, i))
				pr[g].Set(r, c, wm.At(i, c))
			}
		}
	}
	return decoupledHold(tb[0], tb[1], vc[0], vc[1], pr[0], pr[1], b, dt, leaf, true, slowLeaf)
}

// fastLeadingRun reports that the diagonal blocks of the real Schur form t
// form exactly two contiguous runs, the fast one (not slow) leading, and
// returns the size of that run. splitModalHold then keeps the order: the
// swap of orderSchurGroupFirst would mix the stiff rows of B, up to 1e15
// beside the slow ones, into the slow block at ε·‖b‖ absolute.
func fastLeadingRun(t []float64, n int, slow func(complex128) bool) (int, bool) {
	n1 := 0
	for n1 < n && !slow(schurBlockEigenvalue(t, n, n1)) {
		n1 += schurBlockSize(t, n, n1)
	}
	if n1 == 0 || n1 == n {
		return 0, false
	}
	for i := n1; i < n; i += schurBlockSize(t, n, i) {
		if !slow(schurBlockEigenvalue(t, n, i)) {
			return 0, false
		}
	}
	return n1, true
}

// upperQuasiTriangular reports that a is in real Schur shape: zero below
// its subdiagonal, with subdiagonal nonzeros only in non-adjacent 2×2
// diagonal blocks of complex eigenvalues.
func upperQuasiTriangular(a *mat.Dense) bool {
	n, _ := a.Dims()
	r := a.RawMatrix()
	at := func(i, j int) float64 { return r.Data[i*r.Stride+j] }
	for i := 1; i < n; i++ {
		for j := 0; j < i-1; j++ {
			if at(i, j) != 0 {
				return false
			}
		}
		if at(i, i-1) == 0 {
			continue
		}
		if i >= 2 && at(i-1, i-2) != 0 {
			return false
		}
		h := (at(i-1, i-1) - at(i, i)) / 2
		if !(h*h+at(i-1, i)*at(i, i-1) < 0) {
			return false
		}
	}
	return true
}

// realSchur returns the real Schur form a = z·t·zᵀ, row-major.
func realSchur(a *mat.Dense) (t, z []float64, ok bool) {
	n, _ := a.Dims()
	t = make([]float64, n*n)
	ar := a.RawMatrix()
	copyStrided(t, n, ar.Data, ar.Stride, n, n)
	z = make([]float64, n*n)
	wr, wi := make([]float64, n), make([]float64, n)
	bwork := make([]bool, n)
	query := make([]float64, 1)
	impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, query, -1, bwork)
	work := make([]float64, int(query[0]))
	_, ok = impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, work, len(work), bwork)
	return t, z, ok
}

// expmScaled returns e^{a·dt}, in the integratorOrder of a.
func expmScaled(a *mat.Dense, dt float64) *mat.Dense {
	ad, _ := integratorHold(a, nil, dt, func(a, _ *mat.Dense) (*mat.Dense, []*mat.Dense) {
		return expmScaledExp(a, dt), nil
	})
	return ad
}

func expmScaledExp(a *mat.Dense, dt float64) *mat.Dense {
	n, _ := a.Dims()
	scaled := mat.NewDense(n, n, nil)
	scaled.Scale(dt, a)
	var e mat.Dense
	expGuarded(&e, scaled)
	return mat.DenseCopyOf(&e)
}

// fastInputIntegral returns ∫₀^dt e^{a·s} ds·b = a⁻¹(ad − I)·b for a fast
// cluster (|λ|·dt ≥ 1/qzLargeRatio, |λ| within 1/qzLargeRatio of ρ(a)),
// where a is well conditioned and ad − I does not cancel.
func fastInputIntegral(a, ad, b *mat.Dense) (*mat.Dense, bool) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if m == 0 {
		return newDense(n, 0), true
	}
	var lu mat.LU
	lu.Factorize(a)
	if luNearSingular(&lu) {
		return nil, false
	}
	gap := mat.DenseCopyOf(ad)
	for i := range n {
		gap.Set(i, i, gap.At(i, i)-1)
	}
	rhs := mat.NewDense(n, m, nil)
	rhs.Mul(gap, b)
	out := mat.NewDense(n, m, nil)
	if err := lu.SolveTo(out, false, rhs); err != nil {
		return nil, false
	}
	return out, true
}

// zohHoldLeaf returns (e^{a·dt}, [Γ₀]), Γ₀ = ∫₀^dt e^{a·s} ds·b: closed
// form for one state, a⁻¹(e^{a·dt} − I)·b for a fast cluster, else the
// augmented exponential of discretizeZOH.
func zohHoldLeaf(a, b *mat.Dense, dt float64, fast bool) (*mat.Dense, []*mat.Dense, bool) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if n == 1 && a.At(0, 0) != 0 {
		x := a.At(0, 0)
		g := newDense(1, m)
		if m > 0 {
			// Dividing a rounded subnormal x·dt by x loses the interval.
			h := dt
			if z := x * dt; math.Abs(z) >= 0x1p-1022 {
				h = math.Expm1(z) / x
			}
			g.Scale(h, b)
		}
		return mat.NewDense(1, 1, []float64{math.Exp(x * dt)}), []*mat.Dense{g}, true
	}
	if fast {
		ad := expmScaled(a, dt)
		if g, ok := fastInputIntegral(a, ad, b); ok {
			return ad, []*mat.Dense{g}, true
		}
	}
	if m == 0 {
		return expmScaled(a, dt), []*mat.Dense{newDense(n, 0)}, true
	}
	ad, g := zohAugmentedMode(a, b, dt, false)
	return ad, []*mat.Dense{g}, true
}

func zohScaledLeaf(a, b *mat.Dense, dt float64, fast bool) (*mat.Dense, []*mat.Dense, bool) {
	if fast || a.RawMatrix().Rows == 1 || b.IsEmpty() {
		return zohHoldLeaf(a, b, dt, fast)
	}
	// Keep the Schur split's rounding for ordinary slow blocks.
	br := b.RawMatrix()
	extreme := false
	for i := range br.Rows {
		for _, x := range br.Data[i*br.Stride : i*br.Stride+br.Cols] {
			if x != 0 && math.Abs(x*dt) < 0x1p-480 {
				extreme = true
				break
			}
		}
	}
	if !extreme && mat.Norm(b, 1)*dt <= 0x1p16*math.Max(mat.Norm(a, 1)*dt, 1) {
		return zohHoldLeaf(a, b, dt, false)
	}
	ad, g := zohAugmented(a, b, dt)
	return ad, []*mat.Dense{g}, true
}

// fohHoldLeaf returns (e^{a·dt}, [Γ₀, Γ₁]) of fohInputIntegrals; for a
// fast cluster Γ₁ = a⁻¹(Γ₀/dt − b).
func fohHoldLeaf(a, b *mat.Dense, dt float64, fast bool) (*mat.Dense, []*mat.Dense, bool) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if fast && m > 0 {
		ad, gs, _ := zohHoldLeaf(a, b, dt, true)
		g0 := gs[0]
		var lu mat.LU
		lu.Factorize(a)
		if !luNearSingular(&lu) {
			rhs := mat.NewDense(n, m, nil)
			rhs.Scale(1/dt, g0)
			rhs.Sub(rhs, b)
			g1 := mat.NewDense(n, m, nil)
			if err := lu.SolveTo(g1, false, rhs); err == nil {
				return ad, []*mat.Dense{g0, g1}, true
			}
		}
	}
	ad, g0, g1 := fohAugmented(a, b, dt)
	return ad, []*mat.Dense{g0, g1}, true
}

// expHoldLeaf returns e^{a·dt} alone.
func expHoldLeaf(a, _ *mat.Dense, dt float64, _ bool) (*mat.Dense, []*mat.Dense, bool) {
	if n, _ := a.Dims(); n == 1 {
		return mat.NewDense(1, 1, []float64{math.Exp(a.At(0, 0) * dt)}), nil, true
	}
	return expmScaled(a, dt), nil, true
}

// stiffExp is e^{a·dt} by stiffModalHold; ok is false when a·dt is not
// stiff.
func stiffExp(a *mat.Dense, dt float64) (*mat.Dense, bool) {
	n, _ := a.Dims()
	ad, _, ok := stiffModalHold(a, newDense(n, 0), dt, expHoldLeaf, false)
	return ad, ok
}
