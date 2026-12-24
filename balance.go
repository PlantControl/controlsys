package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// StateProjection selects how Balred and Modred eliminate states, as the
// MATLAB balredOptions StateProjection option and the modred method argument.
// The zero value is MatchDC, the MATLAB default for both.
type StateProjection int

const (
	// MatchDC residualizes the eliminated states (singular perturbation) so
	// the reduced model keeps the DC gain: their derivatives (continuous) or
	// increments (discrete) are set to zero.
	MatchDC StateProjection = iota
	// Truncate discards the eliminated states without altering the others.
	Truncate
)

func (m StateProjection) validate(op string) error {
	if m != MatchDC && m != Truncate {
		return fmt.Errorf("%s: unknown state projection %d: %w", op, m, ErrInvalidArgument)
	}
	return nil
}

// BalredOptions mirrors MATLAB balredOptions. The zero value selects MatchDC.
type BalredOptions struct {
	StateProjection StateProjection
}

// BalrealResult holds the outputs of MATLAB [sysb,g,TL,TR] = balreal(sys):
// Sys.A = TL·A·TR, Sys.B = TL·B, Sys.C = C·TR, and TL·TR = I to the
// rounding of its terms, so the balanced state is x̄ = TL·x and x = TR·x̄.
// HSV holds the Hankel singular values in decreasing order.
type BalrealResult struct {
	Sys *System
	HSV []float64
	TL  *mat.Dense
	TR  *mat.Dense
}

// Balreal computes the balanced realization of a stable, minimal LTI system,
// as MATLAB balreal; see
// https://www.mathworks.com/help/control/ref/dynamicsystem.balreal.html.
// The returned system has controllability and observability gramians equal
// to diag(σ₁, σ₂, …, σₙ), σᵢ the Hankel singular values.
//
// Unlike MATLAB, which balances the stable part and reports Inf for unstable
// modes, an unstable model returns ErrUnstable. The balancing transformation
// divides by the Hankel singular values, so a model with one at or below
// n·ε·σ₁, which is not minimal to working precision, returns ErrNotMinimal;
// Balred can still reduce it. A model with no states returns
// ErrDimensionMismatch, and a result entry beyond float64 range ErrOverflow.
// The result comes with ErrAccuracyUnverified when HSV's values do or when
// rounding moved a pole of Sys to the stability boundary.
func Balreal(sys *System) (*BalrealResult, error) {
	b, unverified := newBalancing("Balreal", sys)
	if b == nil {
		return nil, unverified
	}
	if b.minimal < b.n {
		return nil, fmt.Errorf("Balreal: only %d of %d Hankel singular values above rounding: %w", b.minimal, b.n, ErrNotMinimal)
	}
	br, err := b.head(b.n)
	if err != nil {
		return nil, err
	}
	return br, cmp.Or(unverified, confirmStable("Balreal", br.Sys))
}

// confirmStable returns ErrAccuracyUnverified when rounding moved a pole of
// sys, stable in exact arithmetic, to the stability boundary.
func confirmStable(op string, sys *System) error {
	stable, err := sys.isStable(polesStoredPencil)
	if err != nil {
		return fmt.Errorf("%s: %w", op, err)
	}
	if !stable {
		return fmt.Errorf("%s: result has a pole at the stability boundary: %w", op, ErrAccuracyUnverified)
	}
	return nil
}

// balancing holds the square-root balancing of a stable model: TL and TR are
// Σ^-½·Uᵀ·Ro and Rcᵀ·V·Σ^-½ on the leading Hankel singular values.
type balancing struct {
	op  string
	sys *System
	h   *hankelSVD
	n   int
	// minimal is the number of Hankel singular values above n·ε·σ₁.
	minimal int
	hsv     []float64
}

func newBalancing(op string, sys *System) (*balancing, error) {
	if err := requireFiniteSystem(op, sys); err != nil {
		return nil, err
	}
	policy := newRealizationTransformPolicy(sys)
	if err := policy.requireStandard(op); err != nil {
		return nil, err
	}
	if err := policy.requireDelayFree(op); err != nil {
		return nil, err
	}
	n := policy.n
	if n == 0 {
		return nil, fmt.Errorf("%s: system has no states: %w", op, ErrDimensionMismatch)
	}
	stable, err := sys.isStable(polesStoredPencil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	if !stable {
		return nil, fmt.Errorf("%s: %w", op, ErrUnstable)
	}
	if policy.m == 0 || policy.p == 0 {
		return nil, fmt.Errorf("%s: model has no inputs or no outputs, so all Hankel singular values are zero: %w", op, ErrNotMinimal)
	}
	h, unverified := newHankelSVD(op, sys, true)
	if h == nil {
		return nil, unverified
	}
	b := &balancing{op: op, sys: sys, h: h, n: n, hsv: append([]float64(nil), h.s...)}
	for _, s := range h.s {
		if s > float64(n)*eps()*h.s[0] {
			b.minimal++
		}
	}
	if !ldexpFinite(b.hsv, h.wc.e+h.wo.e) {
		return nil, fmt.Errorf("%s: Hankel singular value exceeds float64 range: %w", op, ErrOverflow)
	}
	return b, unverified
}

// head returns the leading k balanced states, k at most b.minimal.
func (b *balancing) head(k int) (*BalrealResult, error) {
	n, h := b.n, b.h
	tl, tr := mat.NewDense(k, n, nil), mat.NewDense(n, k, nil)
	u, v := mat.NewDense(n, k, nil), mat.NewDense(k, n, nil)
	for j := range k {
		inv := 1 / math.Sqrt(h.s[j])
		for i := range n {
			u.Set(i, j, h.u[i*n+j]*inv)
			v.Set(j, i, h.vt[j*n+i]*inv)
		}
	}
	tl.Mul(u.T(), mat.NewDense(n, n, h.wo.r))
	tr.Mul(mat.NewDense(n, n, h.wc.r).T(), v.T())

	// Rounding leaves TL·TR = I only to ε·σ₁/σ_k; restore it.
	var pairing mat.Dense
	pairing.Mul(tl, tr)
	var lu mat.LU
	lu.Factorize(&pairing)
	if err := lu.SolveTo(tl, false, mat.DenseCopyOf(tl)); err != nil {
		var cond mat.Condition
		if !errors.As(err, &cond) || math.IsInf(float64(cond), 0) {
			return nil, fmt.Errorf("%s: balancing transformation: %w", b.op, ErrSingularTransform)
		}
	}
	// TR carries the factor 2^((wc.e−wo.e)/2) and TL its inverse.
	e := h.wc.e - h.wo.e
	half := math.Sqrt(math.Ldexp(1, e&1))
	tr.Scale(half, tr)
	tl.Scale(1/half, tl)
	ldexpDense(tr, e>>1)
	ldexpDense(tl, -(e >> 1))

	var ta, a, bb, c mat.Dense
	ta.Mul(tl, b.sys.A)
	a.Mul(&ta, tr)
	bb.Mul(tl, b.sys.B)
	c.Mul(b.sys.C, tr)
	for _, out := range []struct {
		name string
		m    *mat.Dense
	}{{"A", &a}, {"B", &bb}, {"C", &c}, {"TL", tl}, {"TR", tr}} {
		if err := finiteDense(b.op, out.name, out.m, ErrOverflow); err != nil {
			return nil, err
		}
	}
	sys, err := newRealizationTransformPolicy(b.sys).result(&a, &bb, &c, denseCopy(b.sys.D))
	if err != nil {
		return nil, err
	}
	return &BalrealResult{Sys: sys, HSV: b.hsv, TL: tl, TR: tr}, nil
}

// Balred reduces sys to order states by balanced truncation, as MATLAB
// [rsys,info] = balred(sys,order,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.balred.html.
// hsv holds the Hankel singular values (MATLAB info.HSV). order must be in
// [0, n]; order n returns the balanced realization of Balreal, with its
// error, and order 0 a static gain. opts.StateProjection selects MatchDC
// (the zero value, MATLAB default) or Truncate. sys must be stable, but need
// not be minimal: an order above the number of Hankel singular values
// exceeding n·ε·σ₁ returns ErrSingularTransform, as SLICOT AB09AD caps the
// order there, and MatchDC drops the remaining states, which carry no more
// than rounding of the response, before it residualizes.
//
// A reduced model is stable for σ_order > σ_order+1. When the two are nearly
// equal it can have a pole at the stability boundary to rounding and is then
// returned with ErrAccuracyUnverified, as when HSV's values are not
// verified. MatchDC returns ErrSingularA22 when the residualized block is
// singular to rounding.
func Balred(sys *System, order int, opts BalredOptions) (*System, []float64, error) {
	if err := opts.StateProjection.validate("Balred"); err != nil {
		return nil, nil, err
	}
	b, unverified := newBalancing("Balred", sys)
	if b == nil {
		return nil, nil, unverified
	}
	if order < 0 || order > b.n {
		return nil, nil, fmt.Errorf("Balred: order %d outside [0,%d]: %w", order, b.n, ErrInvalidOrder)
	}
	if order > b.minimal {
		return nil, nil, fmt.Errorf("Balred: order %d above numerically minimal order %d: %w", order, b.minimal, ErrSingularTransform)
	}
	keep := b.minimal
	if opts.StateProjection == Truncate {
		keep = max(order, 1)
	}
	br, err := b.head(keep)
	if err != nil {
		return nil, nil, err
	}
	red := br.Sys
	if order < keep {
		if opts.StateProjection == MatchDC && roundedBlock(red, order) {
			return nil, nil, fmt.Errorf("Balred: states %d..%d carry only rounding: %w", order, keep-1, ErrSingularA22)
		}
		elim := make([]int, keep-order)
		for i := range elim {
			elim[i] = order + i
		}
		if red, err = modred(red, elim, opts.StateProjection); err != nil {
			return nil, nil, fmt.Errorf("Balred: %w", err)
		}
	}
	propagateIONames(red, sys)
	if red, err = derivedOp("Balred").model(red, nil); err != nil {
		return nil, nil, err
	}
	return red, b.hsv, cmp.Or(unverified, confirmStable("Balred", red))
}

// roundedBlock reports whether the block of A (A − I when discrete) on the
// states from k on is singular to the rounding of the balanced A, as between
// equal Hankel singular values.
func roundedBlock(sys *System, k int) bool {
	n, _, _ := sys.Dims()
	A := mat.DenseCopyOf(sys.A)
	if sys.IsDiscrete() {
		A.Sub(A, eyeDense(n))
	}
	var svd mat.SVD
	if !svd.Factorize(A.Slice(k, n, k, n), mat.SVDNone) {
		return true
	}
	return svd.Values(nil)[n-k-1] <= 4*float64(n)*eps()*mat.Norm(A, 2)
}

// Modred eliminates the states with 0-based indices elim, as MATLAB
// modred(sys,elim,method); see
// https://www.mathworks.com/help/control/ref/ss.modred.html. method MatchDC
// (the zero value, MATLAB default) residualizes them and keeps the DC gain;
// Truncate discards them. Indices out of range or repeated return
// ErrInvalidArgument; an empty elim returns a copy of sys, and eliminating
// every state returns a static gain. MatchDC returns ErrSingularA22 when the
// eliminated block (A22, or A22 - I for discrete models) is singular.
func Modred(sys *System, elim []int, method StateProjection) (*System, error) {
	if err := requireFiniteSystem("Modred", sys); err != nil {
		return nil, err
	}
	if err := method.validate("Modred"); err != nil {
		return nil, err
	}
	red, err := modred(sys, elim, method)
	if err != nil {
		return nil, fmt.Errorf("Modred: %w", err)
	}
	return derivedOp("Modred").model(red, nil)
}

func modred(sys *System, elim []int, method StateProjection) (*System, error) {
	policy := newRealizationTransformPolicy(sys)
	if err := policy.requireStandard("descriptor"); err != nil {
		return nil, err
	}
	if err := policy.requireDelayFree("delay"); err != nil {
		return nil, err
	}
	n, m, p := policy.n, policy.m, policy.p
	if n == 0 || len(elim) == 0 {
		return policy.zeroOrderCopy(), nil
	}
	if m == 0 || p == 0 {
		return withZeroIOPadding("reduced model", sys, func(padded *System) (*System, error) {
			return modred(padded, elim, method)
		})
	}

	elimSet := make(map[int]bool, len(elim))
	for _, idx := range elim {
		if idx < 0 || idx >= n {
			return nil, fmt.Errorf("state index %d outside [0,%d): %w", idx, n, ErrInvalidArgument)
		}
		if elimSet[idx] {
			return nil, fmt.Errorf("duplicate state index %d: %w", idx, ErrInvalidArgument)
		}
		elimSet[idx] = true
	}

	keep := make([]int, 0, n-len(elim))
	for i := range n {
		if !elimSet[i] {
			keep = append(keep, i)
		}
	}
	r := len(keep)

	if r == 0 {
		d := denseCopy(sys.D)
		if method == MatchDC {
			var err error
			if d, err = residualizedGain(sys); err != nil {
				return nil, err
			}
		}
		g, err := newDerivedGain(d, sys.Dt)
		if err != nil {
			return nil, err
		}
		propagateIONames(g, sys)
		return g, nil
	}
	if r == n {
		return sys.Copy(), nil
	}

	perm := make([]int, n)
	copy(perm, keep)
	ei := 0
	for i := range n {
		if elimSet[i] {
			perm[r+ei] = i
			ei++
		}
	}

	aRaw := sys.A.RawMatrix()
	ap := make([]float64, n*n)
	for i := range n {
		srcRow := aRaw.Data[perm[i]*aRaw.Stride:]
		dstOff := i * n
		for j := range n {
			ap[dstOff+j] = srcRow[perm[j]]
		}
	}

	bRaw := sys.B.RawMatrix()
	bp := make([]float64, n*m)
	for i := range n {
		copy(bp[i*m:i*m+m], bRaw.Data[perm[i]*bRaw.Stride:perm[i]*bRaw.Stride+m])
	}

	cRaw := sys.C.RawMatrix()
	cp := make([]float64, p*n)
	for i := range p {
		srcRow := cRaw.Data[i*cRaw.Stride:]
		dstOff := i * n
		for j := range n {
			cp[dstOff+j] = srcRow[perm[j]]
		}
	}

	Ap := mat.NewDense(n, n, ap)
	Bp := mat.NewDense(n, m, bp)
	Cp := mat.NewDense(p, n, cp)

	A11 := extractSubmatrix(Ap, 0, r, 0, r)
	B1 := extractSubmatrix(Bp, 0, r, 0, m)
	C1 := extractSubmatrix(Cp, 0, p, 0, r)

	if method == Truncate {
		red, err := policy.result(A11, B1, C1, denseCopy(sys.D))
		if err != nil {
			return nil, err
		}
		return red, nil
	}

	red, err := singularPerturbation(Ap, Bp, Cp, sys.D, A11, B1, C1, n, m, p, r, sys.Dt)
	if err != nil {
		return nil, err
	}
	propagateIONames(red, sys)
	return red, nil
}

// singularPerturbation computes the reduced system via residualization.
// Ar = A11 - A12*inv(M)*A21, etc., with M = A22 (continuous) or A22-I
// (discrete, x2[k+1] = x2[k]). Uses Gemm beta=-1 to fuse multiply-subtract.
func singularPerturbation(
	Ab, Bb, Cb, Db *mat.Dense,
	A11, B1, C1 *mat.Dense,
	n, m, p, r int,
	dt float64,
) (*System, error) {
	A12 := extractSubmatrix(Ab, 0, r, r, n)
	A21 := extractSubmatrix(Ab, r, n, 0, r)
	A22 := extractSubmatrix(Ab, r, n, r, n)
	B2 := extractSubmatrix(Bb, r, n, 0, m)
	C2 := extractSubmatrix(Cb, 0, p, r, n)

	n2 := n - r
	slab := make([]float64, n2*n2+n2*r+n2*m+r*r+r*m+p*r+p*m)
	off := 0
	take := func(sz int) []float64 { s := slab[off : off+sz : off+sz]; off += sz; return s }

	a22Data := take(n2 * n2)
	a22Raw := A22.RawMatrix()
	copyStrided(a22Data, n2, a22Raw.Data, a22Raw.Stride, n2, n2)

	if dt > 0 {
		for i := range n2 {
			a22Data[i*n2+i]--
		}
	}

	ipiv := make([]int, n2)
	if !impl.Dgetrf(n2, n2, a22Data, n2, ipiv) {
		return nil, ErrSingularA22
	}

	rhs1 := take(n2 * r)
	a21Raw := A21.RawMatrix()
	copyStrided(rhs1, r, a21Raw.Data, a21Raw.Stride, n2, r)
	impl.Dgetrs(blas.NoTrans, n2, r, a22Data, n2, ipiv, rhs1, r)

	rhs2 := take(n2 * m)
	b2Raw := B2.RawMatrix()
	copyStrided(rhs2, m, b2Raw.Data, b2Raw.Stride, n2, m)
	impl.Dgetrs(blas.NoTrans, n2, m, a22Data, n2, ipiv, rhs2, m)

	invA22_A21 := blas64.General{Rows: n2, Cols: r, Stride: r, Data: rhs1}
	invA22_B2 := blas64.General{Rows: n2, Cols: m, Stride: m, Data: rhs2}
	a12Raw := A12.RawMatrix()
	a12Gen := blas64.General{Rows: r, Cols: n2, Stride: a12Raw.Stride, Data: a12Raw.Data}
	c2Raw := C2.RawMatrix()
	c2Gen := blas64.General{Rows: p, Cols: n2, Stride: c2Raw.Stride, Data: c2Raw.Data}

	arData := take(r * r)
	a11Raw := A11.RawMatrix()
	copyStrided(arData, r, a11Raw.Data, a11Raw.Stride, r, r)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, a12Gen, invA22_A21,
		1, blas64.General{Rows: r, Cols: r, Stride: r, Data: arData})

	brData := take(r * m)
	b1Raw := B1.RawMatrix()
	copyStrided(brData, m, b1Raw.Data, b1Raw.Stride, r, m)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, a12Gen, invA22_B2,
		1, blas64.General{Rows: r, Cols: m, Stride: m, Data: brData})

	crData := take(p * r)
	c1Raw := C1.RawMatrix()
	copyStrided(crData, r, c1Raw.Data, c1Raw.Stride, p, r)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, c2Gen, invA22_A21,
		1, blas64.General{Rows: p, Cols: r, Stride: r, Data: crData})

	drData := take(p * m)
	dRaw := Db.RawMatrix()
	copyStrided(drData, m, dRaw.Data, dRaw.Stride, p, m)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, c2Gen, invA22_B2,
		1, blas64.General{Rows: p, Cols: m, Stride: m, Data: drData})

	red, err := newNoCopy(
		mat.NewDense(r, r, arData),
		mat.NewDense(r, m, brData),
		mat.NewDense(p, r, crData),
		mat.NewDense(p, m, drData),
		dt,
	)
	return red, err
}

// residualizedGain returns D - C·M⁻¹·B with M = A (continuous) or A - I
// (discrete): the static gain left when every state is residualized.
func residualizedGain(sys *System) (*mat.Dense, error) {
	n, m, p := sys.Dims()
	M := mat.DenseCopyOf(sys.A)
	if sys.IsDiscrete() {
		for i := range n {
			M.Set(i, i, M.At(i, i)-1)
		}
	}
	var lu mat.LU
	lu.Factorize(M)
	if lu.Det() == 0 {
		return nil, ErrSingularA22
	}
	var x mat.Dense
	if err := lu.SolveTo(&x, false, sys.B); err != nil {
		return nil, ErrSingularA22
	}
	g := mat.NewDense(p, m, nil)
	g.Mul(sys.C, &x)
	g.Sub(sys.D, g)
	return g, nil
}
