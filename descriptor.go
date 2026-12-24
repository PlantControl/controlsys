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

func copyDescriptorE(E *mat.Dense) *mat.Dense {
	if E == nil {
		return nil
	}
	return mat.DenseCopyOf(E)
}

type descriptorPolicy struct {
	E *mat.Dense
}

func newDescriptorPolicy(sys *System) descriptorPolicy {
	if sys == nil {
		return descriptorPolicy{}
	}
	return descriptorPolicy{E: sys.E}
}

func (p descriptorPolicy) isDescriptor() bool {
	return p.E != nil && !isIdentityDescriptor(p.E)
}

func (p descriptorPolicy) validate(n int) error {
	if p.E == nil {
		return nil
	}
	er, ec := p.E.Dims()
	if er != n || ec != n {
		return fmt.Errorf("descriptor matrix E is %d×%d, want %d×%d: %w", er, ec, n, n, ErrDimensionMismatch)
	}
	return nil
}

// poles returns the eigenvalues of A or of the pencil (A, E). Non-finite
// entries are rejected first: LAPACK balancing (Dgebal) never terminates on
// NaN.
func (p descriptorPolicy) poles(op string, A *mat.Dense, n int) ([]complex128, error) {
	return p.polesEigen(op, A, n, polesBalanced)
}

// poleSource selects how polesEigen computes the eigenvalues.
type poleSource int

const (
	// polesBalanced is Poles: A balanced first where graded, a pencil
	// balanced where that certifies its QZ poles (generalizedPoles).
	polesBalanced poleSource = iota
	// polesStoredPencil is polesBalanced with a pencil's QZ poles taken in
	// the stored scaling (storedGeneralizedPoles).
	polesStoredPencil
)

// polesEigen is poles with the eigenvalues taken as src selects.
func (p descriptorPolicy) polesEigen(op string, A *mat.Dense, n int, src poleSource) ([]complex128, error) {
	if err := requireFiniteDense(op, "A", A); err != nil {
		return nil, err
	}
	if p.E != nil && !isIdentityDescriptor(p.E) {
		if err := requireFiniteDense(op, "E", p.E); err != nil {
			return nil, err
		}
		poles, err := generalizedPoles(A, p.E, n)
		if src == polesBalanced && !allFiniteComplex(poles) {
			return nil, fmt.Errorf("%s: descriptor pole outside float64 range: %w", op, ErrOverflow)
		}
		if err != nil {
			return poles, fmt.Errorf("%s: %w", op, err)
		}
		return poles, nil
	}
	var eig storedEigen
	var poles []complex128
	var err error
	switch {
	case eig.Factorize(A, mat.EigenNone):
		poles = eig.Values(nil)
	case !eig.lossy:
		return nil, fmt.Errorf("%s: eigenvalue decomposition failed to converge: %w", op, ErrSchurFailed)
	case src != polesBalanced:
		// Internal consumers cannot carry an uncertain pole estimate.
		return nil, fmt.Errorf("%s: A exceeds the eigensolver's range after balancing: %w", op, ErrSchurFailed)
	default:
		poles = gradedPoleEstimates(A)
		if poles == nil || !allFiniteComplex(poles) {
			var raw mat.Eigen
			if !raw.Factorize(A, mat.EigenNone) {
				return nil, fmt.Errorf("%s: eigenvalue decomposition failed to converge: %w", op, ErrSchurFailed)
			}
			poles = raw.Values(nil)
		}
		err = fmt.Errorf("%s: A exceeds the eigensolver's range after balancing: %w", op, ErrAccuracyUnverified)
	}
	if !allFiniteComplex(poles) {
		return nil, fmt.Errorf("%s: explicit pole outside float64 range: %w", op, ErrOverflow)
	}
	return poles, err
}

// gradedPoleEstimates uses only exact zeros to split A into block
// triangular form. Solving each diagonal block on its own scale keeps a
// large pole from flushing a disconnected small one to zero. A block
// can still exceed the eigensolver's range, so the result is unverified.
func gradedPoleEstimates(A *mat.Dense) []complex128 {
	raw := A.RawMatrix()
	poles := make([]complex128, raw.Rows)
	scale := make([]float64, raw.Rows)
	var eig mat.Eigen
	k := 0
	for _, block := range tarjanBlocks(raw, raw.Rows) {
		n := len(block)
		if n == 1 {
			i := block[0]
			poles[k] = complex(raw.Data[i*raw.Stride+i], 0)
			k++
			continue
		}
		b := selectDense(A, block, block)
		if maxAbsEntry(b) > geevBignum {
			br := b.RawMatrix()
			impl.Dgebal(lapack.Scale, n, br.Data, br.Stride, scale[:n])
		}
		if !eig.Factorize(b, mat.EigenNone) {
			return nil
		}
		eig.Values(poles[k : k+n])
		k += n
	}
	return poles
}

func (p descriptorPolicy) requireStandard(context string) error {
	if p.E == nil || isIdentityDescriptor(p.E) {
		return nil
	}
	return fmt.Errorf("%s: %w", context, ErrDescriptorUnsupported)
}

// normDescriptorCondLimit is the largest 1-norm condition estimate of E for
// which the norm routines fold E into the state equation; beyond 1/√eps the
// explicit model E⁻¹A, E⁻¹B can lose half the significant digits.
var normDescriptorCondLimit = 1 / math.Sqrt(eps())

// normExplicitForm returns sys with a nonsingular E folded in by
// explicitForm, which keeps the transfer function and the poles. An E whose
// condition exceeds normDescriptorCondLimit is first equilibrated by
// equilibrateDescriptor (E → L·E·R, A → L·A·R, B → L·B, C → C·R, with L, R
// diagonal powers of two), an exact equivalence, so a badly scaled E such as
// diag(1e-8, 1) is accepted; the equilibrated model then flows on, its state
// scaled by R, which leaves the norms and peak frequency unchanged. Models
// within the limit unscaled take the unscaled path. E singular by MATLAB
// rank (eRankDeficient on the given E), or still above the limit after
// equilibration, returns ErrDescriptorUnsupported wrapping
// ErrDescriptorSingular.
func normExplicitForm(sys *System, context string) (*System, error) {
	if !sys.IsDescriptor() {
		return sys, nil
	}
	if err := requireFiniteDense(context, "E", sys.E); err != nil {
		return nil, err
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if cond := lu.Cond(); luNearSingular(&lu) || !(cond <= normDescriptorCondLimit) {
		if eRankDeficient(sys.E, &lu) {
			return nil, normCondError(context, cond)
		}
		sys = equilibrateDescriptor(sys)
		if err := finiteSystemMatrices(context, sys, ErrOverflow); err != nil {
			return nil, err
		}
		lu.Factorize(sys.E)
		if cond := lu.Cond(); luNearSingular(&lu) || !(cond <= normDescriptorCondLimit) {
			return nil, normCondError(context, cond)
		}
	}
	out, err := sys.explicitForm(context)
	if errors.Is(err, ErrDescriptorSingular) {
		return nil, fmt.Errorf("%w: %w", ErrDescriptorUnsupported, err)
	}
	return out, err
}

func normCondError(context string, cond float64) error {
	return fmt.Errorf("%s: cond(E) ≈ %.3g exceeds %.3g: %w: %w",
		context, cond, normDescriptorCondLimit, ErrDescriptorUnsupported, ErrDescriptorSingular)
}

// balancedExplicitForm returns (E⁻¹A, E⁻¹B·2ᵏ, C·2⁻ᵏ, D) for an E⁻¹B that
// overflows unscaled; the power-of-two state scaling x̄ = 2ᵏ·x keeps the
// transfer function exactly and balances the exponents of the input and
// output maps.
func balancedExplicitForm(sys *System, context string) (*System, error) {
	if sys.LFT != nil {
		return nil, fmt.Errorf("%s: E⁻¹B overflows: %w", context, ErrOverflow)
	}
	B, eB := pow2Scaled(sys.B)
	scaled := *sys
	scaled.B = B
	out, err := scaled.foldExplicit(context)
	if err != nil {
		return nil, err
	}
	_, eY := math.Frexp(maxAbsDense(out.B))
	_, eC := math.Frexp(maxAbsDense(out.C))
	s := (eC + eB - eY) / 2
	out.B.Apply(func(_, _ int, v float64) float64 { return math.Ldexp(v, s) }, out.B)
	if !out.C.IsEmpty() {
		out.C.Apply(func(_, _ int, v float64) float64 { return math.Ldexp(v, eB-s) }, out.C)
	}
	if err := finiteDense(context, "E⁻¹B", out.B, ErrOverflow); err != nil {
		return nil, err
	}
	return out, finiteDense(context, "C", out.C, ErrOverflow)
}

// requireNonsingular rejects a singular E, as MATLAB lqr, lqi, icare and
// idare require nonsingular E: one whose LU condition estimate reaches 1/ε
// and that MATLAB rank finds deficient (eRankDeficient). Care and Dare
// return a near-singular E's design only once certified (nearSingularEGate).
func (p descriptorPolicy) requireNonsingular(context string) error {
	if !p.isDescriptor() {
		return nil
	}
	var lu mat.LU
	lu.Factorize(p.E)
	if luNearSingular(&lu) && eRankDeficient(p.E, &lu) {
		return fmt.Errorf("%s: %w", context, ErrDescriptorSingular)
	}
	return nil
}

// augmentedDescriptor returns blkdiag(E, I_extra), or nil when E is nil or
// the identity.
func augmentedDescriptor(E *mat.Dense, extra int) *mat.Dense {
	if isIdentityDescriptor(E) {
		return nil
	}
	n, _ := E.Dims()
	out := mat.NewDense(n+extra, n+extra, nil)
	setBlockOrIdentity(out, 0, E, n)
	for i := n; i < n+extra; i++ {
		out.Set(i, i, 1)
	}
	return out
}

func (p descriptorPolicy) requireRiccatiStandard(context string) error {
	if p.E == nil || isIdentityDescriptor(p.E) {
		return nil
	}
	return fmt.Errorf("%s: %w", context, ErrDescriptorRiccati)
}

func isIdentityDescriptor(E *mat.Dense) bool {
	if E == nil {
		return true
	}
	r, c := E.Dims()
	if r != c {
		return false
	}
	raw := E.RawMatrix()
	for i := range r {
		for j := range c {
			want := 0.0
			if i == j {
				want = 1
			}
			if raw.Data[i*raw.Stride+j] != want {
				return false
			}
		}
	}
	return true
}

// generalizedPoles computes the finite eigenvalues of the pencil (A, E),
// leaving out the infinite ones as MATLAB pole does. The pencil is balanced by
// powers of two first, as QZ is backward stable only in norm. An E of full
// MATLAB rank has n finite eigenvalues, however stiff. A singular E has its
// infinite structure deflated first (deflateInfinite), since QZ resolves an
// infinite Jordan chain of length k only to |β|/|α| ~ ε^(1/k).
func generalizedPoles(A, E *mat.Dense, n int) ([]complex128, error) {
	full := eFullRank(E, n)
	var warning error
	if bp, ok := newBalancedPencil(A, E, n); ok && bp.lossy {
		warning = fmt.Errorf("pencil spans more than the floating-point range after balancing: %w", ErrAccuracyUnverified)
	} else if ok {
		A, E = bp.a, bp.e
		full = full || eFullRank(E, n)
	}
	if !full {
		if a, e, _, _, nf, _, ok := deflateInfinite(A, E); ok {
			ar, er := a.RawMatrix(), e.RawMatrix()
			alphar, alphai, beta, ok := qzEigenvalues(nf, ar.Data, ar.Stride, er.Data, er.Stride)
			if !ok {
				return nil, fmt.Errorf("generalized eigenvalue decomposition failed: %w", ErrSchurFailed)
			}
			return finitePoles(alphar, alphai, beta, 0), warning
		}
	}
	ar, er := A.RawMatrix(), E.RawMatrix()
	alphar, alphai, beta, ok := qzEigenvalues(n, ar.Data, ar.Stride, er.Data, er.Stride)
	if !ok {
		return nil, fmt.Errorf("generalized eigenvalue decomposition failed: %w", ErrSchurFailed)
	}
	if full {
		return fullRankPoles(A, E, alphar, alphai, beta), warning
	}
	infTol := qzInfiniteTol(100*float64(n)*eps(), mat.Norm(A, 2), mat.Norm(E, 2))
	return finitePoles(alphar, alphai, beta, infTol), warning
}

// balancedPencil is (Â, Ê) = (Dl·A·Dr, Dl·E·Dr) with Dl = 2^lk, Dr = 2^rk the
// DGGBAL scaling (job 'S') rounded to powers of two, an exact equivalence
// that keeps the generalized eigenvalues; lossy is set when a scaled entry
// is not exact (overflow or underflow).
type balancedPencil struct {
	A, E, a, e *mat.Dense
	lk, rk     []int
	lossy      bool
	tol        float64
}

// wellScaled reports whether the largest entries of the rows and columns of A,
// and those of E that are not zero, lie within 1e4 of each other. Balancing
// would then only blow up entries at the rounding level.
func wellScaled(A, E *mat.Dense, n int) bool {
	for _, m := range []*mat.Dense{A, E} {
		largest := make([]float64, 2*n)
		for i := range n {
			for j := range n {
				v := math.Abs(m.At(i, j))
				largest[i], largest[n+j] = max(largest[i], v), max(largest[n+j], v)
			}
		}
		if m == E {
			largest = slices.DeleteFunc(largest, func(v float64) bool { return v == 0 })
		}
		if len(largest) > 0 && slices.Max(largest) > 1e4*slices.Min(largest) {
			return false
		}
	}
	return true
}

// newBalancedPencil returns the balanced pencil of (A, E), ok false when the
// stored one is well scaled or every scale factor is 1.
func newBalancedPencil(A, E *mat.Dense, n int) (*balancedPencil, bool) {
	if n < 2 {
		return nil, false
	}
	if wellScaled(A, E, n) {
		return nil, false
	}
	a, e := mat.DenseCopyOf(A), mat.DenseCopyOf(E)
	ad, ed := a.RawMatrix(), e.RawMatrix()
	ls, rs := make([]float64, n), make([]float64, n)
	impl.Dggbal(lapack.Scale, n, ad.Data, ad.Stride, ed.Data, ed.Stride, ls, rs, make([]float64, 6*n))
	lk, rk := make([]int, n), make([]int, n)
	scaled := false
	for i := range n {
		lk[i] = int(math.Round(math.Log2(ls[i])))
		rk[i] = int(math.Round(math.Log2(rs[i])))
		scaled = scaled || lk[i] != 0 || rk[i] != 0
	}
	if !scaled {
		return nil, false
	}
	bp := &balancedPencil{A: A, E: E, a: a, e: e, lk: lk, rk: rk, tol: 64 * float64(n+5) * eps()}
	ar, er := A.RawMatrix(), E.RawMatrix()
	for i := range n {
		for j := range n {
			k := lk[i] + rk[j]
			for _, m := range [2]struct{ dst, src []float64 }{{ad.Data[i*ad.Stride:], ar.Data[i*ar.Stride:]}, {ed.Data[i*ed.Stride:], er.Data[i*er.Stride:]}} {
				v := m.src[j]
				w := math.Ldexp(v, k)
				m.dst[j] = w
				if v != 0 && math.Ldexp(w, -k) != v {
					bp.lossy = true
				}
			}
		}
	}
	return bp, true
}

// fullRankPoles returns the poles of (A, E) with E of full MATLAB rank:
// every eigenvalue is finite. QZ zeroes β of a stiff mode whose σ_n(E) lies
// within its deflation threshold ε·‖E‖, although σ_n is above n·eps(σ₁);
// those d modes are the d largest eigenvalues of the LU fold E⁻¹A, the
// explicit model of ToExplicit, so Poles and IsStable agree with it (MATLAB
// itself drops them in pole(dss) but keeps them in ss(dss)). The other
// poles stay those of QZ, which the fold resolves only to cond(E)·ε.
func fullRankPoles(A, E *mat.Dense, alphar, alphai, beta []float64) []complex128 {
	poles := finitePoles(alphar, alphai, beta, 0)
	d := len(beta) - len(poles)
	if d == 0 {
		return poles
	}
	var lu mat.LU
	lu.Factorize(E)
	var fold mat.Dense
	var eig storedEigen
	if fullRankSolve(&lu, &fold, A) != nil || !eig.Factorize(&fold, mat.EigenNone) {
		return poles
	}
	ev := eig.Values(nil)
	slices.SortStableFunc(ev, func(a, b complex128) int { return cmp.Compare(cmplx.Abs(b), cmplx.Abs(a)) })
	if d < len(ev) && imag(ev[d-1]) != 0 && ev[d] == cmplx.Conj(ev[d-1]) {
		return poles
	}
	return append(poles, ev[:d]...)
}

// finitePoles returns (α_r + iα_i)/β for the eigenvalues that are not
// infinite at infTol.
func finitePoles(alphar, alphai, beta []float64, infTol float64) []complex128 {
	poles := make([]complex128, 0, len(beta))
	for i := range beta {
		if qzInfinite(alphar[i], alphai[i], beta[i], infTol) {
			continue
		}
		poles = append(poles, complex(alphar[i]/beta[i], alphai[i]/beta[i]))
	}
	return poles
}

// qzEigenvalues returns the generalized eigenvalues (α_r + iα_i)/β of the
// leading n×n pencil of (a, e), row-major with strides lda, lde.
func qzEigenvalues(n int, a []float64, lda int, e []float64, lde int) (alphar, alphai, beta []float64, ok bool) {
	alphar, alphai, beta, _, ok = qzSchurT(n, a, lda, e, lde)
	return alphar, alphai, beta, ok
}

// qzSchurT is qzEigenvalues also returning the triangular factor T (n×n,
// row-major) of the real generalized Schur form, its 2×2 blocks diagonal.
func qzSchurT(n int, a []float64, lda int, e []float64, lde int) (alphar, alphai, beta, t []float64, ok bool) {
	aData := make([]float64, n*n)
	eData := make([]float64, n*n)
	copyStrided(aData, n, a, lda, n, n)
	copyStrided(eData, n, e, lde, n, n)
	buf := make([]float64, 3*n)
	alphar, alphai, beta = buf[:n], buf[n:2*n], buf[2*n:]
	var vsl, vsr [1]float64
	var workQuery [1]float64
	impl.Dgges(lapack.SchurNone, lapack.SchurNone, lapack.SortNone, nil,
		n, aData, max(1, n), eData, max(1, n), alphar, alphai, beta, vsl[:], 1, vsr[:], 1, workQuery[:], -1, nil)
	work := make([]float64, int(workQuery[0]))
	_, ok = impl.Dgges(lapack.SchurNone, lapack.SchurNone, lapack.SortNone, nil,
		n, aData, max(1, n), eData, max(1, n), alphar, alphai, beta, vsl[:], 1, vsr[:], 1, work, len(work), nil)
	return alphar, alphai, beta, eData, ok
}

// blkDiagDescriptorE returns the descriptor matrix of parts whose states are
// stacked in argument order: blkdiag(E_i), with identity for standard parts.
// It returns nil when every part is standard.
func blkDiagDescriptorE(parts ...*System) *mat.Dense {
	descriptor := false
	for _, s := range parts {
		if s.E != nil {
			descriptor = true
			break
		}
	}
	if !descriptor {
		return nil
	}
	n := 0
	for _, s := range parts {
		ni, _, _ := s.Dims()
		n += ni
	}
	if n == 0 {
		return nil
	}
	out := mat.NewDense(n, n, nil)
	off := 0
	for _, s := range parts {
		ni, _, _ := s.Dims()
		if ni > 0 {
			setBlockOrIdentity(out, off, s.E, ni)
		}
		off += ni
	}
	return out
}

// conversionStandardForm returns sys without E, as MATLAB c2d and d2c do for
// dss models. Invertible E is folded into the state equation by explicitForm,
// which keeps the state coordinates unless E⁻¹B overflows. Singular E is
// reduced by properExplicitForm (MATLAB dss2ss): the algebraic states are
// eliminated, the state coordinates change and state names are dropped, so
// reduced reports true. Improper models and singular pencils are rejected
// with ErrDescriptorUnsupported wrapping ErrImproperModel or
// ErrDescriptorSingular; a fold beyond float64 range with ErrOverflow.
func conversionStandardForm(sys *System, context string) (out *System, reduced bool, err error) {
	if !sys.IsDescriptor() {
		return sys, false, nil
	}
	out, err = sys.explicitForm(context)
	if !errors.Is(err, ErrDescriptorSingular) {
		return out, false, err
	}
	out, err = sys.properExplicitForm()
	if err != nil {
		return nil, false, fmt.Errorf("%s: %w: %w", context, ErrDescriptorUnsupported, err)
	}
	return out, true, nil
}

func allZeroVec(v *mat.VecDense) bool {
	for i := range v.Len() {
		if v.AtVec(i) != 0 {
			return false
		}
	}
	return true
}

// properExplicitForm reduces a descriptor model with singular E to an
// explicit model with the same transfer function (MATLAB dss2ss). The
// Weierstrass split Q·(sE−A)·Z = diag(sE_f−A_f, sE_∞−A_∞) is obtained from
// the ordered QZ form and a generalized Sylvester decoupling; the algebraic
// part x_∞ = −Σ N^k A_∞⁻¹ B_∞ s^k (N = A_∞⁻¹E_∞ nilpotent) must reduce to the
// static term −C_∞ A_∞⁻¹ B_∞, which joins D. Otherwise the model is improper
// (non-causal in discrete time) and ErrImproperModel is returned; IsProper
// decides by the same test. The infinite structure is deflated by the
// staircase of deflateInfinite, not by QZ, which resolves an infinite Jordan
// chain of length k only to |β|/|α| ~ ε^(1/k). Internal
// delay channels are reduced together with the I/O channels.
func (sys *System) properExplicitForm() (*System, error) {
	out, err := sys.weierstrassReduce()
	if err != nil {
		return nil, err
	}
	if n, _, _ := out.Dims(); n == 0 {
		_, m, p := sys.Dims()
		if err := storableStaticGain("descriptor has no dynamic states", p, m); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (sys *System) weierstrassReduce() (*System, error) {
	out, poly, err := sys.weierstrassReduceParts()
	if err == nil && poly != nil {
		return nil, fmt.Errorf("descriptor has impulsive modes: %w", ErrImproperModel)
	}
	return out, err
}

// weierstrassReduceParts is weierstrassReduce keeping the polynomial part:
// poly[k-1] is the p×m coefficient of s^k, −C∞·N^k·A∞⁻¹B∞, with entries at
// the rounding level of algebraicTerms zeroed; poly is nil for a proper
// model. Impulsive internal-delay channels return ErrImproperModel. Terms
// that the staircase's own loss of accuracy could have left, or that miss the
// response, are dropped when the model matches the response without them.
func (sys *System) weierstrassReduceParts() (*System, []*mat.Dense, error) {
	if bp, ok := newBalancedPencil(sys.A, sys.E, sys.n()); ok && !bp.lossy {
		scaled := sys.Copy()
		scaled.A, scaled.E = bp.a, bp.e
		if scalePencilIO(scaled, bp.lk, bp.rk) {
			sys = scaled
		}
	}
	n, m, p := sys.Dims()
	q := sys.internalDelayCount()
	mi, pi := max(m+q, 1), max(p+q, 1)
	bAug, cAug, dAug := newDense(n, mi), newDense(pi, n), newDense(pi, mi)
	if m > 0 {
		setBlock(bAug, 0, 0, sys.B)
	}
	if p > 0 {
		setBlock(cAug, 0, 0, sys.C)
	}
	if p > 0 && m > 0 {
		setBlock(dAug, 0, 0, sys.D)
	}
	if q > 0 {
		setBlock(bAug, 0, m, sys.LFT.B2)
		setBlock(cAug, p, 0, sys.LFT.C2)
		setBlock(dAug, p, m, sys.LFT.D22)
		if p > 0 {
			setBlock(dAug, 0, m, sys.LFT.D12)
		}
		if m > 0 {
			setBlock(dAug, p, 0, sys.LFT.D21)
		}
	}

	a, e, qd, zd, nf, loss, ok := deflateInfinite(sys.A, sys.E)
	if !ok {
		return nil, nil, fmt.Errorf("singular pencil sE-A: %w", ErrDescriptorSingular)
	}
	all := func(_, _, _ float64) bool { return true }
	s, t, vsl, vsr, _, recip, err := deflatedSchur(a, e, qd, zd, nf, all, true)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %w", ErrDescriptorSingular, err)
	}
	ni := n - nf
	S, T, Z := mat.NewDense(n, n, s), mat.NewDense(n, n, t), mat.NewDense(n, n, vsr)
	var bq, cz mat.Dense
	bq.Mul(mat.NewDense(n, n, vsl).T(), bAug)
	cz.Mul(cAug, Z)
	clearRounding(S, mat.Norm(sys.A, 2))
	clearRounding(T, mat.Norm(sys.E, 2))
	b1, c2 := subDense(&bq, 0, 0, nf, mi), subDense(&cz, 0, nf, pi, ni)
	if nf > 0 && ni > 0 {
		r, l := denseCopy(subDense(S, 0, nf, nf, ni)), denseCopy(subDense(T, 0, nf, nf, ni))
		r.Scale(-1, r)
		l.Scale(-1, l)
		// A pole near infinity makes Dtgsyl perturb the blocks, as it reports.
		scale, _ := qzSylvester(n, nf, recip, s, t, r.RawMatrix().Data, l.RawMatrix().Data)
		if scale == 0 {
			return nil, nil, fmt.Errorf("Weierstrass decoupling failed: %w", ErrDescriptorSingular)
		}
		r.Scale(1/scale, r)
		l.Scale(1/scale, l)
		var lb, cr mat.Dense
		lb.Mul(l, subDense(&bq, nf, 0, ni, mi))
		b1.Sub(b1, &lb)
		cr.Mul(subDense(&cz, 0, 0, pi, nf), r)
		c2.Add(c2, &cr)
	}
	for j := range mi {
		clearRounding(bq.Slice(0, n, j, j+1).(*mat.Dense), mat.Norm(bAug.ColView(j), 2))
	}
	for i := range pi {
		clearRounding(cz.Slice(i, i+1, 0, n).(*mat.Dense), mat.Norm(cAug.RowView(i), 2))
	}

	var poly []*mat.Dense
	marginal := false
	if ni > 0 {
		var lu mat.LU
		var b, nilpotent, cb mat.Dense
		s22 := subDense(S, nf, nf, ni, ni)
		lu.Factorize(s22)
		if luNearSingular(&lu) || lu.SolveTo(&b, false, subDense(&bq, nf, 0, ni, mi)) != nil ||
			lu.SolveTo(&nilpotent, false, subDense(T, nf, nf, ni, ni)) != nil {
			return nil, nil, fmt.Errorf("singular pencil sE-A: %w", ErrDescriptorSingular)
		}
		cScale, bScale, rel := denseNorm(cAug), denseNorm(bAug)/denseNorm(s22), 1e3*float64(n)*eps()
		terms, tols := algebraicTerms(c2, &nilpotent, &b, cScale, bScale, rel, 1)
		if algebraicPolyTerms(terms, tols, pi, mi) != nil {
			_, wide := algebraicTerms(c2, &nilpotent, &b, cScale, bScale, rel, loss)
			marginal = algebraicPolyTerms(terms, wide, pi, mi) == nil
			if q > 0 && !marginal {
				return nil, nil, fmt.Errorf("descriptor has impulsive modes: %w", ErrImproperModel)
			}
			poly = algebraicPolyTerms(terms, tols, p, m)
		}
		cb.Mul(c2, &b)
		dAug.Sub(dAug, &cb)
	}

	out := sys.Copy()
	out.E = nil
	out.StateName = nil
	out.D = subDense(dAug, 0, 0, p, m)
	out.A, out.B, out.C = newDense(nf, nf), newDense(nf, m), subDense(&cz, 0, 0, p, nf)
	bRed := newDense(nf, mi)
	if nf > 0 {
		var lu mat.LU
		lu.Factorize(subDense(T, 0, 0, nf, nf))
		if fullRankSolve(&lu, out.A, subDense(S, 0, 0, nf, nf)) != nil || fullRankSolve(&lu, bRed, b1) != nil {
			return nil, nil, fmt.Errorf("slow subsystem: %w", ErrDescriptorSingular)
		}
		out.B = subDense(bRed, 0, 0, nf, m)
	}
	if q > 0 {
		out.LFT.B2, out.LFT.C2 = subDense(bRed, 0, m, nf, q), subDense(&cz, p, 0, q, nf)
		out.LFT.D12 = subDense(dAug, 0, m, p, q)
		out.LFT.D21 = subDense(dAug, p, 0, q, m)
		out.LFT.D22 = subDense(dAug, p, m, q, q)
	}
	if poly != nil && q > 0 {
		return out, nil, nil
	}
	if poly != nil && (marginal || !sys.reductionVerified(out, poly)) {
		if proper := absorbPolynomial(out, poly); proper != nil && sys.reductionVerified(proper, nil) {
			return proper, nil, nil
		}
	}
	return out, poly, nil
}

// clearRounding zeroes the off-diagonal entries of m that an orthogonal
// transformation of data of the given norm leaves for zeros. A hidden mode
// would otherwise show through them.
func clearRounding(m *mat.Dense, norm float64) {
	r, c := m.Dims()
	tol := float64(max(r, c)) * eps() * norm
	for i := range r {
		for j := range c {
			if (i != j || r != c) && math.Abs(m.At(i, j)) <= tol {
				m.Set(i, j, 0)
			}
		}
	}
}

// absorbPolynomial returns the proper sys whose fast modes stand in for the
// terms poly[k-1]·sᵏ at frequencies below them: with C·X = poly[k-1] and
// Aᵏ⁺¹·(sI−A)⁻¹ = sᵏ⁺¹·(sI−A)⁻¹ − Σ sʲ·Aᵏ⁻ʲ, C·X·sᵏ is
// −C·(sI−A)⁻¹·Aᵏ⁺¹·X − Σ_{j<k} sʲ·C·Aᵏ⁻ʲ·X up to sᵏ⁺¹·C·(sI−A)⁻¹·X. The
// staircase leaves such terms when a finite pole lies near the infinite ones.
func absorbPolynomial(sys *System, poly []*mat.Dense) *System {
	n, m, p := sys.Dims()
	out := sys.Copy()
	if n == 0 {
		return out
	}
	rest := make([]*mat.Dense, len(poly)+1)
	rest[0] = out.D
	for k, t := range poly {
		rest[k+1] = denseCopy(t)
	}
	var ca mat.Dense
	ca.Mul(sys.C, sys.A)
	var svd mat.SVD
	if !svd.Factorize(&ca, mat.SVDThin) {
		return nil
	}
	rank := svd.Rank(float64(max(n, p)) * eps())
	if rank == 0 {
		return out
	}
	for k := len(poly); k > 0; k-- {
		x := newDense(n, m)
		svd.SolveTo(x, rest[k], rank)
		x = mulDense(sys.A, x)
		for j := k - 1; j >= 0; j-- {
			x = mulDense(sys.A, x)
			var t mat.Dense
			t.Mul(sys.C, x)
			rest[j].Sub(rest[j], &t)
		}
		out.B.Sub(out.B, mulDense(sys.A, x))
	}
	return out
}

// algebraicTerms returns the terms c·N^k·b, k ≥ 1, of the algebraic part
// and, for each, the level tol up to which it is rounding: rel (1e3·n·ε)
// times a first-order bound of the change of c·N^k·b under relative
// perturbations of c and b, blur·(‖c·N^k‖·‖b‖ + ‖c‖·‖N^k·b‖), plus of N,
// ‖N‖·Σ_j ‖c·N^j‖·‖N^(k−1−j)·b‖. blur is the staircase leak (see
// weierstrassReduceParts), which leaves rounding in the components of b
// (Qᵀ·B) a proper chain does not drive. The bound uses the actual
// vectors, not ‖c‖·‖N‖^k·‖b‖, which for a non-normal N exceeds a real
// s^k term by orders of magnitude. cScale and bScale are the data scales
// of c and b, ‖C‖ and ‖B‖/‖A∞‖, floors of ‖c‖ and ‖b‖: an impulsive mode
// that is unobservable or uncontrollable leaves c or b at rounding level,
// which must not set the bound itself.
func algebraicTerms(c, nilpotent, b *mat.Dense, cScale, bScale, rel, blur float64) (terms []*mat.Dense, tols []float64) {
	ni, _ := nilpotent.Dims()
	if ni < 2 {
		return nil, nil
	}
	left, right := make([]float64, ni), make([]float64, ni)
	l, r := mat.DenseCopyOf(c), mat.DenseCopyOf(b)
	left[0], right[0] = denseNorm(l), denseNorm(r)
	terms = make([]*mat.Dense, ni-1)
	var next mat.Dense
	for k := 1; k < ni; k++ {
		next.Mul(l, nilpotent)
		l.Copy(&next)
		next.Reset()
		next.Mul(nilpotent, r)
		r.Copy(&next)
		next.Reset()
		left[k], right[k] = denseNorm(l), denseNorm(r)
		terms[k-1] = new(mat.Dense)
		terms[k-1].Mul(c, r)
	}
	nNorm := denseNorm(nilpotent)
	cn, bn := max(left[0], cScale), max(right[0], bScale)
	tols = make([]float64, ni-1)
	for k := 1; k < ni; k++ {
		cross := 0.0
		for j := range k {
			cross += left[j] * right[k-1-j]
		}
		tols[k-1] = rel * (blur*(left[k]*bn+cn*right[k]) + nNorm*cross)
	}
	return terms, tols
}

// algebraicPolyTerms returns −c·N^k·b, k ≥ 1, restricted to its leading
// p×m block, up to the last term above its algebraicTerms tol; entries
// at most tol are zeroed, so the polynomial carries no leaked rounding
// the static decision discards. It returns nil when every term vanishes.
func algebraicPolyTerms(terms []*mat.Dense, tols []float64, p, m int) []*mat.Dense {
	if p == 0 || m == 0 {
		return nil
	}
	var poly []*mat.Dense
	last := 0
	for k, term := range terms {
		coef := mat.NewDense(p, m, nil)
		nonzero := false
		for i := range p {
			for j := range m {
				if x := term.At(i, j); math.Abs(x) > tols[k] {
					coef.Set(i, j, -x)
					nonzero = true
				}
			}
		}
		poly = append(poly, coef)
		if nonzero {
			last = k + 1
		}
	}
	if last == 0 {
		return nil
	}
	return poly[:last]
}

func subDense(m *mat.Dense, r0, c0, rows, cols int) *mat.Dense {
	if rows == 0 || cols == 0 {
		return newDense(rows, cols)
	}
	return extractBlock(m, r0, c0, rows, cols)
}

func allFiniteComplex(z []complex128) bool {
	return !slices.ContainsFunc(z, func(v complex128) bool { return cmplx.IsNaN(v) || cmplx.IsInf(v) })
}
