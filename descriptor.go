package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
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
	// polesLegacy takes an explicit A's eigenvalues from mat.Eigen and a
	// pencil's from QZ, both as stored, as the time responses do (see
	// timeResponsePoles).
	polesLegacy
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
		gp := generalizedPoles
		if src != polesBalanced {
			gp = storedGeneralizedPoles
		}
		poles, err := gp(A, p.E, n)
		if src == polesBalanced && !allFiniteComplex(poles) {
			return nil, fmt.Errorf("%s: descriptor pole outside float64 range: %w", op, ErrOverflow)
		}
		if err != nil {
			return poles, fmt.Errorf("%s: %w", op, err)
		}
		return poles, nil
	}
	if src == polesLegacy {
		var eig mat.Eigen
		if !eig.Factorize(A, mat.EigenNone) {
			return nil, fmt.Errorf("%s: eigenvalue decomposition failed to converge: %w", op, ErrSchurFailed)
		}
		return eig.Values(nil), nil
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
			poles, err = p.polesEigen(op, A, n, polesLegacy)
			if err != nil {
				return nil, err
			}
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
	out, _, err := sys.explicitForm(context)
	if errors.Is(err, ErrDescriptorSingular) {
		return nil, fmt.Errorf("%w: %w", ErrDescriptorUnsupported, err)
	}
	return out, err
}

func normCondError(context string, cond float64) error {
	return fmt.Errorf("%s: cond(E) ≈ %.3g exceeds %.3g: %w: %w",
		context, cond, normDescriptorCondLimit, ErrDescriptorUnsupported, ErrDescriptorSingular)
}

// balancedExplicitForm returns (E⁻¹A, E⁻¹B·2ᵏ, C·2⁻ᵏ, D) and k for an E⁻¹B
// that overflows unscaled; the power-of-two state scaling x̄ = 2ᵏ·x keeps
// the transfer function exactly and balances the exponents of the input and
// output maps.
func balancedExplicitForm(sys *System, context string) (*System, int, error) {
	if sys.LFT != nil {
		return nil, 0, fmt.Errorf("%s: E⁻¹B overflows: %w", context, ErrOverflow)
	}
	B, eB := pow2Scaled(sys.B)
	scaled := *sys
	scaled.B = B
	out, err := scaled.foldExplicit(context)
	if err != nil {
		return nil, 0, err
	}
	_, eY := math.Frexp(maxAbsDense(out.B))
	_, eC := math.Frexp(maxAbsDense(out.C))
	s := (eC + eB - eY) / 2
	out.B.Apply(func(_, _ int, v float64) float64 { return math.Ldexp(v, s) }, out.B)
	if !out.C.IsEmpty() {
		out.C.Apply(func(_, _ int, v float64) float64 { return math.Ldexp(v, eB-s) }, out.C)
	}
	if err := finiteDense(context, "E⁻¹B", out.B, ErrOverflow); err != nil {
		return nil, 0, err
	}
	if err := finiteDense(context, "C", out.C, ErrOverflow); err != nil {
		return nil, 0, err
	}
	return out, s - eB, nil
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
// leaving out the infinite ones as MATLAB pole does. A nonsingular E (MATLAB
// rank) has no infinite eigenvalue: one with β = 0
// is a stiff finite pole (fullRankPoles). For a singular E of rank r the
// n − r eigenvalues of least |β|/|α| of the whole-pencil QZ are infinite
// when a gap separates them (leastRatioInfTol), no large one remains and
// the pencil has index 1 (pencilIndexOne): a chain of length k has k
// infinite eigenvalues but lowers rank(E) by one. When E has a stiff
// singular value just above the rounding this is the classification,
// with β = 0 alone infinite if no gap shows or the pencil has index ≥ 2:
// its chain members QZ leaves at |β|/|α| ~ ε^(1/k), above the stiff finite pole's.
// Otherwise the infinite structure is deflated first (deflateInfinite),
// since QZ resolves an infinite Jordan chain of length k only to
// |β|/|α| ~ ε^(1/k), and the poles are the QZ eigenvalues of the finite
// block. When the deflation is ambiguous, |β| ≤ 100·n·ε·|α|·‖E‖/‖A‖ is
// infinite, and a large remaining pole is dropped as well when
// certifyFiniteRetained proves it one of the n − rank(E) infinite
// eigenvalues of an index-1 pencil; one it cannot classify is kept.
//
// QZ is backward stable only in norm, so a pencil graded over many decades
// can have its small poles misplaced by ε·‖A‖, and the rank floor of a
// stored E graded so can drop O(1) poles as infinite. Unless DGGBAL leaves
// the pencil unscaled, the classification is repeated on the power-of-two
// balanced pencil (an exact equivalence, balancedPencil), its rank floor
// measured there, and a finite pole whose QZ block of T is within
// 4(n+5)ε·‖Ê‖F, the rounding bar of IsStable and Nyquist, is infinite as
// well (dropNearInfinite), so their verdicts on the set hold within it. The
// stored set is returned with nil when its poles are backward stable
// (backwardError) in both the stored and the balanced coordinates and it
// has at least as many as the balanced set; otherwise the balanced set is,
// when its poles are backward stable. When neither set is, the one of least
// backward error is returned with ErrAccuracyUnverified (agreement of two
// uncertified sets certifies neither), as is the stored set when the
// balancing cannot be applied exactly.
func generalizedPoles(A, E *mat.Dense, n int) ([]complex128, error) {
	poles, err := storedGeneralizedPoles(A, E, n)
	if err != nil {
		return nil, err
	}
	bp, ok := newBalancedPencil(A, E, n)
	if !ok {
		return poles, nil
	}
	if bp.lossy {
		return poles, fmt.Errorf("pencil spans more than the floating-point range after balancing: %w", ErrAccuracyUnverified)
	}
	bal, qz, berr := pencilPoles(bp.a, bp.e, n)
	if berr == nil {
		bal = dropNearInfinite(bal, qz, n, 4*float64(n+5)*eps()*mat.Norm(bp.e, 2))
	}
	eta := bp.backwardError(poles)
	if eta <= bp.tol && (berr != nil || len(poles) >= len(bal)) {
		return poles, nil
	}
	if berr != nil {
		return poles, fmt.Errorf("pencil poles not backward stable and the balanced pencil yields no set: %w", ErrAccuracyUnverified)
	}
	beta := bp.backwardError(bal)
	switch {
	case beta <= bp.tol:
		return bal, nil
	case beta < eta:
		poles = bal
	}
	return poles, fmt.Errorf("pencil poles not certified in the stored or the balanced scaling: %w", ErrAccuracyUnverified)
}

// dropNearInfinite removes from poles those equal to the eigenvalue of a
// diagonal block of the QZ triangular factor T whose Frobenius norm,
// cumulated in increasing order, stays within budget: clearing those blocks
// makes them infinite at that cost to E. A complex pair goes as one block.
// Poles of a deflated block (qz.whole false) are kept.
func dropNearInfinite(poles []complex128, qz pencilQZ, n int, budget float64) []complex128 {
	if !qz.whole {
		return poles
	}
	type blk struct {
		i, sz int
		cost  float64
	}
	var bl []blk
	for i := 0; i < n; i++ {
		if qz.alphai[i] > 0 && i+1 < n {
			c := math.Hypot(qz.t[i*n+i], math.Hypot(qz.t[i*n+i+1], qz.t[(i+1)*n+i+1]))
			bl = append(bl, blk{i, 2, c})
			i++
			continue
		}
		bl = append(bl, blk{i, 1, math.Abs(qz.t[i*n+i])})
	}
	slices.SortStableFunc(bl, func(a, b blk) int { return cmp.Compare(a.cost, b.cost) })
	used := make([]bool, len(poles))
	take := func(j int) bool {
		v := complex(qz.alphar[j]/qz.beta[j], qz.alphai[j]/qz.beta[j])
		for k, p := range poles {
			if !used[k] && p == v {
				used[k] = true
				return true
			}
		}
		return false
	}
	spent := 0.0
	dropped := false
	for _, b := range bl {
		next := math.Hypot(spent, b.cost)
		if next > budget {
			break
		}
		snapshot := slices.Clone(used)
		ok := take(b.i)
		if b.sz == 2 {
			ok = ok && take(b.i+1)
		}
		if !ok {
			copy(used, snapshot)
			continue
		}
		spent, dropped = next, true
	}
	if !dropped {
		return poles
	}
	out := make([]complex128, 0, len(poles))
	for k, p := range poles {
		if !used[k] {
			out = append(out, p)
		}
	}
	return out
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

// newBalancedPencil returns the balanced pencil of (A, E), ok false when
// every scale factor is 1.
func newBalancedPencil(A, E *mat.Dense, n int) (*balancedPencil, bool) {
	if n < 2 {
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

// backwardError returns the largest over poles λ of the normwise backward
// error ‖(λE − A)x‖/((‖A‖F + |λ|‖E‖F)‖x‖) in the stored and in the balanced
// coordinates, an upper bound for any x (minResidual).
func (bp *balancedPencil) backwardError(poles []complex128) float64 {
	n, _ := bp.A.Dims()
	ws := newMinResidualWork(n)
	normA, normE := mat.Norm(bp.A, 2), mat.Norm(bp.E, 2)
	norma, norme := mat.Norm(bp.a, 2), mat.Norm(bp.e, 2)
	worst := 0.0
	for _, lam := range poles {
		worst = math.Max(worst, ws.minResidual(bp.a, bp.e, lam)/(norma+cmplx.Abs(lam)*norme))
		worst = math.Max(worst, ws.minResidual(bp.A, bp.E, lam)/(normA+cmplx.Abs(lam)*normE))
	}
	return worst
}

type minResidualWork struct {
	m, lu, luh, x []complex128
	piv, pivh     []int
}

func newMinResidualWork(n int) *minResidualWork {
	return &minResidualWork{m: make([]complex128, n*n), lu: make([]complex128, n*n), luh: make([]complex128, n*n),
		x: make([]complex128, n), piv: make([]int, n), pivh: make([]int, n)}
}

// minResidual returns ‖Mx‖₂/‖x‖₂ for M = λE − A and x three steps of
// inverse iteration on MᴴM, an upper bound for σmin(M) near it; 0 when M
// has an exactly zero pivot or the iteration overflows (M singular in
// floating point).
func (w *minResidualWork) minResidual(A, E *mat.Dense, lam complex128) float64 {
	n := len(w.x)
	ar, er := A.RawMatrix(), E.RawMatrix()
	for i := range n {
		for j := range n {
			v := lam*complex(er.Data[i*er.Stride+j], 0) - complex(ar.Data[i*ar.Stride+j], 0)
			w.m[i*n+j], w.lu[i*n+j], w.luh[j*n+i] = v, v, cmplx.Conj(v)
		}
	}
	if !cLUFactor(w.lu, w.piv, n) || !cLUFactor(w.luh, w.pivh, n) {
		return 0
	}
	x := w.x
	for i := range x {
		x[i] = complex(1+float64(i)/float64(n), 0)
	}
	for range 3 {
		for _, f := range [2]struct {
			lu  []complex128
			piv []int
		}{{w.luh, w.pivh}, {w.lu, w.piv}} {
			cLUSolve(f.lu, f.piv, x, n, 1)
			s := 0.0
			for _, v := range x {
				s = math.Max(s, cmplx.Abs(v))
			}
			if math.IsInf(s, 0) || math.IsNaN(s) || s == 0 {
				return 0
			}
			for i := range x {
				x[i] /= complex(s, 0)
			}
		}
	}
	var r, nx float64
	for i := range n {
		var v complex128
		for j := range n {
			v += w.m[i*n+j] * x[j]
		}
		r = math.Hypot(r, cmplx.Abs(v))
		nx = math.Hypot(nx, cmplx.Abs(x[i]))
	}
	return r / nx
}

func storedGeneralizedPoles(A, E *mat.Dense, n int) ([]complex128, error) {
	poles, _, err := pencilPoles(A, E, n)
	return poles, err
}

// pencilQZ is the whole-pencil QZ from which pencilPoles classifies; whole
// is set when the poles are its eigenvalues (α_r + iα_i)/β, not those of a
// deflated block, with possibly the fold values of fullRankPoles appended.
type pencilQZ struct {
	alphar, alphai, beta, t []float64
	whole                   bool
}

// pencilPoles is storedGeneralizedPoles also returning the QZ it ran.
func pencilPoles(A, E *mat.Dense, n int) ([]complex128, pencilQZ, error) {
	aRaw, eRaw := A.RawMatrix(), E.RawMatrix()
	alphar, alphai, beta, t, ok := qzSchurT(n, aRaw.Data, aRaw.Stride, eRaw.Data, eRaw.Stride)
	if !ok {
		return nil, pencilQZ{}, fmt.Errorf("generalized eigenvalue decomposition failed: %w", ErrSchurFailed)
	}
	poles, deflated, err := classifyPencilPoles(A, E, n, alphar, alphai, beta)
	return poles, pencilQZ{alphar: alphar, alphai: alphai, beta: beta, t: t, whole: !deflated}, err
}

func classifyPencilPoles(A, E *mat.Dense, n int, alphar, alphai, beta []float64) (poles []complex128, deflated bool, err error) {
	eRaw := E.RawMatrix()
	normA, normE := mat.Norm(A, 2), mat.Norm(E, 2)
	if n == 0 || clearlyNonsingular(eRaw.Data, eRaw.Stride, n, make([]float64, n*n), qzInfiniteGap*1e3*float64(n)*eps()*normE) {
		return fullRankPoles(A, E, alphar, alphai, beta), false, nil
	}
	var svd mat.SVD
	if svd.Factorize(E, mat.SVDNone) {
		sv := svd.Values(nil)
		r, stiff, _ := descriptorRank(sv, sv[0], n, true)
		if r == n {
			return fullRankPoles(A, E, alphar, alphai, beta), false, nil
		}
		margin := 0.0
		if stiff {
			margin = sv[r-1] / (float64(n) * eps() * sv[0])
		}
		tol, sep := leastRatioInfTol(alphar, alphai, beta, n-r, margin)
		if stiff {
			if _, index1 := pencilIndexOne(A, E, n, normA); !index1 {
				tol = 0
			}
			return finitePoles(alphar, alphai, beta, tol), false, nil
		}
		if sep && !largeRetained(alphar, alphai, beta, tol, qzInfiniteTol(qzLargeRatio, normA, normE)) {
			if _, index1 := pencilIndexOne(A, E, n, normA); index1 {
				return finitePoles(alphar, alphai, beta, tol), false, nil
			}
		}
	}
	if a, e, _, _, nf, stiff, _, _, _, ok := deflateInfinite(A, E, false); ok && !stiff {
		ad, ed := a.RawMatrix(), e.RawMatrix()
		poles, err := qzFinitePoles(nf, ad.Data, ad.Stride, ed.Data, ed.Stride, 0)
		return poles, true, err
	}
	infTol := qzInfiniteTol(100*float64(n)*eps(), normA, normE)
	if tol := finitePoleInfTol(A, E, n, alphar, alphai, beta, infTol, normA, normE); tol > 0 {
		infTol = tol
	}
	return finitePoles(alphar, alphai, beta, infTol), false, nil
}

// largeRetained reports whether an eigenvalue that infTol keeps is large,
// |β| ≤ largeTol·|α|, a possible member of an infinite Jordan chain.
func largeRetained(alphar, alphai, beta []float64, infTol, largeTol float64) bool {
	for i := range beta {
		if !qzInfinite(alphar[i], alphai[i], beta[i], infTol) && qzInfinite(alphar[i], alphai[i], beta[i], largeTol) {
			return true
		}
	}
	return false
}

// leastRatioInfTol returns the |β|/|α| bound that selects the d
// eigenvalues of least |β|/|α| as infinite, and whether a factor
// stiffRatioGap separates them from the rest (marginalRatioGap when the
// stiff singular value of E lies within stiffMarginal of the rounding
// n·ε·σ₁(E), margin their ratio); without one the bound is 0, so only
// β = 0 is infinite. An index-1 pencil has exactly d = n − rank(E)
// infinite eigenvalues, and QZ on the whole pencil resolves a stiff finite
// one better than the staircase, whose deflated blocks can mix it with the
// null space of E.
func leastRatioInfTol(alphar, alphai, beta []float64, d int, margin float64) (float64, bool) {
	n := len(beta)
	if d == 0 {
		return 0, true
	}
	gap := stiffRatioGap
	if margin > 0 && margin < stiffMarginal {
		gap = marginalRatioGap
	}
	ratio := make([]float64, n)
	for i := range n {
		ratio[i] = math.Abs(beta[i]) / math.Hypot(alphar[i], alphai[i])
	}
	slices.Sort(ratio)
	if d < n && !(ratio[d] > gap*ratio[d-1]) {
		return 0, false
	}
	return ratio[d-1] * math.Sqrt(gap), true
}

// stiffRatioGap is the least factor between the |β|/|α| of a stiff finite
// eigenvalue and of the infinite ones for leastRatioInfTol to tell them
// apart; marginalRatioGap applies when the stiff singular value of E is
// within stiffMarginal of the rounding, where platform rounding can swap
// the two.
const (
	stiffRatioGap    = 10.0
	marginalRatioGap = 100.0
	stiffMarginal    = 100.0
)

func qzFinitePoles(n int, a []float64, lda int, e []float64, lde int, infTol float64) ([]complex128, error) {
	alphar, alphai, beta, ok := qzEigenvalues(n, a, lda, e, lde)
	if !ok {
		return nil, fmt.Errorf("generalized eigenvalue decomposition failed: %w", ErrSchurFailed)
	}
	return finitePoles(alphar, alphai, beta, infTol), nil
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

// finitePoleInfTol returns the |β|/|α| bound of certifyFiniteRetained when
// an eigenvalue that infTol keeps is large and certified infinite, else 0.
func finitePoleInfTol(A, E *mat.Dense, n int, alphar, alphai, beta []float64, infTol, normA, normE float64) float64 {
	largeTol := qzInfiniteTol(qzLargeRatio, normA, normE)
	large := false
	ninf := 0
	for i := range n {
		switch {
		case qzInfinite(alphar[i], alphai[i], beta[i], infTol):
			ninf++
		case qzInfinite(alphar[i], alphai[i], beta[i], largeTol):
			large = true
		}
	}
	if !large {
		return 0
	}
	buf := make([]float64, 3*n)
	ar, ai, b := buf[:n], buf[n:2*n], buf[2*n:]
	front, back := 0, n-ninf
	for i := range n {
		j := front
		if qzInfinite(alphar[i], alphai[i], beta[i], infTol) {
			j = back
			back++
		} else {
			front++
		}
		ar[j], ai[j], b[j] = alphar[i], alphai[i], beta[i]
	}
	tol, err := certifyFiniteRetained(A, E, n, n-ninf, ninf, ar, ai, b, largeTol, normA)
	if err != nil {
		return 0
	}
	return tol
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
	out, reduced, _, err = conversionStandardFormScaled(sys, context)
	return out, reduced, err
}

// conversionStandardFormScaled is conversionStandardForm also returning the
// exponent k of the state scaling x̄ = 2ᵏ·x of an unreduced result.
func conversionStandardFormScaled(sys *System, context string) (out *System, reduced bool, k int, err error) {
	if !sys.IsDescriptor() {
		return sys, false, 0, nil
	}
	explicit, k, err := sys.explicitForm(context)
	if err == nil {
		return explicit, false, k, nil
	}
	if !errors.Is(err, ErrDescriptorSingular) {
		return nil, false, 0, err
	}
	out, err = sys.properExplicitForm()
	if err != nil {
		return nil, false, 0, fmt.Errorf("%s: %w: %w", context, ErrDescriptorUnsupported, err)
	}
	return out, true, 0, nil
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

// timeResponseFormScaled also returns the exponent k of the state scaling
// x̄ = 2ᵏ·x. free indicates a response with no external drive.
func (sys *System) timeResponseFormScaled(x0 *mat.VecDense, free bool) (*System, *mat.VecDense, bool, int, error) {
	n, _, _ := sys.Dims()
	if x0 != nil && x0.Len() != n {
		return nil, nil, false, 0, fmt.Errorf("x0 length %d != state dimension %d: %w", x0.Len(), n, ErrDimensionMismatch)
	}
	sys, err := sys.splitIODelayForInitialState(x0)
	if err != nil {
		return nil, nil, false, 0, err
	}
	if !sys.IsDescriptor() {
		return sys, x0, false, 0, nil
	}
	explicit, k, err := sys.explicitForState("explicit form", x0, false)
	// An unused input must not force a growing free state out of range.
	// Only discard it after establishing full rank. Keep B₂ for feedback.
	if free && explicit != nil && (k != 0 || err != nil) && !allZeroDense(sys.B) {
		unforced := *sys
		_, m, _ := sys.Dims()
		unforced.B = mat.NewDense(n, m, nil)
		sys = &unforced
		explicit, k, err = sys.explicitForState("explicit form", x0, false)
	}
	if explicit != nil && (err == nil || errors.Is(err, ErrAccuracyUnverified)) {
		x, xerr := scaledInitialState(x0, k)
		if xerr != nil {
			return nil, nil, false, 0, xerr
		}
		if k < 0 && x0 != nil {
			for i := range x0.Len() {
				if math.Ldexp(x.AtVec(i), -k) != x0.AtVec(i) {
					err = fmt.Errorf("explicit form: scaling rounded x0[%d]: %w", i, ErrAccuracyUnverified)
					break
				}
			}
		}
		if k == 0 && err == nil {
			if out, xt, ok := separatedTimeFold(sys, explicit, x); ok {
				return out, xt, false, 0, nil
			}
		}
		return explicit, x, false, k, err
	}
	if !errors.Is(err, ErrDescriptorSingular) {
		return nil, nil, false, 0, err
	}
	if x0 != nil && !allZeroVec(x0) {
		return nil, nil, false, 0, fmt.Errorf("%w: %w", ErrDescriptorInitialState, ErrDescriptorSingular)
	}
	reduced, err := sys.properExplicitForm()
	if err != nil {
		return nil, nil, false, 0, err
	}
	return reduced, nil, true, 0, nil
}

// scaledInitialState returns x0·2ᵏ, x0 itself for k = 0 or a nil x0, and
// ErrOverflow when an entry leaves float64 range.
func scaledInitialState(x0 *mat.VecDense, k int) (*mat.VecDense, error) {
	if x0 == nil || k == 0 {
		return x0, nil
	}
	out := mat.NewVecDense(x0.Len(), nil)
	for i := range x0.Len() {
		v := math.Ldexp(x0.AtVec(i), k)
		if !isFinite(v) {
			return nil, fmt.Errorf("x0[%d]·2^%d is %g in the balanced explicit form: %w", i, k, v, ErrOverflow)
		}
		out.SetVec(i, v)
	}
	return out, nil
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
// decides by the same test. Entries of E_∞ below the finite/infinite
// threshold are rounding noise and are zeroed so index-1 parts give N = 0
// exactly. QZ resolves an infinite Jordan chain
// only to |β|/|α| ~ ε^(1/k); when it fails, keeps a large eigenvalue,
// keeps more than rank(E) (the most a regular pencil has finite) or the
// pencil has index ≥ 2 (fewer than rank(E) finite, pencilIndexOne), and the
// staircase (deflateInfinite) counts the finite ones differently, the
// split is taken from the deflated pencil instead; an index ≥ 2 pencil
// whose QZ split keeps rank(E) or more finite and that the staircase
// cannot resolve returns ErrDescriptorSingular. Internal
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
// the rounding level of algebraicPartStatic zeroed; poly is nil for a proper
// model. Impulsive internal-delay channels return ErrImproperModel. Terms
// c·N^k·b above the rounding level of both algebraicTerms and
// algebraicNormTols but within the widened level of the staircase (blur,
// leak and egap of deflateInfinite) are real only when sTermsStable: a
// finite pole near ∞ beside the chain, or ill-conditioned A row blocks,
// leave rounding there that ε-perturbed coefficients change at first order.
// Such terms that are not real, and terms above the widened level that
// absorbStiffLeak explains with more equations than unknowns and
// sTermsStable finds not real, are a residue the split moved from finite
// poles near ∞: when every one of them moves alike under sTermsStable's
// perturbation (leakDriftShared), they are absorbed back before
// reductionMatches confirms the reduction. Absorbed terms above the
// widened level leave a second-order remainder of the residue (a pole of
// E singular value 1e-9 relative: 3e-9 at the data scale, above
// reductionMatchTol); the absorbed reduction then stands when its refit
// to the pencil samples matches them and it missed them by at most
// refitRefuted (refitFromPencil): the fit that explained the terms kept
// the poles and the proper structure. Beside an index ≥ 2 chain an
// improper split is checked against the pencil samples
// (refitPolyFromPencil), and a stiff improper chain split that misses the
// data-scale points of reductionPolyMatches stands when its refit at the
// same degree matches the samples (refitPolyKeepDegree). A proper or
// improper split beside such a chain that the pencil samples refute with no
// refit, that the low-frequency pencil solves refute, or that no pencil
// solve can check (reductionRefutedBelow), fails closed.
func (sys *System) weierstrassReduceParts() (*System, []*mat.Dense, error) {
	out, poly, _, _, err := sys.weierstrassReduceCore(false, false, true)
	return out, poly, err
}

// weierstrassReduceCore is weierstrassReduceParts; with probe it returns
// only the terms c·N^k·b of algebraicTerms (nil without a nilpotent part).
// nested skips chainSplitReproducible, for its own copies. With
// tryResplit, an index ≥ 2 pencil with a stiff E (or one the staircase of
// deflateInfinite cannot resolve) whose QZ split keeps fewer than rank(E)
// finite eigenvalues but another count than deflateStiffChain is split by
// deflateStiffChain instead, and resplit reports it: QZ smears a chain to
// |λ| ~ ε^(−1/k), where a finite pole small in E sits as well, and its
// count then keeps chain members and drops the pole. That split is checked
// as the one taken past the null space of E (verifyChain); the perturbed
// copies of sTermsStable and chainSplitReproducible split as it did.
func (sys *System) weierstrassReduceCore(probe, nested, tryResplit bool) (_ *System, _, _ []*mat.Dense, resplit bool, _ error) {
	n, m, p := sys.Dims()
	q := sys.internalDelayCount()
	mi, pi := max(m+q, 1), max(p+q, 1)
	var poly []*mat.Dense

	bAug := mat.NewDense(n, mi, nil)
	cAug := mat.NewDense(pi, n, nil)
	dAug := mat.NewDense(pi, mi, nil)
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

	s := make([]float64, n*n)
	t := make([]float64, n*n)
	tol := 100 * float64(n) * eps() * denseNorm(sys.E)
	finite := func(_, _, beta float64) bool { return math.Abs(beta) > tol }
	verifyChain := false
	d, index1, ratioTol, stiffSplit := weierstrassSplit(sys.A, sys.E, n)
	blurTol, stiffTol := 1.0, 1.0
	if stiffSplit {
		finite = func(ar, ai, beta float64) bool { return !qzInfinite(ar, ai, beta, ratioTol) }
	}

	alphar := make([]float64, n)
	alphai := make([]float64, n)
	beta := make([]float64, n)
	vsl := make([]float64, n*n)
	vsr := make([]float64, n*n)
	nf, recip, ok := orderedQZ(n, sys.A.RawMatrix(), sys.E.RawMatrix(), finite, s, t, vsl, vsr, alphar, alphai, beta)
	if !ok || nf > n-d || !index1 || !stiffSplit && largeRetained(alphar, alphai, beta, 0, qzInfiniteTol(qzLargeRatio, mat.Norm(sys.A, 2), mat.Norm(sys.E, 2))) {
		resolved := false
		a, e, qd, zd, nfd, stiff, leak, blur, egap, dok := deflateInfinite(sys.A, sys.E, true)
		all := func(_, _, _ float64) bool { return true }
		if dok && !stiff {
			resolved = ok && nfd == nf
			if !resolved {
				if sd, td, qs, zs, n1, rc, err := deflatedSchur(a, e, qd, zd, nfd, all, true); err == nil && n1 == nfd {
					s, t, vsl, vsr, nf, recip, ok, resolved = sd, td, qs, zs, nfd, rc, true, true
				}
			}
			if resolved {
				// leak multiplies worst-case turns of each level; the
				// rounding Qᵀ·B carries tracks its square root (empirical,
				// index-2..6 chain sweeps), unless the staircase rank was
				// itself decided within the leak.
				blurTol = max(blur, math.Sqrt(leak))
				stiffTol = egap
			}
		}
		if ok && !resolved && !index1 && nf >= n-d {
			// A stiff E stopped the staircase at its null space; past it
			// the split is checked against the pencil (verifyChain).
			if !dok || !stiff {
				return nil, nil, nil, resplit, errChainLeft
			}
			a, e, qd, zd, nfd, leak, blur, egap, dok = deflateStiffChain(sys.A, sys.E)
			if !dok {
				return nil, nil, nil, resplit, errChainLeft
			}
			sd, td, qs, zs, n1, rc, err := deflatedSchur(a, e, qd, zd, nfd, all, true)
			if err != nil || n1 != nfd {
				return nil, nil, nil, resplit, errChainLeft
			}
			s, t, vsl, vsr, nf, recip = sd, td, qs, zs, nfd, rc
			blurTol, stiffTol, verifyChain = max(blur, math.Sqrt(leak)), egap, true
		} else if tryResplit && q == 0 && ok && !resolved && !index1 && (!dok || stiff) {
			if a, e, qd, zd, nfd, leak, blur, egap, sok := deflateStiffChain(sys.A, sys.E); sok && nfd != nf {
				if sd, td, qs, zs, n1, rc, err := deflatedSchur(a, e, qd, zd, nfd, all, true); err == nil && n1 == nfd {
					s, t, vsl, vsr, nf, recip = sd, td, qs, zs, nfd, rc
					blurTol, stiffTol, verifyChain, resplit = max(blur, math.Sqrt(leak)), egap, true, true
				}
			}
		}
	}
	if !ok {
		return nil, nil, nil, resplit, fmt.Errorf("generalized Schur decomposition failed: %w", ErrDescriptorSingular)
	}
	ni := n - nf

	Q := mat.NewDense(n, n, vsl)
	Z := mat.NewDense(n, n, vsr)
	S := mat.NewDense(n, n, s)
	T := mat.NewDense(n, n, t)
	var bq, cz mat.Dense
	bq.Mul(Q.T(), bAug)
	cz.Mul(cAug, Z)

	b1 := extractBlock(&bq, 0, 0, nf, mi)
	c2 := extractBlock(&cz, 0, nf, pi, ni)
	cScale := denseNorm(cAug)
	if nf > 0 && ni > 0 {
		r := denseCopy(extractBlock(S, 0, nf, nf, ni))
		l := denseCopy(extractBlock(T, 0, nf, nf, ni))
		r.Scale(-1, r)
		l.Scale(-1, l)
		scale, ok := qzSylvester(n, nf, recip, s, t, r.RawMatrix().Data, l.RawMatrix().Data)
		if !ok || scale == 0 {
			return nil, nil, nil, resplit, fmt.Errorf("Weierstrass decoupling failed: %w", ErrDescriptorSingular)
		}
		r.Scale(1/scale, r)
		l.Scale(1/scale, l)
		var lb, cr mat.Dense
		lb.Mul(l, extractBlock(&bq, nf, 0, ni, mi))
		b1.Sub(b1, &lb)
		cr.Mul(extractBlock(&cz, 0, 0, pi, nf), r)
		c2.Add(c2, &cr)
	}

	dRed := mat.DenseCopyOf(dAug)
	confirm := false
	var leakTerms []*mat.Dense
	var leakTols []float64
	leakOnly := false
	var leakDrift []float64
	chain := false
	if ni > 0 {
		var lu mat.LU
		s22 := extractBlock(S, nf, nf, ni, ni)
		lu.Factorize(s22)
		if luNearSingular(&lu) {
			return nil, nil, nil, resplit, fmt.Errorf("singular pencil sE-A: %w", ErrDescriptorSingular)
		}
		bScale := denseNorm(bAug) / denseNorm(s22)
		var b, nilpotent mat.Dense
		if err := lu.SolveTo(&b, false, extractBlock(&bq, nf, 0, ni, mi)); err != nil {
			return nil, nil, nil, resplit, fmt.Errorf("singular pencil sE-A: %w", ErrDescriptorSingular)
		}
		if !index1 || ni != d {
			chain = true
			e22 := extractBlock(T, nf, nf, ni, ni)
			e22.Apply(func(_, _ int, v float64) float64 {
				if math.Abs(v) <= tol {
					return 0
				}
				return v
			}, e22)
			if err := lu.SolveTo(&nilpotent, false, e22); err != nil {
				return nil, nil, nil, resplit, fmt.Errorf("singular pencil sE-A: %w", ErrDescriptorSingular)
			}
			rel := 1e3 * float64(n) * eps()
			terms, vecTols := algebraicTerms(c2, &nilpotent, &b, cScale, bScale, rel, 1)
			if probe {
				return nil, nil, terms, resplit, nil
			}
			normTols := algebraicNormTols(len(terms), c2, &nilpotent, &b, cScale, bScale, rel)
			normStatic := algebraicPartStatic(terms, normTols)
			if !normStatic || !algebraicPartStatic(terms, vecTols) {
				lowTols := make([]float64, len(terms))
				for k := range lowTols {
					lowTols[k] = min(vecTols[k], normTols[k])
				}
				_, wide := algebraicTerms(c2, &nilpotent, &b, cScale, bScale, rel, blurTol*stiffTol)
				_, blurred := algebraicTerms(c2, &nilpotent, &b, cScale, bScale, rel, blurTol)
				impulsive := !normStatic
				switch {
				case normStatic || algebraicPartStatic(terms, wide):
					if q == 0 {
						if stable, ok, drift := sys.sTermsStable(terms, resplit); ok {
							impulsive = stable
							leakDrift = drift
						}
					}
					if poly = algebraicPolyTerms(terms, lowTols, p, m); !impulsive {
						confirm = !normStatic && !algebraicPartStatic(terms, blurred)
						leakTerms, leakTols = terms, blurred
					}
				default:
					poly = algebraicPolyTerms(terms, blurred, p, m)
					if q == 0 && len(terms) >= 2 {
						leakTerms, leakTols, leakOnly = terms, blurred, true
					}
				}
				if !impulsive && !confirm {
					poly = nil
				}
				if impulsive && (poly == nil || q > 0) {
					if verifyChain {
						return nil, nil, nil, resplit, errChainLeft
					}
					return nil, nil, nil, resplit, fmt.Errorf("descriptor has impulsive modes: %w", ErrImproperModel)
				}
			}
		}
		var cb mat.Dense
		cb.Mul(c2, &b)
		dRed.Sub(dRed, &cb)
	}

	out := sys.Copy()
	out.E = nil
	out.StateName = nil
	out.D = subDense(dRed, 0, 0, p, m)
	out.A, out.B, out.C = newDense(0, 0), newDense(0, m), newDense(p, 0)
	var bRed mat.Dense
	if nf > 0 {
		var lu mat.LU
		aRed := mat.NewDense(nf, nf, nil)
		lu.Factorize(extractBlock(T, 0, 0, nf, nf))
		if err := lu.SolveTo(aRed, false, extractBlock(S, 0, 0, nf, nf)); err != nil {
			return nil, nil, nil, resplit, fmt.Errorf("slow subsystem: %w", ErrDescriptorSingular)
		}
		if err := lu.SolveTo(&bRed, false, b1); err != nil {
			return nil, nil, nil, resplit, fmt.Errorf("slow subsystem: %w", ErrDescriptorSingular)
		}
		out.A = aRed
		out.B = subDense(&bRed, 0, 0, nf, m)
		out.C = subDense(&cz, 0, 0, p, nf)
	}
	if q > 0 {
		out.LFT.B2, out.LFT.C2 = newDense(0, q), newDense(q, 0)
		if nf > 0 {
			out.LFT.B2 = subDense(&bRed, 0, m, nf, q)
			out.LFT.C2 = subDense(&cz, p, 0, q, nf)
		}
		out.LFT.D12 = subDense(dRed, 0, m, p, q)
		out.LFT.D21 = subDense(dRed, p, 0, q, m)
		out.LFT.D22 = subDense(dRed, p, m, q, q)
	}
	if leakOnly && poly != nil {
		if fixed, ok := absorbStiffLeak(out, leakTerms, leakTols, true); ok {
			if stable, sok, drift := sys.sTermsStable(leakTerms, resplit); sok && !stable && leakDriftShared(leakTerms, leakTols, drift) {
				if reductionMatches(sys, fixed) {
					out, poly = fixed, nil
				} else if refit, rok, miss := refitFromPencil(sys, fixed, nil); rok && miss <= refitRefuted {
					out, poly = refit, nil
				}
			}
		}
		if poly != nil {
			if fixed, ok, _ := refitFromPencil(sys, out, leakTerms); ok {
				out, poly = fixed, nil
			}
		}
	}
	if confirm {
		if fixed, ok := absorbStiffLeak(out, leakTerms, leakTols, false); ok && leakDriftShared(leakTerms, leakTols, leakDrift) && reductionMatches(sys, fixed) {
			out, poly = fixed, nil
		} else if reductionMatches(sys, out) {
			poly = nil
		} else if fixed, ok, _ := refitFromPencil(sys, out, leakTerms); ok {
			out, poly = fixed, nil
		} else if poly == nil {
			if verifyChain {
				return nil, nil, nil, resplit, errChainLeft
			}
			return nil, nil, nil, resplit, fmt.Errorf("descriptor has impulsive modes: %w", ErrImproperModel)
		}
	}
	if chain && poly != nil && q == 0 {
		fixed, fpoly, ok, miss := refitPolyFromPencil(sys, out, poly, ni-1)
		if ok {
			out, poly = fixed, fpoly
		} else if miss > refitRefuted {
			return nil, nil, nil, resplit, errReductionRefuted
		}
		if nf > 0 && reductionRefutedBelow(sys, out, poly) {
			return nil, nil, nil, resplit, errReductionRefuted
		}
	}
	if chain && poly == nil && q == 0 && nf > 0 {
		fixed, ok, miss := refitFromPencil(sys, out, nil)
		if ok {
			out = fixed
		} else if miss > refitRefuted {
			return nil, nil, nil, resplit, errReductionRefuted
		}
		if reductionRefutedBelow(sys, out, nil) {
			return nil, nil, nil, resplit, errReductionRefuted
		}
	}
	if verifyChain {
		if q > 0 {
			return nil, nil, nil, resplit, errChainLeft
		}
		if !reductionPolyMatches(sys, out, poly) {
			fixed, fpoly, ok := refitPolyKeepDegree(sys, out, poly)
			if !ok {
				return nil, nil, nil, resplit, errChainLeft
			}
			out, poly = fixed, fpoly
		}
		if !nested && !sys.chainSplitReproducible(out, poly, resplit) {
			return nil, nil, nil, resplit, errChainLeft
		}
	}
	return out, poly, nil, resplit, nil
}

// errChainLeft is the error of weierstrassReduceCore when an infinite
// Jordan chain stays among the finite eigenvalues, or a split of
// deflateStiffChain does not reproduce the pencil's response
// (reductionPolyMatches, else refitPolyKeepDegree on pencil samples) or
// its own under rounding of the data (chainSplitReproducible).
var errChainLeft = fmt.Errorf("infinite Jordan chain left among the finite eigenvalues: %w", ErrDescriptorSingular)

// errReductionRefuted is the error of weierstrassReduceCore when a proper
// or improper reduction beside an index ≥ 2 chain misses the direct pencil
// solves of refitFromPencil or refitPolyFromPencil by more than
// refitRefuted times their uncertainty and no refit is taken (too few
// samples, none fits, or its s-terms are not visible), or when a proper
// or improper one misses those under their range, or no solve there or in
// the range is usable (reductionRefutedBelow): the split moved residue
// between a large finite pole, the nilpotent block and D, and the model
// it gives is not the pencil's.
var errReductionRefuted = fmt.Errorf("reduction contradicts direct pencil solves: %w", ErrDescriptorSingular)

// reductionMatchTol bounds the relative mismatch reductionMatches accepts.
const reductionMatchTol = 1e-10

// reductionMatches reports whether the proper reduction red of the
// descriptor sys, its s-terms dropped, matches sys's response, solved
// directly from (sE − A), within reductionMatchTol at two off-axis points
// of modulus about ‖A‖/‖E‖. It confirms dropping s-terms that only the
// egap widening of weierstrassReduceParts admits: a finite pole near ∞
// turns the computed infinite subspace by ε·egap, and the reduction then
// carries an error of that order times egap^k, which also shows at low
// frequency. The points sit at the data scale because, for index ≥ 2,
// (sE − A) is too ill-conditioned above it for the direct solve to
// certify anything.
func reductionMatches(sys, red *System) bool {
	return reductionPolyMatches(sys, red, nil)
}

// reductionPolyMatches is reductionMatches for red plus the polynomial
// part poly of weierstrassReduceParts (q = 0).
func reductionPolyMatches(sys, red *System, poly []*mat.Dense) bool {
	_, m, p := sys.Dims()
	w := mat.Norm(sys.A, 2) / mat.Norm(sys.E, 2)
	direct, reduced := newFrequencyEvaluator(sys).pointEval(), polyResponse(red, poly)
	g, h := make([]complex128, p*m), make([]complex128, p*m)
	for _, s := range [...]complex128{complex(0.6*w, 0.8*w), complex(0.24*w, 0.18*w)} {
		if direct(pointAt(s), g) != nil || reduced(s, h) != nil {
			return false
		}
		var diff, size float64
		for i := range g {
			diff = max(diff, cmplx.Abs(g[i]-h[i]))
			size = max(size, cmplx.Abs(g[i]), cmplx.Abs(h[i]))
		}
		if !(diff <= reductionMatchTol*size) {
			return false
		}
	}
	return true
}

// polyResponse returns the evaluator of red plus Σ poly[k−1]·s^k, which
// writes the p×m response at s into dst, row-major.
func polyResponse(red *System, poly []*mat.Dense) func(s complex128, dst []complex128) error {
	eval := newFrequencyEvaluator(red).pointEval()
	_, m, p := red.Dims()
	return func(s complex128, dst []complex128) error {
		if err := eval(pointAt(s), dst); err != nil {
			return err
		}
		sk := complex(1, 0)
		for _, c := range poly {
			sk *= s
			raw := c.RawMatrix()
			for i := range p {
				for j := range m {
					dst[i*m+j] += complex(raw.Data[i*raw.Stride+j], 0) * sk
				}
			}
		}
		return nil
	}
}

// chainSplitDraws and chainSplitTol set chainSplitReproducible: the
// splits of deflateStiffChain that matched the oracle in chain sweeps
// (index 2..5 beside poles of E singular value 1e-9..1e-2 relative,
// cond(U), cond(V) up to 1e4) reproduce under 4ε to about 5e-6 near the
// largest pole; the ones that did not move by O(1) or fail.
const (
	chainSplitDraws = 3
	chainSplitTol   = 1e-5
)

// chainSplitReproducible reports whether copies of sys (no internal
// delays) with A, E, B and C entries scaled by 1 + δ, |δ| ≤ 4ε, reduce
// alike: of chainSplitDraws copies, those that do not fail closed
// (ErrDescriptorSingular), at least one, give reductions (red, poly) that
// agree with this one within chainSplitTol at the data scale ‖A‖/‖E‖, at
// 1e2..1e6 times it on the imaginary axis and about the largest finite
// pole, relative to the response there or at the data scale. The direct
// (sE − A) solve of reductionPolyMatches cannot check above the data scale;
// a split that depends on the rounding of the data moves there.
func (sys *System) chainSplitReproducible(red *System, poly []*mat.Dense, resplit bool) bool {
	_, m, p := sys.Dims()
	w := mat.Norm(sys.A, 2) / mat.Norm(sys.E, 2)
	pts := []complex128{complex(0.6*w, 0.8*w), complex(0, 1e2*w), complex(0, 1e4*w), complex(0, 1e6*w)}
	if nr, _ := red.A.Dims(); nr > 0 {
		var eig storedEigen
		if !eig.Factorize(red.A, mat.EigenNone) {
			return false
		}
		rho := 0.0
		for _, v := range eig.Values(nil) {
			rho = max(rho, cmplx.Abs(v))
		}
		pts = append(pts, complex(0.3*rho, 0.9*rho), complex(0, 3*rho))
	}
	rng := rand.New(rand.NewPCG(7, 11))
	jitter := func(x *mat.Dense) {
		raw := x.RawMatrix()
		for i := range raw.Rows {
			row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
			for j := range row {
				row[j] *= 1 + 4*eps()*(2*rng.Float64()-1)
			}
		}
	}
	g, h := make([]complex128, p*m), make([]complex128, p*m)
	own := polyResponse(red, poly)
	agreed := 0
	for range chainSplitDraws {
		c := sys.Copy()
		jitter(c.A)
		jitter(c.E)
		jitter(c.B)
		jitter(c.C)
		red2, poly2, _, _, err := c.weierstrassReduceCore(false, true, resplit)
		if errors.Is(err, ErrDescriptorSingular) {
			continue
		}
		if err != nil || len(poly2) != len(poly) {
			return false
		}
		agreed++
		floor := 0.0
		copyEval := polyResponse(red2, poly2)
		for k, s := range pts {
			if own(s, g) != nil || copyEval(s, h) != nil {
				return false
			}
			var diff, size float64
			for i := range g {
				diff = max(diff, cmplx.Abs(g[i]-h[i]))
				size = max(size, cmplx.Abs(g[i]), cmplx.Abs(h[i]))
			}
			if k == 0 {
				floor = size
			}
			if !(diff <= chainSplitTol*max(size, floor)) {
				return false
			}
		}
	}
	return agreed > 0
}

// absorbStiffLeak returns red with the s-terms c·N^k·b (terms, k = 1..K)
// absorbed into its finite poles of largest modulus, or false when they do
// not explain them to tols. A finite pole λ near ∞ chordally (small in E)
// has a deflating subspace that ε-perturbations turn by ε/sep, sep ~
// |λ|^(−k) beside an index-k chain: the computed split moves part of its
// residue ΔR into the nilpotent block, which then carries the Taylor terms
// of ΔR·s/(λ(s − λ)), c·N^k·b = ΔR/λ^(k+1), and the reduction misses
// ΔR·s/(λ(s − λ)) (a D error ΔR/λ). Only the poles of largest modulus (one
// real pole or a complex pair) form the group: one beside them of modulus
// O(1) would let any s-term fit. With A·X = X·Λ and Yᵀ·A = Λ_L·Yᵀ on the
// group (real Schur, X, Y orthonormal), ΔR = C·X·β + γ·Yᵀ·B: ΔB = X·β and
// ΔC = γ·Yᵀ solve C·X·Λ^(−(k+1))·β + γ·Λ_L^(−(k+1))·Yᵀ·B = c·N^k·b in least
// squares, and ΔD = C·X·Λ⁻¹·β + γ·Λ_L⁻¹·Yᵀ·B. The B side alone is tried
// first, then (p > 1) the C side, then (p, m > 1) both. Trailing terms
// within tols (past the nilpotency index) are not fitted. With strict, the
// fit must leave more equations than unknowns, so a fit that is always
// exact cannot pass for a real s-term.
func absorbStiffLeak(red *System, terms []*mat.Dense, tols []float64, strict bool) (*System, bool) {
	n, m, p := red.Dims()
	if n == 0 || m == 0 || p == 0 || len(terms) == 0 {
		return nil, false
	}
	K := 0
	for k, term := range terms {
		if denseNorm(term) > tols[k] {
			K = k + 1
		}
	}
	if K == 0 {
		return nil, false
	}
	terms, tols = terms[:K], tols[:K]
	t := make([]float64, n*n)
	copyStrided(t, n, red.A.RawMatrix().Data, red.A.RawMatrix().Stride, n, n)
	z := make([]float64, n*n)
	wr, wi := make([]float64, n), make([]float64, n)
	bwork := make([]bool, n)
	var query [1]float64
	impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, query[:], -1, bwork)
	work := make([]float64, int(query[0]))
	if _, ok := impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, work, len(work), bwork); !ok {
		return nil, false
	}
	var top float64
	for i := 0; i < n; i += schurBlockSize(t, n, i) {
		top = max(top, cmplx.Abs(schurBlockEigenvalue(t, n, i)))
	}
	cut := top * (1 - 1e-8)
	inGroup := func(v complex128) bool { return cmplx.Abs(v) >= cut }
	tr, zr := slices.Clone(t), slices.Clone(z)
	ns, err := orderSchurGroupFirst(tr, zr, n, inGroup)
	if err != nil || ns == 0 {
		return nil, false
	}
	nl, err := orderSchurGroupFirst(t, z, n, func(v complex128) bool { return !inGroup(v) })
	if err != nil || nl != n-ns {
		return nil, false
	}
	lam, lamL := mat.NewDense(ns, ns, nil), mat.NewDense(ns, ns, nil)
	x, y := mat.NewDense(n, ns, nil), mat.NewDense(n, ns, nil)
	copyStrided(lam.RawMatrix().Data, ns, tr, n, ns, ns)
	copyStrided(lamL.RawMatrix().Data, ns, t[nl*n+nl:], n, ns, ns)
	copyStrided(x.RawMatrix().Data, ns, zr, n, n, ns)
	copyStrided(y.RawMatrix().Data, ns, z[nl:], n, n, ns)
	var lu, luL mat.LU
	lu.Factorize(lam)
	luL.Factorize(lamL)
	if luNearSingular(&lu) || luNearSingular(&luL) {
		return nil, false
	}
	w, v := make([]*mat.Dense, K+1), make([]*mat.Dense, K+1)
	var cx, yb mat.Dense
	cx.Mul(red.C, x)
	yb.Mul(y.T(), red.B)
	wPrev, vPrev := &cx, &yb
	for k := range K + 1 {
		var wt mat.Dense
		if err := lu.SolveTo(&wt, true, wPrev.T()); err != nil {
			return nil, false
		}
		w[k] = mat.DenseCopyOf(wt.T())
		v[k] = new(mat.Dense)
		if err := luL.SolveTo(v[k], false, vPrev); err != nil {
			return nil, false
		}
		wPrev, vPrev = w[k], v[k]
	}
	rows := K * p * m
	rhs := mat.NewVecDense(rows, nil)
	for k := range K {
		for r := range p {
			for c := range m {
				rhs.SetVec((k*p+r)*m+c, terms[k].At(r, c))
			}
		}
	}
	for _, side := range [...]struct{ b, c bool }{{true, false}, {false, true}, {true, true}} {
		if side.c && p == 1 || side.b && side.c && m == 1 {
			continue
		}
		nb := 0
		if side.b {
			nb = ns * m
		}
		cols := nb
		if side.c {
			cols += p * ns
		}
		M := mat.NewDense(rows, cols, nil)
		for k := range K {
			for r := range p {
				for c := range m {
					row := (k*p+r)*m + c
					for i := range ns {
						if side.b {
							M.Set(row, i*m+c, w[k+1].At(r, i))
						}
						if side.c {
							M.Set(row, nb+r*ns+i, v[k+1].At(i, c))
						}
					}
				}
			}
		}
		var svd mat.SVD
		if !svd.Factorize(M, mat.SVDThin) {
			continue
		}
		rank := svd.Rank(float64(max(rows, cols)) * eps())
		if rank == 0 || strict && rows <= rank {
			continue
		}
		var sol mat.Dense
		svd.SolveTo(&sol, rhs, rank)
		beta, gamma := mat.NewDense(ns, m, nil), mat.NewDense(p, ns, nil)
		if side.b {
			copy(beta.RawMatrix().Data, sol.RawMatrix().Data[:nb])
		}
		if side.c {
			copy(gamma.RawMatrix().Data, sol.RawMatrix().Data[nb:cols])
		}
		rest := make([]*mat.Dense, K)
		for k := range K {
			var fb, fc mat.Dense
			fb.Mul(w[k+1], beta)
			fc.Mul(gamma, v[k+1])
			rest[k] = mat.DenseCopyOf(extractBlock(terms[k], 0, 0, p, m))
			rest[k].Sub(rest[k], &fb)
			rest[k].Sub(rest[k], &fc)
		}
		if !algebraicPartStatic(rest, tols) {
			continue
		}
		out := red.Copy()
		var db, dc, dd mat.Dense
		db.Mul(x, beta)
		out.B.Add(out.B, &db)
		dc.Mul(gamma, y.T())
		out.C.Add(out.C, &dc)
		dd.Mul(w[0], beta)
		out.D.Add(out.D, &dd)
		dd.Reset()
		dd.Mul(gamma, v[0])
		out.D.Add(out.D, &dd)
		return out, true
	}
	return nil, false
}

// sTermsStable reports whether the terms c·N^k·b of sys (no internal
// delays) are its own: recomputed from sTermsDraws copies of sys whose A, E,
// B and C entries are scaled by 1 + δ, |δ| ≤ 4ε, every one stays within
// sTermsStableTol of them, relative to the largest. Rounding left by the
// staircase or by a finite pole near ∞ is as large in each copy but
// independent, so it moves by its own size. ok is false when a copy
// reduces to another nilpotent order or fails. drift[k] is the largest
// change of terms[k] relative to itself over the copies drawn, which stop
// at the first that moves (nil when a copy failed).
func (sys *System) sTermsStable(terms []*mat.Dense, resplit bool) (stable, ok bool, drift []float64) {
	var size float64
	for _, t := range terms {
		size = max(size, denseNorm(t))
	}
	rng := rand.New(rand.NewPCG(1, 2))
	jitter := func(m *mat.Dense) {
		raw := m.RawMatrix()
		for i := range raw.Rows {
			row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
			for j := range row {
				row[j] *= 1 + 4*eps()*(2*rng.Float64()-1)
			}
		}
	}
	var diff mat.Dense
	drift = make([]float64, len(terms))
	for range sTermsDraws {
		c := sys.Copy()
		jitter(c.A)
		jitter(c.E)
		jitter(c.B)
		jitter(c.C)
		_, _, got, _, err := c.weierstrassReduceCore(true, false, resplit)
		if err != nil || len(got) != len(terms) {
			return false, false, nil
		}
		stable = true
		for k, t := range got {
			r, cc := t.Dims()
			if r0, c0 := terms[k].Dims(); r != r0 || cc != c0 {
				return false, false, nil
			}
			diff.Sub(t, terms[k])
			dn := denseNorm(&diff)
			stable = stable && dn <= sTermsStableTol*size
			if dn > 0 {
				drift[k] = max(drift[k], dn/denseNorm(terms[k]))
			}
			diff.Reset()
		}
		if !stable {
			return false, true, drift
		}
	}
	return true, true, drift
}

// leakDriftShared reports whether the drift of sTermsStable is that of a
// residue ΔR leaked from one finite pole λ near ∞: every term c·N^k·b =
// ΔR/λ^(k+1) then moves with ΔR, by the same relative amount. A term above
// leakOwnFloor of its tol that moves leakOwnRatio times less than the
// fitted ones (above tols) carries an s-term of its own, which absorbing
// would drop (chain sweeps: shared drifts agree within 1.7×; own terms
// of b tail 1e-10..1e-8 move 5..1e3 times less).
func leakDriftShared(terms []*mat.Dense, tols, drift []float64) bool {
	if len(drift) != len(terms) {
		return false
	}
	var lead float64
	for k, t := range terms {
		if denseNorm(t) > tols[k] {
			lead = max(lead, drift[k])
		}
	}
	for k, t := range terms {
		if denseNorm(t) > leakOwnFloor*tols[k] && leakOwnRatio*drift[k] < lead {
			return false
		}
	}
	return true
}

const (
	leakOwnFloor = 0.03
	leakOwnRatio = 4
)

// sTermsDraws and sTermsStableTol set sTermsStable. Real s-terms 1e5·ε
// above the cut keep 3 digits under 4ε perturbation; rounding left by the
// staircase changes by a factor 2 to 10 (chain sweeps, impulsive chains of
// b tail 1e-9..1e-8).
const (
	sTermsDraws     = 3
	sTermsStableTol = 0.1
)

// weierstrassSplit classifies the pencil (A, E) for weierstrassReduce as
// generalizedPoles does: d = n − rank(E) and index1 from pencilIndexOne;
// an index-1 pencil has N = 0, so its infinite block, once it has d
// eigenvalues, carries no s-terms however much rounding T∞ keeps. When E
// has a stiff singular value and a gap separates the d eigenvalues of
// least |β|/|α| (leastRatioInfTol), stiffSplit is set and ratioTol, inside
// that gap below the stiff pole's |β|/|α|, bounds the infinite ones: the
// flat |β| cut would send the stiff finite pole to the infinite block. The
// bound sits under the finite side because the reordering QZ recomputes β
// of the infinite ones, which may be 0 in one run and not the other.
func weierstrassSplit(A, E *mat.Dense, n int) (d int, index1 bool, ratioTol float64, stiffSplit bool) {
	d, index1 = pencilIndexOne(A, E, n, mat.Norm(A, 2))
	if d == 0 || !index1 {
		return d, index1, 0, false
	}
	var svd mat.SVD
	if !svd.Factorize(E, mat.SVDNone) {
		return d, index1, 0, false
	}
	sv := svd.Values(nil)
	r, stiff, _ := descriptorRank(sv, sv[0], n, true)
	if !stiff || r != n-d {
		return d, index1, 0, false
	}
	aRaw, eRaw := A.RawMatrix(), E.RawMatrix()
	alphar, alphai, beta, ok := qzEigenvalues(n, aRaw.Data, aRaw.Stride, eRaw.Data, eRaw.Stride)
	if !ok {
		return d, index1, 0, false
	}
	margin := sv[r-1] / (float64(n) * eps() * sv[0])
	if _, sep := leastRatioInfTol(alphar, alphai, beta, d, margin); !sep {
		return d, index1, 0, false
	}
	gap := stiffRatioGap
	if margin < stiffMarginal {
		gap = marginalRatioGap
	}
	ratio := make([]float64, n)
	for i := range n {
		ratio[i] = math.Abs(beta[i]) / math.Hypot(alphar[i], alphai[i])
	}
	slices.Sort(ratio)
	return d, index1, ratio[d] / math.Sqrt(gap), true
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

// algebraicNormTols returns, for the count terms c·N^k·b, k ≥ 1, the
// normwise rounding level rel·‖c‖·‖N‖^k·‖b‖ (‖c‖ and ‖b‖ floored at
// cScale and bScale). For a non-normal N it exceeds the algebraicTerms
// tols, which can drop a real s-term; for a normal N it is the tighter.
func algebraicNormTols(count int, c, nilpotent, b *mat.Dense, cScale, bScale, rel float64) []float64 {
	bound := rel * max(denseNorm(c), cScale) * max(denseNorm(b), bScale)
	nNorm := denseNorm(nilpotent)
	tols := make([]float64, count)
	for k := range tols {
		bound *= nNorm
		tols[k] = bound
	}
	return tols
}

// algebraicPartStatic reports whether every term of algebraicTerms is at
// rounding level, i.e. the algebraic part contributes no polynomial
// (impulsive or anticipative) term. A fixed relative cut such as 1e-8
// drops real s-terms that are small beside the largest C or B entry.
func algebraicPartStatic(terms []*mat.Dense, tols []float64) bool {
	for k, term := range terms {
		if denseNorm(term) > tols[k] {
			return false
		}
	}
	return true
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

// pencilSample is the response G(s) of a descriptor solved directly from
// (sE − A) at s; scale is its largest entry modulus and unc the mismatch a
// reduction may show there, reductionMatchTol·scale plus the response's
// sensitivity to rounding of the data.
type pencilSample struct {
	s          complex128
	g          []complex128
	scale, unc float64
}

// pencilSamples evaluates sys from (sE − A) at two points a decade from a
// tenth of the least to ten times the largest modulus among poles and the
// data scale ‖A‖/‖E‖ (points within 1e-3·|s| of a pole turned off it). It
// keeps a point only where the direct solve succeeds and the response is
// determined by the data: its first-order change under normwise ε
// perturbations of A, E, B and C, ε·(‖C·R‖·‖R·B‖·(|s|·‖E‖ + ‖A‖) +
// ‖C‖·‖R·B‖ + ‖C·R‖·‖B‖), R = (sE − A)⁻¹, is at most pencilSampleCap of
// it. Above that the rounding of the data leaves s-terms and chain
// eigenvalues of its own (|λ| ~ ε^(−1/k) for an index-k chain), which the
// proper part MATLAB keeps does not have. While fewer than need points are
// kept, up to pencilSampleBelow further decades under the range are tried.
func pencilSamples(sys *System, poles []complex128, need int) []pencilSample {
	out, _ := pencilSampleSet(sys, poles, need, false)
	return out
}

// pencilSampleSet is pencilSamples, or with below only the points of the
// reductionRefuteBelow decades under its range. blind reports that no
// point was kept although some were tried, each dropped by a failed
// direct solve, a non-finite response or the sensitivity cap: an exactly
// zero response (C or B zero) is determined by the data, not blind.
func pencilSampleSet(sys *System, poles []complex128, need int, below bool) (out []pencilSample, blind bool) {
	n, m, p := sys.Dims()
	normA, normE := mat.Norm(sys.A, 2), mat.Norm(sys.E, 2)
	normB, normC := denseNorm(sys.B), denseNorm(sys.C)
	w := normA / normE
	lo, hi := w, w
	for _, v := range poles {
		if r := cmplx.Abs(v); r > 0 && !math.IsInf(r, 0) {
			lo, hi = min(lo, r), max(hi, r)
		}
	}
	if !(lo > 0) || math.IsInf(hi, 0) {
		return nil, false
	}
	k0, k1 := math.Floor(math.Log10(lo))-1, math.Ceil(math.Log10(hi))+1
	step := math.Max(1, math.Ceil((k1-k0)/pencilSampleDecades))
	direct := newFrequencyEvaluator(sys).pointEval()
	a, e, b, c := sys.A.RawMatrix(), sys.E.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	lu := make([]complex128, n*n)
	piv := make([]int, n)
	x, y := make([]complex128, n*m), make([]complex128, n*p)
	undetermined, zero := false, false
	blindSet := func() bool { return len(out) == 0 && undetermined && !zero }
	decade := func(k float64) {
		for _, dir := range [...]complex128{complex(0.6, 0.8), complex(-0.28, 0.96)} {
			s := dir * complex(math.Pow(10, k), 0)
			for range 4 {
				near := false
				for _, v := range poles {
					near = near || cmplx.Abs(s-v) < 1e-3*cmplx.Abs(s)
				}
				if !near {
					break
				}
				s *= cmplx.Rect(1, 0.05)
			}
			g := make([]complex128, p*m)
			if direct(pointAt(s), g) != nil {
				undetermined = true
				continue
			}
			var scale float64
			for _, v := range g {
				scale = max(scale, cmplx.Abs(v))
			}
			if scale == 0 {
				zero = true
				continue
			}
			if math.IsInf(scale, 0) || math.IsNaN(scale) {
				undetermined = true
				continue
			}
			for i := range n {
				for j := range n {
					lu[i*n+j] = s*complex(e.Data[i*e.Stride+j], 0) - complex(a.Data[i*a.Stride+j], 0)
				}
			}
			if !cLUFactor(lu, piv, n) {
				undetermined = true
				continue
			}
			for i := range n {
				for j := range m {
					x[i*m+j] = complex(b.Data[i*b.Stride+j], 0)
				}
			}
			cLUSolve(lu, piv, x, n, m)
			for i := range n {
				for j := range n {
					lu[i*n+j] = s*complex(e.Data[j*e.Stride+i], 0) - complex(a.Data[j*a.Stride+i], 0)
				}
			}
			if !cLUFactor(lu, piv, n) {
				undetermined = true
				continue
			}
			for i := range n {
				for j := range p {
					y[i*p+j] = complex(c.Data[j*c.Stride+i], 0)
				}
			}
			cLUSolve(lu, piv, y, n, p)
			rb, cr := cFrobenius(x), cFrobenius(y)
			sens := eps() * (cr*rb*(cmplx.Abs(s)*normE+normA) + normC*rb + cr*normB)
			if sens <= pencilSampleCap*scale {
				out = append(out, pencilSample{s, g, scale, reductionMatchTol*scale + sens})
			} else {
				undetermined = true
			}
		}
	}
	if below {
		for j := 1.0; j <= reductionRefuteBelow; j++ {
			decade(k0 - j)
		}
		return out, blindSet()
	}
	for k := k0; k <= k1; k += step {
		decade(k)
	}
	for j := 1.0; j <= pencilSampleBelow && len(out) < need; j++ {
		decade(k0 - j)
	}
	return out, blindSet()
}

// reductionRefutedBelow reports whether the reduction red of sys (no
// internal delays) plus Σ poly[k−1]·s^k misses the points of
// pencilSampleSet under the range of pencilSamples by more than
// refitRefuted times their uncertainty. There the data determine the
// response however large a pole is: a residue that a large finite pole λ
// took from an own s-term t·s leaves only t·s²/λ, so these points cannot
// accept a proper reduction (refitFromPencil), but a model that misses
// them is not the pencil's whatever its s-terms. A split whose decoupling
// from λ was ill-conditioned misallocates a residue of many orders above
// the response and fails here even when no point in the range is
// determined by the data. Correct splits beside index 2..6 chains miss
// these points by under 1e3, misallocated ones (proper or improper) by
// 1e4 and more. When both these points and those of the range are blind
// (pencilSampleSet), nothing supports the split and it counts as refuted.
func reductionRefutedBelow(sys, red *System, poly []*mat.Dense) bool {
	nf, m, p := red.Dims()
	if m == 0 || p == 0 {
		return false
	}
	var poles []complex128
	if nf > 0 {
		var eig storedEigen
		if !eig.Factorize(red.A, mat.EigenNone) {
			return false
		}
		poles = eig.Values(nil)
	}
	samples, blind := pencilSampleSet(sys, poles, 0, true)
	if len(samples) == 0 {
		if !blind {
			return false
		}
		_, blind = pencilSampleSet(sys, poles, 0, false)
		return blind
	}
	_, psi, ok := resolventBases(red, samples)
	return ok && samplesMismatch(red, poly, samples, psi) > refitRefuted
}

// reductionRefuteBelow is the number of decades under the range of
// pencilSamples that reductionRefutedBelow checks.
const reductionRefuteBelow = 6

// pencilSampleBelow is the most decades pencilSamples goes under its range
// while it keeps fewer than need points: at low frequency the response is
// determined by the data however large a pole is.
const pencilSampleBelow = 3

// pencilSampleDecades caps the decades pencilSamples spans one by one.
const pencilSampleDecades = 24

// pencilSampleCap bounds the relative sensitivity of a kept sample.
const pencilSampleCap = 1e-4

// resolventBases returns, for each sample, Φ = C·(sI − A)⁻¹ (p×nf) and
// Ψ = (sI − A)⁻¹·B (nf×m) of the explicit model red, row-major; ok is
// false at an exactly singular sI − A.
func resolventBases(red *System, samples []pencilSample) (phi, psi [][]complex128, ok bool) {
	nf, m, p := red.Dims()
	lu := make([]complex128, nf*nf)
	piv := make([]int, nf)
	a, b, c := red.A.RawMatrix(), red.B.RawMatrix(), red.C.RawMatrix()
	for _, smp := range samples {
		for i := range nf {
			for j := range nf {
				lu[i*nf+j] = complex(-a.Data[i*a.Stride+j], 0)
			}
			lu[i*nf+i] += smp.s
		}
		if !cLUFactor(lu, piv, nf) {
			return nil, nil, false
		}
		x := make([]complex128, nf*m)
		for i := range nf {
			for j := range m {
				x[i*m+j] = complex(b.Data[i*b.Stride+j], 0)
			}
		}
		cLUSolve(lu, piv, x, nf, m)
		psi = append(psi, x)
		for i := range nf {
			for j := range nf {
				lu[i*nf+j] = complex(-a.Data[j*a.Stride+i], 0)
			}
			lu[i*nf+i] += smp.s
		}
		if !cLUFactor(lu, piv, nf) {
			return nil, nil, false
		}
		y := make([]complex128, nf*p)
		for i := range nf {
			for j := range p {
				y[i*p+j] = complex(c.Data[j*c.Stride+i], 0)
			}
		}
		cLUSolve(lu, piv, y, nf, p)
		f := make([]complex128, p*nf)
		for i := range p {
			for j := range nf {
				f[i*nf+j] = y[j*p+i]
			}
		}
		phi = append(phi, f)
	}
	return phi, psi, true
}

// samplesMismatch is the largest mismatch of red plus Σ poly[k−1]·s^k
// against samples, each entry relative to its sample's uncertainty unc.
func samplesMismatch(red *System, poly []*mat.Dense, samples []pencilSample, psi [][]complex128) float64 {
	nf, m, p := red.Dims()
	c, d := red.C.RawMatrix(), red.D.RawMatrix()
	var worst float64
	for k, smp := range samples {
		for i := range p {
			for j := range m {
				h := complex(d.Data[i*d.Stride+j], 0)
				for l := range nf {
					h += complex(c.Data[i*c.Stride+l], 0) * psi[k][l*m+j]
				}
				sk := complex(1, 0)
				for _, t := range poly {
					sk *= smp.s
					h += complex(t.At(i, j), 0) * sk
				}
				worst = max(worst, cmplx.Abs(h-smp.g[i*m+j])/smp.unc)
			}
		}
	}
	return worst
}

// refitFromPencil returns red, the proper reduction of sys, with B and D,
// and for p > 1 alternately C and D, refitted in weighted least squares to
// pencilSamples of sys, A and so the poles kept; ok reports that the
// result (red itself when it already does) matches every sample to its
// uncertainty, from at least refitSurplus samples more than red has poles.
// With dropped, the s-terms the reduction drops, ok also needs them
// visible at some sample (droppedVisible). Samples are not sought below
// the range (pencilSamples' need): beside a pole λ beyond them a residue
// change mimics an own s-term t·s up to t·s²/λ, so a proper refit there
// cannot refute one above the data's rounding. The response is well
// conditioned where the Weierstrass split is not: beside an index ≥ 2
// chain that QZ smears to |λ| ~ ε^(−1/k), a large finite pole λ (large in A
// or small in E) has a deflating subspace turned by ε/sep, which moves a
// residue ΔR, up to O(1)·|λ|, between λ, the nilpotent block and D. The
// error ΔR·s/(λ(s − λ)) shows below |λ|, where the direct solve is
// accurate, even when the data-scale points of reductionMatches cannot be
// solved; the first-order fit of absorbStiffLeak leaves a second-order
// remainder of it. Internal-delay models are not refitted. miss is the
// mismatch of red itself at whatever samples there are (0 with none).
func refitFromPencil(sys, red *System, dropped []*mat.Dense) (fixed *System, ok bool, miss float64) {
	nf, m, p := red.Dims()
	if m == 0 || p == 0 || sys.internalDelayCount() > 0 {
		return nil, false, 0
	}
	var poles []complex128
	if nf > 0 {
		var eig storedEigen
		if !eig.Factorize(red.A, mat.EigenNone) {
			return nil, false, 0
		}
		poles = eig.Values(nil)
	}
	samples := pencilSamples(sys, poles, 0)
	if len(samples) == 0 {
		return nil, false, 0
	}
	phi, psi, ok := resolventBases(red, samples)
	if !ok {
		return nil, false, 0
	}
	miss = samplesMismatch(red, nil, samples, psi)
	if len(samples) < nf+refitSurplus || dropped != nil && !droppedVisible(samples, dropped) {
		return nil, false, miss
	}
	if miss <= 1 {
		return red, true, miss
	}
	out := red.Copy()
	if refitRounded(out, nil, samples, phi, psi) > 1 {
		return nil, false, miss
	}
	return out, true, miss
}

// refitPolyFromPencil checks the improper reduction (red, poly) of sys
// (no internal delays) against pencilSamples and, when they refute it by
// more than refitRefuted, refits B, D (and C for p > 1) with a polynomial
// part s^1..s^deg of least deg ≤ maxDeg to them (refitRounded), keeping A
// and so the poles. Beside an index ≥ 2 chain whose rounding eigenvalues
// (|λ| ~ (ε·‖A‖)^(−1/k)) reach past a large finite pole λ the split
// misplaces a residue ΔR between λ, D and the s-terms, ΔR/λ^(k+1) to s^k,
// in amounts far above the response that cancel only in exact arithmetic,
// and the rounding tests then drop the real s-terms beside them. Below λ
// the data determine the response, so the refit must match every sample,
// at least refitSurplus more than its unknowns per channel, while a
// proper refit misses them by more than refitRefuted (the data need the
// s-terms) and the s-terms reach polyDominant of the response at some
// sample; otherwise ok is false and red stands only if miss, its mismatch
// at whatever samples there are (0 with none), is at most refitRefuted. A
// proper refit matching the samples is not taken: it cannot refute own
// s-terms that a residue on λ mimics where |s| ≪ |λ|.
// The minimal-norm fit may split D and λ's residue otherwise than the
// structured model: they are collinear to s/λ where the data reach.
func refitPolyFromPencil(sys, red *System, poly []*mat.Dense, maxDeg int) (fixed *System, fpoly []*mat.Dense, ok bool, miss float64) {
	nf, m, p := red.Dims()
	if m == 0 || p == 0 || nf == 0 || maxDeg < 1 || sys.internalDelayCount() > 0 {
		return nil, nil, false, 0
	}
	var eig storedEigen
	if !eig.Factorize(red.A, mat.EigenNone) {
		return nil, nil, false, 0
	}
	poles := eig.Values(nil)
	samples := pencilSamples(sys, poles, nf+1+maxDeg+refitSurplus)
	if len(samples) == 0 {
		return nil, nil, false, 0
	}
	phi, psi, ok := resolventBases(red, samples)
	if !ok {
		return nil, nil, false, 0
	}
	miss = samplesMismatch(red, poly, samples, psi)
	if len(samples) < nf+2+refitSurplus || miss <= refitRefuted {
		return nil, nil, false, miss
	}
	if refitRounded(red.Copy(), nil, samples, phi, psi) <= refitRefuted {
		return nil, nil, false, miss
	}
	for deg := 1; deg <= maxDeg && len(samples) >= nf+1+deg+refitSurplus; deg++ {
		out := red.Copy()
		fpoly = make([]*mat.Dense, deg)
		for k := range fpoly {
			fpoly[k] = mat.NewDense(p, m, nil)
		}
		if refitRounded(out, fpoly, samples, phi, psi) <= 1 {
			if !polyDominates(samples, fpoly) {
				return nil, nil, false, miss
			}
			return out, fpoly, true, miss
		}
	}
	return nil, nil, false, miss
}

// refitPolyKeepDegree returns the reduction (red, poly) of sys (no
// internal delays) matched to every one of at least refitSurplus more
// pencilSamples than its unknowns per channel: as it is, or with B, D (C
// for p > 1) and the s-terms refitted at the same degree (refitRounded).
// The s-terms must reach polyDominant of the response at some sample, so
// a proper model's rounding cannot pass for them. A proper reduction is
// not refitted (ok false): its own s-terms could hide below the samples.
func refitPolyKeepDegree(sys, red *System, poly []*mat.Dense) (fixed *System, fpoly []*mat.Dense, ok bool) {
	if poly == nil {
		return nil, nil, false
	}
	nf, m, p := red.Dims()
	if m == 0 || p == 0 || nf == 0 || sys.internalDelayCount() > 0 {
		return nil, nil, false
	}
	var eig storedEigen
	if !eig.Factorize(red.A, mat.EigenNone) {
		return nil, nil, false
	}
	need := nf + 1 + len(poly) + refitSurplus
	samples := pencilSamples(sys, eig.Values(nil), need)
	if len(samples) < need {
		return nil, nil, false
	}
	phi, psi, ok := resolventBases(red, samples)
	if !ok {
		return nil, nil, false
	}
	if samplesMismatch(red, poly, samples, psi) <= 1 {
		return red, poly, polyDominates(samples, poly)
	}
	out := red.Copy()
	fpoly = make([]*mat.Dense, len(poly))
	for k, c := range poly {
		fpoly[k] = mat.DenseCopyOf(c)
	}
	if refitRounded(out, fpoly, samples, phi, psi) > 1 || !polyDominates(samples, fpoly) {
		return nil, nil, false
	}
	return out, fpoly, true
}

// polyDominates reports whether Σ poly[k−1]·s^k reaches polyDominant of
// the response at some sample.
func polyDominates(samples []pencilSample, poly []*mat.Dense) bool {
	p, m := poly[0].Dims()
	for _, smp := range samples {
		for i := range p {
			for j := range m {
				var v, pw complex128 = 0, 1
				for _, t := range poly {
					pw *= smp.s
					v += complex(t.At(i, j), 0) * pw
				}
				if cmplx.Abs(v) >= polyDominant*smp.scale {
					return true
				}
			}
		}
	}
	return false
}

// polyDominant is the share of the response at some sample the s-terms of
// refitPolyFromPencil and refitPolyKeepDegree must reach.
const polyDominant = 0.1

// refitRounded refits red (B and D, for p > 1 alternately C and D) and the
// coefficients poly in place to samples, from the resolvent bases phi, psi
// of red, for up to refitRounds B-side fits, and returns the least
// mismatch reached (+Inf when a fit fails); it stops once that is at most
// 1.
func refitRounded(red *System, poly []*mat.Dense, samples []pencilSample, phi, psi [][]complex128) float64 {
	_, _, p := red.Dims()
	best := math.Inf(1)
	ok := true
	for round := range 2*refitRounds - 1 {
		bSide := round%2 == 0
		if !bSide && p == 1 {
			break
		}
		basis := psi
		if bSide {
			basis = phi
		}
		if !refitSide(red, poly, samples, basis, bSide) {
			return math.Inf(1)
		}
		if phi, psi, ok = resolventBases(red, samples); !ok {
			return math.Inf(1)
		}
		if best = min(best, samplesMismatch(red, poly, samples, psi)); best <= 1 {
			break
		}
	}
	return best
}

// droppedVisible reports whether the s-terms dropped, Σ dropped[k−1]·s^k,
// exceed refitVisible times the uncertainty of some sample: a proper model
// that then matches every sample shows they are not in the response.
func droppedVisible(samples []pencilSample, dropped []*mat.Dense) bool {
	for _, smp := range samples {
		r, c := dropped[0].Dims()
		for i := range r {
			for j := range c {
				var v, pow complex128 = 0, 1
				for _, t := range dropped {
					pow *= smp.s
					v += complex(t.At(i, j), 0) * pow
				}
				if cmplx.Abs(v) > refitVisible*smp.unc {
					return true
				}
			}
		}
	}
	return false
}

// refitSurplus, refitRounds (B-side fits, C-side ones between for p > 1),
// refitVisible and refitRefuted set refitFromPencil and its use: above
// refitRefuted a reduction that no refit matches fails closed. Correct
// reductions miss by ≤ 6 in the condChainDescriptor sweeps, misallocated
// residues by 1e10 and more.
const (
	refitSurplus = 4
	refitRounds  = 3
	refitVisible = 100
	refitRankTol = 1e-13
	refitRefuted = 1e4
)

// refitSide solves, in place, for B and D of red with bSide (basis Φ per
// sample), else C and D (basis Ψ), one input column (output row) at a
// time: Re and Im of Φ·B(:,j) + D(:,j) = G(:,j) at each sample, weighted
// by 1/unc, with equilibrated columns, by SVD least squares truncated at
// refitRankTol: a pole far above every sample is a column nearly equal to
// D's, and a minimal-norm fit keeps it from a cancelling residue. The
// coefficients poly[k−1] of s^k, when given, are fitted alongside D.
func refitSide(red *System, poly []*mat.Dense, samples []pencilSample, basis [][]complex128, bSide bool) bool {
	nf, m, p := red.Dims()
	outer, inner := m, p
	if !bSide {
		outer, inner = p, m
	}
	terms := 1 + len(poly)
	rows, cols := 2*len(samples)*inner, nf+terms*inner
	M := mat.NewDense(rows, cols, nil)
	rhs := mat.NewVecDense(rows, nil)
	colScale := make([]float64, cols)
	var svd mat.SVD
	var sol mat.Dense
	for o := range outer {
		M.Zero()
		for k, smp := range samples {
			wk := 1 / smp.unc
			for i := range inner {
				r := 2 * (k*inner + i)
				var g complex128
				if bSide {
					g = smp.g[i*m+o]
				} else {
					g = smp.g[o*m+i]
				}
				rhs.SetVec(r, wk*real(g))
				rhs.SetVec(r+1, wk*imag(g))
				for l := range nf {
					v := basis[k][i*nf+l]
					if !bSide {
						v = basis[k][l*m+i]
					}
					M.Set(r, l, wk*real(v))
					M.Set(r+1, l, wk*imag(v))
				}
				sk := complex(wk, 0)
				for t := range terms {
					M.Set(r, nf+t*inner+i, real(sk))
					M.Set(r+1, nf+t*inner+i, imag(sk))
					sk *= smp.s
				}
			}
		}
		for l := range cols {
			colScale[l] = mat.Norm(M.ColView(l), 2)
			if colScale[l] == 0 {
				return false
			}
			for r := range rows {
				M.Set(r, l, M.At(r, l)/colScale[l])
			}
		}
		if !svd.Factorize(M, mat.SVDThin) {
			return false
		}
		rank := svd.Rank(refitRankTol)
		if rank == 0 {
			return false
		}
		svd.SolveTo(&sol, rhs, rank)
		for l := range nf {
			v := sol.At(l, 0) / colScale[l]
			if bSide {
				red.B.Set(l, o, v)
			} else {
				red.C.Set(o, l, v)
			}
		}
		for t := range terms {
			dst := red.D
			if t > 0 {
				dst = poly[t-1]
			}
			for l := range inner {
				v := sol.At(nf+t*inner+l, 0) / colScale[nf+t*inner+l]
				if bSide {
					dst.Set(l, o, v)
				} else {
					dst.Set(o, l, v)
				}
			}
		}
	}
	return true
}
