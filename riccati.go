package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// RiccatiWorkspace is reusable storage for Care and Dare problems with up to
// n states and m inputs. For Lqe and Kalman, whose problems are dual, m is
// the number of measured outputs.
//
// A workspace is not safe for concurrent use, and results computed with it
// share its storage until the next call that reuses it.
type RiccatiWorkspace struct {
	n, m    int
	scratch []float64
	used    int
	lwork   []float64
	bwork   []bool
	ipiv    []int
	x, k    []float64
	eig     []complex128
	lyap    *LyapunovWorkspace
}

// NewRiccatiWorkspace returns a workspace for problems with up to n states
// and m inputs.
func NewRiccatiWorkspace(n, m int) *RiccatiWorkspace {
	return &RiccatiWorkspace{
		n: n, m: m,
		scratch: make([]float64, 36*n*n+14*n*m+3*m*m+10*n),
		lwork:   make([]float64, 100*n+16),
		bwork:   make([]bool, 2*n),
		ipiv:    make([]int, n),
		x:       make([]float64, n*n),
		k:       make([]float64, m*n),
		eig:     make([]complex128, n),
		lyap:    NewLyapunovWorkspace(n),
	}
}

// take returns n float64s of unspecified content, valid until ws.used is
// set back.
func (ws *RiccatiWorkspace) take(n int) []float64 {
	if ws.used+n > len(ws.scratch) {
		return make([]float64, n)
	}
	v := ws.scratch[ws.used : ws.used+n : ws.used+n]
	ws.used += n
	return v
}

func (ws *RiccatiWorkspace) matrix(r, c int) blas64.General {
	return blas64.General{Rows: r, Cols: c, Stride: max(1, c), Data: ws.take(r * c)}
}

func (ws *RiccatiWorkspace) copyOf(a blas64.General) blas64.General {
	d := ws.matrix(a.Rows, a.Cols)
	copyStrided(d.Data, d.Stride, a.Data, a.Stride, a.Rows, a.Cols)
	return d
}

// RiccatiOpts holds the optional arguments of Care and Dare; nil means none.
type RiccatiOpts struct {
	// S is the optional cross-term matrix. It is read during the call.
	S *mat.Dense
	// E is the optional nonsingular descriptor matrix of E x' = Ax + Bu
	// (E x[k+1] = Ax[k] + Bu[k]), as in MATLAB icare/idare. nil means I.
	// It is read during the call.
	E *mat.Dense
	// Workspace supplies reusable scratch storage. Results may share its storage
	// until the next call that reuses the same workspace, and it must not be
	// shared across goroutines.
	Workspace *RiccatiWorkspace
	// NoScaling disables the power-of-two scaling of the states, as the
	// MATLAB icare/idare 'noscaling' option.
	NoScaling bool
	// NoCertificate has no effect.
	//
	// Deprecated: it skipped a proof stage of Dare that no longer exists.
	NoCertificate bool
}

// RiccatiResult is the stabilizing solution of Care or Dare.
//
// Care, Dare and the operations built on them (Lqr, Dlqr, Lqi, Lqrd, Lqe,
// Kalman, Kalmd) report the quality of X, MATLAB icare/idare's Report, by
// their error:
//   - nil: Newton's method converged, with a last correction of X and K
//     below 1e-8 relative.
//   - ErrAccuracyUnverified, with a non-nil result: X stabilizes, but
//     Newton's method did not converge, so X may be inaccurate (Report 1).
//   - ErrNoStabilizing, with ErrNotStabilizable (ErrNotDetectable for
//     Kalman, Lqe and Kalmd): a mode on or beyond the stability boundary is
//     uncontrollable. Alone: a mode on the boundary does not enter the cost
//     (for a filter, is not driven by noise). No stabilizing solution
//     exists (Report 3).
//   - ErrNotConverged: no stabilizing solution was found.
//   - ErrSingularEquation: X is not finite (Report 2).
//
// Every error but ErrAccuracyUnverified comes with a nil result.
type RiccatiResult struct {
	// X is the stabilizing solution, K the state-feedback gain and Eig the
	// closed-loop eigenvalues. They are caller-owned unless a workspace was
	// supplied.
	X   *mat.Dense
	K   *mat.Dense
	Eig []complex128
	// Rcnd is the reciprocal 1-norm condition estimate of U11, where
	// [U11; U21] spans the stable invariant subspace of the scaled problem
	// and X = U21·U11⁻¹. A tiny Rcnd means X may be inaccurate.
	Rcnd float64
	// explicit is EᵀXE, the solution for the model (E⁻¹A, E⁻¹B), or X
	// without E.
	explicit *mat.Dense
}

// Care solves the continuous algebraic Riccati equation:
//
//	A'X + XA - (XB+S)*R⁻¹*(B'X+S') + Q = 0
//
// A is n×n, B is n×m, Q is n×n symmetric positive semidefinite and R is m×m
// symmetric positive definite. The cross term S is zero unless opts.S is set.
//
// With opts.E, Care solves the generalized equation of MATLAB icare
// (https://www.mathworks.com/help/control/ref/icare.html)
//
//	A'XE + E'XA - (E'XB+S)*R⁻¹*(B'XE+S') + Q = 0,  K = R⁻¹*(B'XE+S')
//
// and Eig holds the generalized eigenvalues of (A-BK, E). E'XE solves the
// Care of the explicit model (E⁻¹A, E⁻¹B). A singular E returns
// ErrDescriptorSingular. Nil or NaN/Inf arguments return ErrInvalidArgument.
//
// X comes from the stable invariant subspace of the scaled Hamiltonian
// matrix, refined by Newton's method. RiccatiResult lists the errors.
func Care(A, B, Q, R *mat.Dense, opts *RiccatiOpts) (*RiccatiResult, error) {
	return solveRiccati("Care", true, ErrNotStabilizable, A, B, Q, R, opts)
}

// Dare solves the discrete algebraic Riccati equation:
//
//	A'XA - X - (A'XB+S)*(R+B'XB)⁻¹*(B'XA+S') + Q = 0
//
// A is n×n, B is n×m, Q is n×n symmetric positive semidefinite and R is m×m
// symmetric positive definite. The cross term S is zero unless opts.S is
// set. A may be singular.
//
// With opts.E, Dare solves the generalized equation of MATLAB idare
// (https://www.mathworks.com/help/control/ref/idare.html)
//
//	A'XA - E'XE - (A'XB+S)*(R+B'XB)⁻¹*(B'XA+S') + Q = 0
//
// with the same K formula, and Eig holds the generalized eigenvalues of
// (A-BK, E). E'XE solves the Dare of the explicit model (E⁻¹A, E⁻¹B). E and
// invalid arguments are handled as in Care.
//
// X comes from the stable deflating subspace of the scaled symplectic
// pencil, refined by Newton's method. RiccatiResult lists the errors.
func Dare(A, B, Q, R *mat.Dense, opts *RiccatiOpts) (*RiccatiResult, error) {
	return solveRiccati("Dare", false, ErrNotStabilizable, A, B, Q, R, opts)
}

const (
	// newtonTol bounds the last Newton correction of X and K of a nil
	// error. newtonDone ends the iteration, as the next correction would
	// be at rounding level; so does a correction below newtonStall that no
	// longer shrinks.
	newtonTol   = 1e-8
	newtonDone  = 1e-10
	newtonStall = 1e-6
	newtonSteps = 40
)

var (
	// errNoCandidate reports a Riccati pencil without a usable stable
	// subspace.
	errNoCandidate = fmt.Errorf("no stabilizing solution found: %w", ErrNotConverged)
	errNewton      = fmt.Errorf("Newton's method did not converge: %w", ErrAccuracyUnverified)
	// errSingularBasis reports a stable subspace whose basis U11 is
	// singular (MATLAB icare/idare Report 2).
	errSingularBasis = fmt.Errorf("stable subspace basis U11 is singular, X is not finite: %w", ErrSingularEquation)
)

// riccatiProblem is the explicit equation (E eliminated) in the scaled
// states x̂ = diag(t)·x.
type riccatiProblem struct {
	continuous bool
	n, m       int
	a, b       ddMatrix       // lo.Data is nil without E
	q, r, s    blas64.General // s.Data is nil without a cross term
	t          []float64
	// abar, bbar and qbar are the equation with S = 0 and R = I:
	// Ā = A − BR⁻¹Sᵀ, B̄ = BU⁻¹ and Q̄ = Q − SR⁻¹Sᵀ, where chol is U of
	// R = UᵀU and sbar is SU⁻¹.
	abar, bbar, qbar, sbar blas64.General
	chol                   blas64.Triangular
	// pe, pa and pb are E, A − BR⁻¹Sᵀ and BU⁻¹ of the descriptor model with
	// balanced rows, which carry an ill-conditioned E to the subspace method
	// without E⁻¹. pe.Data is nil without E, and pa and pb are then Ā and B̄.
	pe, pa, pb blas64.General
	// delta is the last Newton correction of X.
	delta blas64.General
	ws    *RiccatiWorkspace
}

// solveRiccati is Care (continuous) or Dare; unsolvable is the error that
// ErrNoStabilizing carries when a mode is uncontrollable.
func solveRiccati(op string, continuous bool, unsolvable error, A, B, Q, R *mat.Dense, opts *RiccatiOpts) (*RiccatiResult, error) {
	if opts == nil {
		opts = &RiccatiOpts{}
	}
	fail := func(err error) (*RiccatiResult, error) { return nil, fmt.Errorf("%s: %w", op, err) }
	if err := validateRiccati(op, A, B, Q, R, opts); err != nil {
		return nil, err
	}
	n, m := B.Dims()
	ws := opts.Workspace
	if ws == nil {
		ws = NewRiccatiWorkspace(n, m)
	} else if ws.n < n || ws.m < m {
		return fail(fmt.Errorf("workspace sized for n=%d m=%d, need n=%d m=%d: %w", ws.n, ws.m, n, m, ErrDimensionMismatch))
	}
	ws.used = 0
	var ex *explicitDescriptor
	Ag, Bg := A, B
	var dA, dB *mat.Dense
	if opts.E != nil && !isIdentityDescriptor(opts.E) {
		var err error
		if ex, err = newExplicitDescriptor(opts.E); err != nil {
			return fail(err)
		}
		A, dA = ex.refined(blas.NoTrans, A)
		B, dB = ex.refined(blas.NoTrans, B)
	}
	p, err := newRiccatiProblem(continuous, A, B, Q, R, opts.S, ws)
	if err != nil {
		return fail(err)
	}
	if ex != nil {
		p.setDescriptor(opts.E, Ag, Bg)
		p.a.lo, p.b.lo = ws.copyOf(dA.RawMatrix()), ws.copyOf(dB.RawMatrix())
	}
	if !opts.NoScaling {
		p.balance()
	}
	res, err := p.solve()
	// The fast modes of a nearly singular E pass for uncontrollable ones.
	if (err != nil || p.nearBoundary(res.Eig)) && (ex == nil || ex.lu.Cond() < 1/math.Sqrt(eps())) {
		ok, serr := isStabilizable(op, A, B, continuous)
		switch {
		case serr == nil && !ok:
			return fail(fmt.Errorf("%w: a mode on or beyond the stability boundary: %w", ErrNoStabilizing, unsolvable))
		case p.boundaryModeCostless():
			return fail(fmt.Errorf("%w: a mode on the stability boundary does not enter the cost", ErrNoStabilizing))
		}
	}
	if res == nil {
		return fail(err)
	}
	res.explicit = res.X
	if ex != nil {
		res.X = ex.generalized(res.X)
		if !finiteSlice(res.X.RawMatrix().Data) {
			return fail(errSingularBasis)
		}
		// E⁻¹ can amplify the error of EᵀXE.
		if d := ex.generalized(p.correction()); err == nil && !(denseNorm(d) <= newtonTol*denseNorm(res.X)) {
			err = errNewton
		}
	}
	if err != nil {
		return res, fmt.Errorf("%s: %w", op, err)
	}
	return res, nil
}

func validateRiccati(op string, A, B, Q, R *mat.Dense, opts *RiccatiOpts) error {
	for _, a := range []struct {
		name string
		m    *mat.Dense
	}{{"A", A}, {"B", B}, {"Q", Q}, {"R", R}, {"S", opts.S}, {"E", opts.E}} {
		if a.m == nil && (a.name == "S" || a.name == "E") {
			continue
		}
		if err := requireFiniteDense(op, a.name, a.m); err != nil {
			return err
		}
	}
	n, _ := A.Dims()
	_, m := B.Dims()
	for _, a := range []struct {
		name string
		m    *mat.Dense
		r, c int
	}{{"A", A, n, n}, {"B", B, n, m}, {"Q", Q, n, n}, {"R", R, m, m}, {"S", opts.S, n, m}, {"E", opts.E, n, n}} {
		if a.m == nil {
			continue
		}
		if r, c := a.m.Dims(); r != a.r || c != a.c {
			return fmt.Errorf("%s: %s is %d×%d, want %d×%d: %w", op, a.name, r, c, a.r, a.c, ErrDimensionMismatch)
		}
	}
	if n == 0 {
		return fmt.Errorf("%s: Riccati problem has no states: %w", op, ErrDimensionMismatch)
	}
	if !isSymmetric(Q, eps()*denseNorm(Q)) {
		return fmt.Errorf("%s: Q: %w", op, ErrNotSymmetric)
	}
	if !isSymmetric(R, eps()*denseNorm(R)) {
		return fmt.Errorf("%s: R: %w", op, ErrNotSymmetric)
	}
	if denseNorm(Q) != 0 && !isPSD(Q) {
		return fmt.Errorf("%s: Q: %w", op, ErrNotPSD)
	}
	return nil
}

// explicitDescriptor solves with a nonsingular E.
type explicitDescriptor struct {
	e  *mat.Dense
	lu mat.LU
}

func newExplicitDescriptor(E *mat.Dense) (*explicitDescriptor, error) {
	d := &explicitDescriptor{e: E}
	d.lu.Factorize(E)
	if luNearSingular(&d.lu) && eRankDeficient(E, &d.lu) {
		return nil, fmt.Errorf("E: %w", ErrDescriptorSingular)
	}
	return d, nil
}

// solve returns E⁻¹B or, transposed, E⁻ᵀB.
func (d *explicitDescriptor) solve(trans blas.Transpose, B *mat.Dense) *mat.Dense {
	x, _ := d.refined(trans, B)
	return x
}

// refined returns E⁻¹B or, transposed, E⁻ᵀB, refined with double-double
// residuals so that an ill-conditioned E costs no accuracy, and the
// remainder that the rounding of x left.
func (d *explicitDescriptor) refined(trans blas.Transpose, B *mat.Dense) (x, lo *mat.Dense) {
	n, m := B.Dims()
	t := trans == blas.Trans
	x, lo = mat.NewDense(n, m, nil), mat.NewDense(n, m, nil)
	// A mat.Condition error still leaves the solution, which the
	// refinement below corrects.
	_ = d.lu.SolveTo(x, t, B)
	b := B.RawMatrix()
	prev := math.Inf(1)
	for range 5 {
		res := newDDMatrix(n, m)
		copyStrided(res.hi.Data, m, b.Data, b.Stride, n, m)
		res.addMul(-1, ddOf(d.e.RawMatrix()), t, ddOf(x.RawMatrix()), false)
		dx := mat.NewDense(n, m, nil)
		_ = d.lu.SolveTo(dx, t, res.round())
		step := denseNorm(dx)
		if xn := denseNorm(x); step <= eps()*xn || step >= prev/2 && step < math.Sqrt(eps())*xn {
			return x, dx
		}
		if !(step < prev/2) {
			break
		}
		x.Add(x, dx)
		prev = step
	}
	return x, lo
}

// generalized returns E⁻ᵀYE⁻¹ of a symmetric Y.
func (d *explicitDescriptor) generalized(Y *mat.Dense) *mat.Dense {
	x := d.solve(blas.Trans, mat.DenseCopyOf(d.solve(blas.Trans, Y).T()))
	symmetrize(x.RawMatrix().Data, x.RawMatrix().Rows, x.RawMatrix().Stride)
	return x
}

// newRiccatiProblem reduces the equation to S = 0, R = I.
func newRiccatiProblem(continuous bool, A, B, Q, R, S *mat.Dense, ws *RiccatiWorkspace) (*riccatiProblem, error) {
	n, m := B.Dims()
	p := &riccatiProblem{continuous: continuous, n: n, m: m, ws: ws,
		a: ddOf(ws.copyOf(A.RawMatrix())), b: ddOf(ws.copyOf(B.RawMatrix())), q: ws.copyOf(Q.RawMatrix()), r: ws.copyOf(R.RawMatrix())}
	if S != nil && !allZeroDense(S) {
		p.s = ws.copyOf(S.RawMatrix())
	}
	u := ws.copyOf(p.r)
	if !impl.Dpotrf(blas.Upper, m, u.Data, u.Stride) {
		return nil, ErrSingularR
	}
	p.chol = blas64.Triangular{Uplo: blas.Upper, Diag: blas.NonUnit, N: m, Data: u.Data, Stride: u.Stride}
	p.qbar = ws.copyOf(p.q)
	if p.s.Data != nil {
		p.sbar = ws.copyOf(p.s)
		blas64.Trsm(blas.Right, blas.NoTrans, 1, p.chol, p.sbar)
		blas64.Gemm(blas.NoTrans, blas.Trans, -1, p.sbar, p.sbar, 1, p.qbar)
	}
	p.abar, p.bbar = p.normalized(p.a.hi, p.b.hi)
	p.pa, p.pb = p.abar, p.bbar
	p.t = ws.take(n)
	for i := range p.t {
		p.t[i] = 1
	}
	p.delta = ws.matrix(n, n)
	return p, nil
}

// normalized returns A − BR⁻¹Sᵀ and BU⁻¹.
func (p *riccatiProblem) normalized(a, b blas64.General) (abar, bbar blas64.General) {
	abar, bbar = p.ws.copyOf(a), p.ws.copyOf(b)
	blas64.Trsm(blas.Right, blas.NoTrans, 1, p.chol, bbar)
	if p.sbar.Data != nil {
		blas64.Gemm(blas.NoTrans, blas.Trans, -1, bbar, p.sbar, 1, abar)
	}
	return abar, bbar
}

// setDescriptor sets pe, pa and pb from the given descriptor model.
func (p *riccatiProblem) setDescriptor(E, A, B *mat.Dense) {
	p.pe = p.ws.copyOf(E.RawMatrix())
	p.pa, p.pb = p.normalized(A.RawMatrix(), B.RawMatrix())
	n := p.n
	for i := range n {
		e, a := p.pe.Data[i*n:(i+1)*n], p.pa.Data[i*n:(i+1)*n]
		s := 1 / pow2Near(max(maxAbsSlice(e), maxAbsSlice(a)))
		for j := range n {
			e[j] *= s
			a[j] *= s
		}
		for j := range p.m {
			p.pb.Data[i*p.m+j] *= s
		}
	}
}

// balance applies the state scaling that balances [Ā B̄; C̄ 0], with C̄ the
// row √diag(Q̄) and B̄ brought to its norm.
func (p *riccatiProblem) balance() {
	n, m, ws := p.n, p.m, p.ws
	used := ws.used
	a, b, c := ws.copyOf(p.abar), ws.copyOf(p.bbar), ws.matrix(1, n)
	for i := range n {
		c.Data[i] = math.Sqrt(max(0, p.qbar.Data[i*n+i]))
	}
	if bn, cn := generalNorm(b), generalNorm(c); bn > 0 && cn > 0 && !math.IsInf(cn/bn, 0) {
		blas64.Scal(cn/bn, blas64.Vector{N: n * m, Data: b.Data, Inc: 1})
	}
	br := balancedRealization{n: n, m: m, p: 1, a: a.Data, b: b.Data, c: c.Data}
	br.balance(p.t)
	ws.used = used
	t := p.t
	rows := func(g blas64.General, f func(i, j int) float64) {
		for i := range g.Rows {
			for j := range g.Cols {
				g.Data[i*g.Stride+j] *= f(i, j)
			}
		}
	}
	similar := func(i, j int) float64 { return t[i] / t[j] }
	congruent := func(i, j int) float64 { return 1 / (t[i] * t[j]) }
	rows(p.a.hi, similar)
	rows(p.a.lo, similar)
	rows(p.abar, similar)
	if p.pe.Data != nil {
		rows(p.pe, func(_, j int) float64 { return 1 / t[j] })
		rows(p.pa, func(_, j int) float64 { return 1 / t[j] })
	}
	rows(p.q, congruent)
	rows(p.qbar, congruent)
	rows(p.b.hi, func(i, _ int) float64 { return t[i] })
	rows(p.b.lo, func(i, _ int) float64 { return t[i] })
	rows(p.bbar, func(i, _ int) float64 { return t[i] })
	if p.s.Data != nil {
		rows(p.s, func(i, _ int) float64 { return 1 / t[i] })
	}
}

// solve tries the subspace method at a few cost scales σ (the equation of
// Q̄/σ and √σB̄ has the solution X/σ) and returns the first solution on which
// Newton's method converges, else the one it moved least with
// ErrAccuracyUnverified.
func (p *riccatiProblem) solve() (*RiccatiResult, error) {
	n, m, ws := p.n, p.m, p.ws
	x := blas64.General{Rows: n, Cols: n, Stride: n, Data: ws.x[:n*n]}
	k := blas64.General{Rows: m, Cols: n, Stride: n, Data: ws.k[:m*n]}
	eig := ws.eig[:n]
	mark := ws.used
	var best *RiccatiResult
	bestStep, tried := math.Inf(1), []float64(nil)
	var firstErr error
	result := func(rcnd float64) *RiccatiResult {
		r := &RiccatiResult{X: mat.NewDense(n, n, x.Data), K: mat.NewDense(m, n, k.Data), Eig: eig, Rcnd: rcnd}
		for i := range n {
			for j := range n {
				x.Data[i*n+j] *= p.t[i] * p.t[j]
			}
		}
		for i := range m {
			for j := range n {
				k.Data[i*n+j] *= p.t[j]
			}
		}
		return r
	}
	attempt := func(sigma float64) (xnorm float64, done *RiccatiResult) {
		if !(sigma > 0) || slices.Contains(tried, sigma) {
			return 0, nil
		}
		tried = append(tried, sigma)
		ws.used = mark
		rcnd, err := p.subspaceSolution(sigma, x)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			return 0, nil
		}
		xnorm = generalNorm(x)
		step, ok := p.newton(x, k, eig)
		step = max(step, p.gainRounding(k, eig))
		switch {
		case !ok:
			if firstErr == nil {
				firstErr = errNoCandidate
			}
		case step <= newtonTol:
			return xnorm, result(rcnd)
		case step < bestStep || best == nil:
			r := result(rcnd)
			best, bestStep = &RiccatiResult{X: mat.DenseCopyOf(r.X), K: mat.DenseCopyOf(r.K), Eig: slices.Clone(eig), Rcnd: rcnd}, step
		}
		return xnorm, nil
	}
	sigma := p.costScale()
	xnorm, done := attempt(sigma)
	if done == nil && xnorm > 0 {
		_, done = attempt(pow2Near(xnorm))
	}
	for _, s := range []float64{1, 0x1p20 * sigma, 0x1p-20 * sigma} {
		if done != nil {
			return done, nil
		}
		_, done = attempt(s)
	}
	switch {
	case done != nil:
		return done, nil
	case best != nil:
		return best, errNewton
	}
	return nil, firstErr
}

// costScale is the σ that balances the blocks σB̄B̄ᵀ and Q̄/σ (SLICOT SB02MD,
// SCAL = 'G').
func (p *riccatiProblem) costScale() float64 {
	q, b := generalNorm(p.qbar), generalNorm(p.bbar)
	if s := math.Sqrt(q) / b; s > 0 && !math.IsInf(s, 0) {
		return pow2Near(s)
	}
	return 1
}

// subspaceSolution writes to x the solution from the stable subspace
// [U1; U2] of the Hamiltonian matrix
//
//	[Ā  −Ĝ; −Q̂  −Āᵀ]
//
// or, discrete, of the symplectic pencil
//
//	[Ā  0; −Q̂  I] − λ[I  Ĝ; 0  Āᵀ]
//
// with Ĝ = σB̄B̄ᵀ and Q̂ = Q̄/σ, and returns the condition estimate of U1.
// With E, the descriptor model (pe, pa, pb) takes the place of (I, Ā, B̄);
// the pencil is then
//
//	[Ā  −Ĝ; −Q̂  −Āᵀ] − λ[E  0; 0  Eᵀ]  or  [Ā  0; −Q̂  Eᵀ] − λ[E  Ĝ; 0  Āᵀ].
func (p *riccatiProblem) subspaceSolution(sigma float64, x blas64.General) (float64, error) {
	n, ws := p.n, p.ws
	nn := 2 * n
	h, z := ws.matrix(nn, nn), ws.matrix(nn, nn)
	block := func(g blas64.General, i, j int) blas64.General {
		return blas64.General{Rows: n, Cols: n, Stride: nn, Data: g.Data[i*n*nn+j*n:]}
	}
	set := func(dst blas64.General, f float64, src blas64.General, trans bool) {
		for i := range n {
			for j := range n {
				if trans {
					dst.Data[i*nn+j] = f * src.Data[j*n+i]
				} else {
					dst.Data[i*nn+j] = f * src.Data[i*n+j]
				}
			}
		}
	}
	setE := func(dst blas64.General, trans bool) {
		if p.pe.Data != nil {
			set(dst, 1, p.pe, trans)
			return
		}
		for i := range n {
			dst.Data[i*nn+i] = 1
		}
	}
	clear(h.Data)
	set(block(h, 0, 0), 1, p.pa, false)
	set(block(h, 1, 0), -1/sigma, p.qbar, false)
	wr, wi := ws.take(nn), ws.take(nn)
	var sdim int
	var ok bool
	if p.continuous {
		blas64.Gemm(blas.NoTrans, blas.Trans, -sigma, p.pb, p.pb, 0, block(h, 0, 1))
		set(block(h, 1, 1), -1, p.pa, true)
	} else {
		setE(block(h, 1, 1), true)
	}
	if p.continuous && p.pe.Data == nil {
		stable := func(wr, _ float64) bool { return wr < 0 }
		var query [1]float64
		impl.Dgees(lapack.SchurHess, lapack.SortSelected, stable, nn, h.Data, nn, wr, wi, z.Data, nn, query[:], -1, ws.bwork)
		if lwork := int(query[0]); len(ws.lwork) < lwork {
			ws.lwork = make([]float64, lwork)
		}
		sdim, ok = impl.Dgees(lapack.SchurHess, lapack.SortSelected, stable, nn, h.Data, nn, wr, wi, z.Data, nn, ws.lwork, len(ws.lwork), ws.bwork)
	} else {
		j := ws.matrix(nn, nn)
		clear(j.Data)
		setE(block(j, 0, 0), false)
		stable := func(ar, _, b float64) bool { return ar*b < 0 }
		if p.continuous {
			setE(block(j, 1, 1), true)
		} else {
			blas64.Gemm(blas.NoTrans, blas.Trans, sigma, p.pb, p.pb, 0, block(j, 0, 1))
			set(block(j, 1, 1), 1, p.pa, true)
			stable = func(ar, ai, b float64) bool { return math.Hypot(ar, ai) < math.Abs(b) }
		}
		sdim, ok = stableDeflatingQZ(nn, h.Data, j.Data, ws.copyOf(h).Data, ws.copyOf(j).Data, stable, wr, wi, ws.take(nn), z.Data, &ws.lwork, ws.bwork)
	}
	if !ok {
		return 0, ErrSchurFailed
	}
	if sdim != n {
		return 0, errNoCandidate
	}
	u1 := ws.copyOf(block(z, 0, 0))
	u2 := ws.copyOf(block(z, 1, 0))
	if p.pe.Data != nil {
		blas64.Gemm(blas.Trans, blas.NoTrans, 1, p.pe, block(z, 1, 0), 0, u2)
	}
	if len(ws.lwork) < 4*n {
		ws.lwork = make([]float64, 4*n)
	}
	anorm := impl.Dlange(lapack.MaxColumnSum, n, n, u1.Data, n, ws.lwork)
	if !impl.Dgetrf(n, n, u1.Data, n, ws.ipiv[:n]) {
		return 0, errSingularBasis
	}
	rcnd := impl.Dgecon(lapack.MaxColumnSum, n, u1.Data, n, anorm, ws.lwork, make([]int, n))
	for i := range n {
		for j := range n {
			x.Data[i*n+j] = sigma * u2.Data[j*n+i]
		}
	}
	impl.Dgetrs(blas.Trans, n, n, u1.Data, n, ws.ipiv[:n], x.Data, n)
	symmetrize(x.Data, n, n)
	if !finiteSlice(x.Data) {
		return 0, errSingularBasis
	}
	return rcnd, nil
}

// newton refines x and its gain k in place by Newton's method (Kleinman's
// iteration, or Hewer's when discrete) and returns the last correction,
// relative to x and k as the caller sees them, with the closed-loop
// eigenvalues in eig. From a stabilizing k the iteration converges to the
// stabilizing solution. It solves for corrections of a double-double
// residual, whose size is therefore the error of x. ok is false when k does
// not stabilize.
func (p *riccatiProblem) newton(x, k blas64.General, eig []complex128) (last float64, ok bool) {
	ws := p.ws
	clear(k.Data)
	// From k = 0 the update below gives the gain of x.
	if !p.updateGain(x, k) {
		return 0, false
	}
	last = math.Inf(1)
	x0, k0 := ws.copyOf(x), ws.copyOf(k)
	eig0 := make([]complex128, p.n)
	mark := ws.used
	growing := 0
	for range newtonSteps {
		ws.used = mark
		copy(x0.Data, x.Data)
		copy(k0.Data, k.Data)
		copy(eig0, eig)
		step, stable := p.newtonStep(x, k, eig)
		if !stable {
			copy(x.Data, x0.Data)
			copy(k.Data, k0.Data)
			copy(eig, eig0)
			return last, ok
		}
		ok = true
		if step <= newtonDone || step <= newtonStall && step > last/4 {
			return step, true
		}
		if step >= last {
			if growing++; growing == 3 && step < 1e-4 {
				return step, true
			}
		}
		last = step
	}
	return last, true
}

// gainRounding bounds the relative error of X from the rounding of k: it
// moves A − BK by δ = eps·‖B‖‖K‖, and X, which is stationary in K, by the
// square of δ over the distance of the closed loop to instability.
func (p *riccatiProblem) gainRounding(k blas64.General, eig []complex128) float64 {
	margin := math.Inf(1)
	for _, l := range eig {
		margin = min(margin, poleStabilityMargin(l, p.continuous))
	}
	d := eps() * generalNorm(p.b.hi) * generalNorm(k) / margin
	return d * d
}

// correction is the last Newton correction in the caller's states.
func (p *riccatiProblem) correction() *mat.Dense {
	d := mat.NewDense(p.n, p.n, nil)
	d.Apply(func(i, j int, v float64) float64 { return v * p.t[i] * p.t[j] }, mat.NewDense(p.n, p.n, p.delta.Data))
	return d
}

// newtonStep replaces x by x + Δ, where Δ solves the closed-loop Lyapunov
// equation for the residual of (x, k), and k by the gain of the new x.
func (p *riccatiProblem) newtonStep(x, k blas64.General, eig []complex128) (float64, bool) {
	n, ws := p.n, p.ws
	ak, y := p.closedLoop(k), p.dd(n, n)
	y.addMul(1, ddOf(x), false, ak, false)
	res := p.residual(x, k, ak, y)
	akT, q := ws.matrix(n, n), res.roundTo(ws.matrix(n, n))
	for i := range n {
		for j := range n {
			akT.Data[i*n+j] = ak.hi.Data[j*n+i]
		}
	}
	symmetrize(q.Data, n, n)
	schur, err := newSchurLyapunov(mat.NewDense(n, n, akT.Data), n, !p.continuous, ws.lyap)
	if err != nil {
		return 0, false
	}
	for i := range n {
		eig[i] = complex(ws.lyap.wr[i], ws.lyap.wi[i])
		if poleStabilityMargin(eig[i], p.continuous) <= 0 {
			return 0, false
		}
	}
	delta := p.delta
	if schur.solve(q.Data, n, delta.Data) != nil || !finiteSlice(delta.Data) {
		return 0, false
	}
	k0 := ws.copyOf(k)
	for i, d := range delta.Data {
		x.Data[i] += d
	}
	if !p.updateGain(x, k) {
		return 0, false
	}
	if p.zeroSolution(x) {
		clear(x.Data)
		clear(k.Data)
		return 0, p.updateGain(x, k)
	}
	for i, v := range k.Data {
		k0.Data[i] -= v
	}
	t := p.t
	return max(
		relativeSize(delta, x, func(i, j int) float64 { return t[i] * t[j] }),
		relativeSize(k0, k, func(_, j int) float64 { return t[j] })), true
}

// zeroSolution reports an x that is the rounding of the exact solution 0 of
// an equation with Q̄ = 0.
func (p *riccatiProblem) zeroSolution(x blas64.General) bool {
	if generalNorm(p.qbar) > 0 {
		return false
	}
	b := generalNorm(p.bbar)
	return generalNorm(x)*b*b <= 1e-12*generalNorm(p.abar)
}

// closedLoop is A − BK.
func (p *riccatiProblem) closedLoop(k blas64.General) ddMatrix {
	ak := p.dd(p.n, p.n)
	copy(ak.hi.Data, p.a.hi.Data)
	copy(ak.lo.Data, p.a.lo.Data)
	ak.addMul(-1, p.b, false, ddOf(k), false)
	ak.normalize()
	return ak
}

func (p *riccatiProblem) dd(r, c int) ddMatrix {
	d := ddMatrix{p.ws.matrix(r, c), p.ws.matrix(r, c)}
	clear(d.hi.Data)
	clear(d.lo.Data)
	return d
}

// residual returns the residual of the Lyapunov equation for the cost of
// the gain k,
//
//	continuous: AkᵀX + XAk + Q + KᵀRK − SK − KᵀSᵀ
//	discrete:   AkᵀXAk − X + Q + KᵀRK − SK − KᵀSᵀ
//
// given Ak = A − BK and y = X·Ak.
func (p *riccatiProblem) residual(x, k blas64.General, ak, y ddMatrix) ddMatrix {
	n := p.n
	res := p.dd(n, n)
	copy(res.hi.Data, p.q.Data)
	for i := range n {
		for j := range n {
			ij := i*n + j
			if p.continuous {
				ddAdd(&res.hi.Data[ij], &res.lo.Data[ij], y.hi.Data[ij], y.lo.Data[ij])
				ddAdd(&res.hi.Data[ij], &res.lo.Data[ij], y.hi.Data[j*n+i], y.lo.Data[j*n+i])
			} else {
				ddAdd(&res.hi.Data[ij], &res.lo.Data[ij], -x.Data[ij], 0)
			}
		}
	}
	if !p.continuous {
		res.addMul(1, ak, true, y, false)
	}
	rk := p.dd(p.m, n)
	rk.addMul(1, ddOf(p.r), false, ddOf(k), false)
	res.addMul(1, ddOf(k), true, rk, false)
	if p.s.Data != nil {
		res.addMul(-1, ddOf(p.s), false, ddOf(k), false)
		res.addMul(-1, ddOf(k), true, ddOf(p.s), true)
	}
	return res
}

// updateGain corrects k to the gain of x by the solution of
//
//	W·δK = BᵀX + Sᵀ − RK          (continuous, W = R)
//	W·δK = BᵀX(A − BK) + Sᵀ − RK  (discrete, W = R + BᵀXB)
//
// whose right-hand side in double-double arithmetic keeps the digits that
// forming the gain directly would lose.
func (p *riccatiProblem) updateGain(x, k blas64.General) bool {
	n, m := p.n, p.m
	g := p.dd(m, n)
	if p.s.Data != nil {
		for i := range m {
			for j := range n {
				g.hi.Data[i*n+j] = p.s.Data[j*m+i]
			}
		}
	}
	g.addMul(-1, ddOf(p.r), false, ddOf(k), false)
	bt := p.dd(m, n)
	bt.addMul(1, p.b, true, ddOf(x), false)
	w := p.dd(m, m)
	copy(w.hi.Data, p.r.Data)
	if p.continuous {
		for i := range g.hi.Data {
			ddAdd(&g.hi.Data[i], &g.lo.Data[i], bt.hi.Data[i], bt.lo.Data[i])
		}
	} else {
		g.addMul(1, bt, false, p.closedLoop(k), false)
		w.addMul(1, bt, false, p.b, false)
	}
	wr, dk := w.roundTo(p.ws.matrix(m, m)), g.roundTo(p.ws.matrix(m, n))
	symmetrize(wr.Data, m, m)
	if !impl.Dpotrf(blas.Upper, m, wr.Data, m) {
		return false
	}
	impl.Dpotrs(blas.Upper, m, n, wr.Data, m, dk.Data, n)
	for i, d := range dk.Data {
		k.Data[i] += d
	}
	return finiteSlice(k.Data)
}

// nearBoundary reports a closed-loop eigenvalue so close to the stability
// boundary that rounding may have moved it there from the boundary itself.
func (p *riccatiProblem) nearBoundary(eig []complex128) bool {
	tol := float64(p.n) * math.Sqrt(eps())
	for _, l := range eig {
		if poleStabilityMargin(l, p.continuous) <= tol*max(1, cmplx.Abs(l)) {
			return true
		}
	}
	return false
}

// boundaryModeCostless reports a mode of Ā on the stability boundary that
// Q̄ does not see: it stays an eigenvalue of the Hamiltonian matrix, so no
// stabilizing solution exists.
func (p *riccatiProblem) boundaryModeCostless() bool {
	A := mat.DenseCopyOf(mat.NewDense(p.n, p.n, slices.Clone(p.abar.Data)).T())
	var ed mat.Eigen
	if !ed.Factorize(A, mat.EigenNone) {
		return false
	}
	Q, lams := mat.NewDense(p.n, p.n, slices.Clone(p.qbar.Data)), ed.Values(nil)
	// boundaryPBHDeficient leaves simple modes off the real axis to its
	// callers.
	pbh, an := newPBHSolver(A, Q), frobNorm(A)
	for _, l := range lams {
		at, d := projectToStabilityBoundary(l, p.continuous)
		floor := float64(p.n*p.n) * eps() * an
		if d <= floor && pbh.sigmaMin(at) <= floor {
			return true
		}
	}
	return boundaryPBHDeficient(A, Q, lams, p.continuous, false)
}

// poleStabilityMargin is the distance of λ inside the stability boundary,
// negative outside.
func poleStabilityMargin(l complex128, continuous bool) float64 {
	if continuous {
		return -real(l)
	}
	return 1 - cmplx.Abs(l)
}

// relativeSize returns ‖w∘d‖/‖w∘x‖, the larger of the Frobenius and 1-norm
// ratios, with entry weights w.
func relativeSize(d, x blas64.General, w func(i, j int) float64) float64 {
	var df, xf, d1, x1 float64
	for j := range d.Cols {
		var dc, xc float64
		for i := range d.Rows {
			dv, xv := math.Abs(w(i, j)*d.Data[i*d.Stride+j]), math.Abs(w(i, j)*x.Data[i*x.Stride+j])
			df, xf = math.Hypot(df, dv), math.Hypot(xf, xv)
			dc, xc = dc+dv, xc+xv
		}
		d1, x1 = max(d1, dc), max(x1, xc)
	}
	if df == 0 {
		return 0
	}
	return max(df/xf, d1/x1)
}

func generalNorm(a blas64.General) float64 {
	return impl.Dlange(lapack.Frobenius, a.Rows, a.Cols, a.Data, max(1, a.Stride), nil)
}

// pow2Near returns the power of two nearest v within [2⁻⁵⁰⁰, 2⁵⁰⁰].
func pow2Near(v float64) float64 {
	frac, e := math.Frexp(v)
	if frac < math.Sqrt2/2 {
		e--
	}
	return math.Ldexp(1, min(max(e, -500), 500))
}

func finiteSlice(v []float64) bool {
	for _, x := range v {
		if !isFinite(x) {
			return false
		}
	}
	return true
}

// stableDeflatingQZ writes to vectors the right Schur vectors Z of the
// generalized Schur form of the nn×nn pencil (h, j), a copy of (h0, j0),
// ordered so that the sdim eigenvalues selected by stable lead, with the
// eigenvalues in alphaR, alphaI, beta; h and j are overwritten. A reorder
// that Dgges rejects (a borderline swap, Netlib DTGEX2 parity) is retried
// on the reciprocal pencil (j, h), whose deflating subspaces are the same,
// and kept only when its eigenvalues match the first run's one to one
// (qzRetryConsistent); ok is false otherwise.
func stableDeflatingQZ(nn int, h, j, h0, j0 []float64, stable func(ar, ai, b float64) bool,
	alphaR, alphaI, beta, vectors []float64, work *[]float64, bwork []bool) (sdim int, ok bool) {
	var workQuery [1]float64
	impl.Dgges(lapack.SchurNone, lapack.SchurHess, lapack.SortSelected, stable,
		nn, h, nn, j, nn, alphaR, alphaI, beta, nil, 1, vectors, nn, workQuery[:], -1, bwork)
	lwork := int(workQuery[0])
	if len(*work) < lwork {
		*work = make([]float64, lwork)
	}
	sdim, ok = impl.Dgges(lapack.SchurNone, lapack.SchurHess, lapack.SortSelected, stable,
		nn, h, nn, j, nn, alphaR, alphaI, beta, nil, 1, vectors, nn, *work, lwork, bwork)
	if ok {
		return sdim, !splitsQZBlock(h, j, nn, sdim)
	}
	first := make([]float64, 3*nn)
	copy(first, alphaR)
	copy(first[nn:], alphaI)
	copy(first[2*nn:], beta)
	copy(h, h0)
	copy(j, j0)
	reciprocal := func(ar, ai, b float64) bool { return stable(qzReciprocal(ar, ai, b)) }
	sdim, ok = impl.Dgges(lapack.SchurNone, lapack.SchurHess, lapack.SortSelected, reciprocal,
		nn, j, nn, h, nn, alphaR, alphaI, beta, nil, 1, vectors, nn, *work, lwork, bwork)
	for i := range nn {
		alphaR[i], alphaI[i], beta[i] = qzReciprocal(alphaR[i], alphaI[i], beta[i])
	}
	return sdim, ok && !splitsQZBlock(h, j, nn, sdim) && qzRetryConsistent(first, alphaR, alphaI, beta, stable)
}
