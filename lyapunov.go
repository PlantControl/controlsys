package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// LyapunovWorkspace pre-allocates buffers for repeated Lyap/DLyap calls.
// The returned *mat.Dense shares backing storage with the workspace;
// callers who keep results across calls must copy them.
type LyapunovWorkspace struct {
	aData      []float64
	wr, wi     []float64
	vs         []float64
	work       []float64
	tmp, w     []float64
	blocks     []int
	blockStart []int
	buf        []float64
	refine     []float64
}

// LyapunovOpts configures Lyap and DLyap; a nil *LyapunovOpts allocates
// fresh storage.
type LyapunovOpts struct {
	// Workspace supplies reusable scratch storage. Results may share its storage
	// until the next call that reuses the same workspace.
	Workspace *LyapunovWorkspace
}

func reuseSlice(ws **LyapunovWorkspace, n int, field func(*LyapunovWorkspace) *[]float64) []float64 {
	if *ws != nil {
		p := field(*ws)
		if len(*p) >= n {
			return (*p)[:n]
		}
		*p = make([]float64, n)
		return *p
	}
	return make([]float64, n)
}

func reuseIntSlice(ws *LyapunovWorkspace, n int, field func(*LyapunovWorkspace) *[]int) []int {
	if ws != nil {
		p := field(ws)
		if cap(*p) < n {
			*p = make([]int, 0, n)
		} else {
			*p = (*p)[:0]
		}
		return *p
	}
	return make([]int, 0, n)
}

// NewLyapunovWorkspace preallocates scratch storage for n×n Lyap/DLyap
// problems; it grows on demand. A workspace is not safe for concurrent use.
func NewLyapunovWorkspace(n int) *LyapunovWorkspace {
	return &LyapunovWorkspace{
		aData:      make([]float64, n*n),
		wr:         make([]float64, n),
		wi:         make([]float64, n),
		vs:         make([]float64, n*n),
		work:       make([]float64, n*50),
		tmp:        make([]float64, n*n),
		w:          make([]float64, n*n),
		blocks:     make([]int, 0, n),
		blockStart: make([]int, 0, n),
		buf:        make([]float64, n*2),
	}
}

// lyapunovTau is the relative accuracy of a Lyap or DLyap result returned
// with a nil error.
const lyapunovTau = 1e-10

// lyapunovEasyTau is the estimated error below which a solution is accepted
// without refinement. It is well under lyapunovTau because the estimate can
// be low by two digits on an ill-conditioned equation.
const lyapunovEasyTau = 1e-12

// lyapunovSingularCorrection is the relative correction of X from which the
// rounding of A alone decides the solution.
const lyapunovSingularCorrection = 0.1

var errLyapunovSingular = fmt.Errorf("equation singular to rounding: %w", ErrSingularEquation)

// Lyap solves the continuous Lyapunov equation
//
//	A*X + X*A' + Q = 0
//
// A is n×n, Q is n×n symmetric. Returns X (n×n symmetric). An Inf or NaN
// entry of A or Q returns ErrInvalidArgument, of X ErrOverflow.
//
// X is refined with residuals in twice the working precision, to a relative
// accuracy of 1e-10. As MATLAB lyap errors when the solution does not exist
// or is not unique, Lyap returns ErrSingularEquation when two eigenvalues of
// A sum to zero, or so nearly that rounding decides X. When refinement stalls
// above 1e-10, X is returned with ErrAccuracyUnverified.
func Lyap(A, Q *mat.Dense, opts *LyapunovOpts) (*mat.Dense, error) {
	return lyapunovRefined("Lyap", A, Q, opts, false)
}

// lyapunovRefined is Lyap or DLyap. An equation that cannot be solved in the
// units of its states is tried in balanced ones.
func lyapunovRefined(op string, A, Q *mat.Dense, opts *LyapunovOpts, discrete bool) (*mat.Dense, error) {
	if err := requireFiniteDense(op, "A", A); err != nil {
		return nil, err
	}
	if err := requireFiniteDense(op, "Q", Q); err != nil {
		return nil, err
	}
	X, err := solveRefined(op, A, Q, opts, discrete)
	if !errors.Is(err, ErrSingularEquation) && !errors.Is(err, ErrAccuracyUnverified) {
		return X, err
	}
	Ab, d := balancedStates(A)
	if d == nil {
		return X, err
	}
	scale := func(M *mat.Dense, inverse bool) *mat.Dense {
		out := mat.DenseCopyOf(M)
		for i, di := range d {
			row := out.RawRowView(i)
			for j, dj := range d {
				if inverse {
					row[j] = row[j] / di / dj
				} else {
					row[j] *= di * dj
				}
			}
		}
		return out
	}
	Xb, errb := solveRefined(op, Ab, scale(Q, true), nil, discrete)
	if Xb == nil || errb != nil && X != nil {
		return X, err
	}
	Xb = scale(Xb, false)
	if err := finiteDense(op, "X", Xb, ErrOverflow); err != nil {
		return nil, err
	}
	return Xb, errb
}

func solveRefined(op string, A, Q *mat.Dense, opts *LyapunovOpts, discrete bool) (*mat.Dense, error) {
	X, s, err := solveLyapunov(op, A, Q, opts, discrete)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	if err := finiteDense(op, "X", X, ErrOverflow); err != nil {
		return nil, err
	}
	if s.singular() {
		return nil, fmt.Errorf("%s: %w", op, errLyapunovSingular)
	}
	qRaw := Q.RawMatrix()
	x := X.RawMatrix().Data
	if s.estimate(A, qRaw.Data, qRaw.Stride, x) <= lyapunovEasyTau {
		return X, nil
	}
	corr := s.refine(A, qRaw.Data, qRaw.Stride, x)
	switch {
	case !(corr < lyapunovSingularCorrection):
		return nil, fmt.Errorf("%s: %w", op, errLyapunovSingular)
	case corr > lyapunovTau:
		return X, fmt.Errorf("%s: X accurate to %.2g only: %w", op, corr, ErrAccuracyUnverified)
	}
	return X, nil
}

// singular reports whether two eigenvalues of A sum to zero (discrete:
// multiply to one) to rounding, so that X is not unique whatever Q is.
func (s *schurLyapunov) singular() bool {
	tol := 4 * float64(s.n+5) * eps()
	for i := range s.n {
		a := complex(s.wr[i], s.wi[i])
		for j := i; j < s.n; j++ {
			b := complex(s.wr[j], s.wi[j])
			if s.discrete {
				if cmplx.Abs(a*b-1) <= tol {
					return true
				}
			} else if cmplx.Abs(a+b) <= tol*(cmplx.Abs(a)+cmplx.Abs(b)) {
				return true
			}
		}
	}
	return false
}

// refine corrects x until a correction is within lyapunovTau of it or the
// corrections stop halving, and returns the last one relative to x.
func (s *schurLyapunov) refine(A *mat.Dense, q []float64, ldq int, x []float64) float64 {
	prev := 1.0
	for range 8 {
		corr := s.correct(A, q, ldq, x)
		if corr <= lyapunovTau || !(corr <= prev/2) {
			return corr
		}
		prev = corr
	}
	return prev
}

// estimate returns the size relative to x of the correction for the residual
// of x in working precision. Its rounding is that of a Schur solve, so it
// bounds the error of x in practice, but is no use as a correction.
func (s *schurLyapunov) estimate(A *mat.Dense, q []float64, ldq int, x []float64) float64 {
	n, tmp := s.n, s.tmp
	r, d, _ := s.refinement()
	xg, rg := blas64.General{Rows: n, Cols: n, Stride: n, Data: x}, blas64.General{Rows: n, Cols: n, Stride: n, Data: r}
	if !s.discrete {
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, A.RawMatrix(), xg, 0, rg)
		for i := range n {
			for j := i; j < n; j++ {
				v := r[i*n+j] + r[j*n+i] + q[i*ldq+j]
				r[i*n+j], r[j*n+i] = v, v
			}
		}
	} else {
		tg := blas64.General{Rows: n, Cols: n, Stride: n, Data: tmp}
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, A.RawMatrix(), xg, 0, tg)
		blas64.Gemm(blas.NoTrans, blas.Trans, 1, tg, A.RawMatrix(), 0, rg)
		for i := range n {
			for j := range n {
				r[i*n+j] += q[i*ldq+j] - x[i*n+j]
			}
		}
		symmetrize(r, n, n)
	}
	return s.solveCorrection(r, d, x)
}

// correct adds to the solution x (n×n, stride n) of the equation of A and q
// the solution d for its residual in twice the working precision, and
// returns ‖d‖/‖x‖, +Inf when there is none.
func (s *schurLyapunov) correct(A *mat.Dense, q []float64, ldq int, x []float64) float64 {
	nn := s.n * s.n
	r, d, scratch := s.refinement()
	lyapunovResidual(A, x, q, ldq, s.discrete, scratch[:nn], scratch[nn:], r)
	corr := s.solveCorrection(r, d, x)
	if corr > 0 && !math.IsInf(corr, 0) {
		for i, v := range d {
			x[i] += v
		}
	}
	return corr
}

func (s *schurLyapunov) refinement() (r, d, scratch []float64) {
	ws, nn := s.ws, s.n*s.n
	buf := reuseSlice(&ws, 4*nn, func(w *LyapunovWorkspace) *[]float64 { return &w.refine })
	return buf[:nn], buf[nn : 2*nn], buf[2*nn:]
}

// solveCorrection solves for the correction d of the residual r and returns
// its size relative to x.
func (s *schurLyapunov) solveCorrection(r, d, x []float64) float64 {
	if s.solve(r, s.n, d) != nil {
		return math.Inf(1)
	}
	dn := scaledNorm2(d)
	if dn == 0 {
		return 0
	}
	return dn / scaledNorm2(x[:s.n*s.n])
}

// lyap is the unrefined Lyap solve, for callers that verify X themselves.
func lyap(A, Q *mat.Dense, opts *LyapunovOpts) (*mat.Dense, error) {
	X, _, err := solveLyapunov("Lyap", A, Q, opts, false)
	return X, err
}

// solveLyapunov solves A·X + X·Aᵀ + Q = 0 (discrete: A·X·Aᵀ − X + Q = 0) on
// the real Schur form of A, which it returns for refinement; its only
// singularity tests are those on the Schur diagonal.
func solveLyapunov(op string, A, Q *mat.Dense, opts *LyapunovOpts, discrete bool) (*mat.Dense, schurLyapunov, error) {
	problem, err := newLyapunovProblem(A, Q, opts)
	if err != nil {
		return nil, schurLyapunov{}, err
	}
	n := problem.n
	if n == 0 {
		return nil, schurLyapunov{}, fmt.Errorf("%s: A has no rows: %w", op, ErrDimensionMismatch)
	}
	ws := problem.ws

	s, err := newSchurLyapunov(A, n, discrete, ws)
	if err != nil {
		return nil, schurLyapunov{}, err
	}
	w := reuseSlice(&ws, n*n, func(w *LyapunovWorkspace) *[]float64 { return &w.w })
	qRaw := Q.RawMatrix()
	if err := s.solve(qRaw.Data, qRaw.Stride, w); err != nil {
		return nil, schurLyapunov{}, err
	}
	return mat.NewDense(n, n, w), s, nil
}

// schurLyapunov holds the real Schur form A = U·T·Uᵀ of a Lyapunov equation,
// so equations sharing A, such as refinement corrections, reuse it.
type schurLyapunov struct {
	n        int
	discrete bool
	t, u     []float64
	wr, wi   []float64
	tmp      []float64
	ws       *LyapunovWorkspace
}

func newSchurLyapunov(A *mat.Dense, n int, discrete bool, ws *LyapunovWorkspace) (schurLyapunov, error) {
	nn := n * n
	aData := reuseSlice(&ws, nn, func(w *LyapunovWorkspace) *[]float64 { return &w.aData })
	aRaw := A.RawMatrix()
	copyStrided(aData, n, aRaw.Data, aRaw.Stride, n, n)

	wr := reuseSlice(&ws, n, func(w *LyapunovWorkspace) *[]float64 { return &w.wr })
	wi := reuseSlice(&ws, n, func(w *LyapunovWorkspace) *[]float64 { return &w.wi })
	vs := reuseSlice(&ws, nn, func(w *LyapunovWorkspace) *[]float64 { return &w.vs })

	var workQuery [1]float64
	impl.Dgees(lapack.SchurHess, lapack.SortNone, nil,
		n, aData, n, wr, wi, vs, n, workQuery[:], -1, nil)
	lwork := int(workQuery[0])
	work := reuseSlice(&ws, lwork, func(w *LyapunovWorkspace) *[]float64 { return &w.work })

	_, ok := impl.Dgees(lapack.SchurHess, lapack.SortNone, nil,
		n, aData, n, wr, wi, vs, n, work, lwork, nil)
	if !ok {
		return schurLyapunov{}, fmt.Errorf("real Schur form of A did not converge: %w", ErrSchurFailed)
	}
	tmp := reuseSlice(&ws, nn, func(w *LyapunovWorkspace) *[]float64 { return &w.tmp })
	return schurLyapunov{n: n, discrete: discrete, t: aData, u: vs, wr: wr, wi: wi, tmp: tmp, ws: ws}, nil
}

// solve writes into w (n×n, stride n) the symmetric X of A·X + X·Aᵀ + Q = 0
// (continuous) or A·X·Aᵀ − X + Q = 0 (discrete), Q of row stride ldq.
func (s *schurLyapunov) solve(q []float64, ldq int, w []float64) error {
	n, vs, tmp := s.n, s.u, s.tmp
	blas64.Gemm(blas.NoTrans, blas.NoTrans,
		-1, blas64.General{Rows: n, Cols: n, Data: q, Stride: ldq},
		blas64.General{Rows: n, Cols: n, Data: vs, Stride: n},
		0, blas64.General{Rows: n, Cols: n, Data: tmp, Stride: n})

	blas64.Gemm(blas.Trans, blas.NoTrans,
		1, blas64.General{Rows: n, Cols: n, Data: vs, Stride: n},
		blas64.General{Rows: n, Cols: n, Data: tmp, Stride: n},
		0, blas64.General{Rows: n, Cols: n, Data: w, Stride: n})

	var scale float64
	if s.discrete {
		var err error
		if scale, err = solveDiscreteSchurLyap(n, s.t, n, w, n, s.ws); err != nil {
			return err
		}
	} else {
		var ok bool
		scale, ok = impl.Dtrsyl(blas.NoTrans, blas.Trans, 1,
			n, n, s.t, n, s.t, n, w, n)
		if !ok {
			return fmt.Errorf("A and -A share an eigenvalue: %w", ErrSingularEquation)
		}
	}
	if scale != 1 {
		invScale := 1.0 / scale
		for i := range w[:n*n] {
			w[i] *= invScale
		}
	}

	blas64.Gemm(blas.NoTrans, blas.Trans,
		1, blas64.General{Rows: n, Cols: n, Data: w, Stride: n},
		blas64.General{Rows: n, Cols: n, Data: vs, Stride: n},
		0, blas64.General{Rows: n, Cols: n, Data: tmp, Stride: n})

	blas64.Gemm(blas.NoTrans, blas.NoTrans,
		1, blas64.General{Rows: n, Cols: n, Data: vs, Stride: n},
		blas64.General{Rows: n, Cols: n, Data: tmp, Stride: n},
		0, blas64.General{Rows: n, Cols: n, Data: w, Stride: n})

	symmetrize(w, n, n)
	return nil
}

// DLyap solves the discrete Lyapunov equation
//
//	A*X*A' - X + Q = 0
//
// A is n×n, Q is n×n symmetric. Returns X (n×n symmetric). An Inf or NaN
// entry of A or Q returns ErrInvalidArgument, of X ErrOverflow.
//
// Accuracy and errors are those of Lyap; the equation is singular when
// λᵢ·λⱼ = 1 for two eigenvalues of A.
func DLyap(A, Q *mat.Dense, opts *LyapunovOpts) (*mat.Dense, error) {
	return lyapunovRefined("DLyap", A, Q, opts, true)
}

// dlyap is the unrefined DLyap solve, for callers that verify X themselves.
func dlyap(A, Q *mat.Dense, opts *LyapunovOpts) (*mat.Dense, error) {
	X, _, err := solveLyapunov("DLyap", A, Q, opts, true)
	return X, err
}

// solveDiscreteSchurLyap solves T*Y*T' - Y = C in-place (C overwritten with Y).
// T is n×n upper quasi-triangular (real Schur form). Returns scale factor.
// Only the upper triangle of C is used/written; the lower triangle is ignored.
func solveDiscreteSchurLyap(n int, t []float64, ldt int, c []float64, ldc int, ws *LyapunovWorkspace) (float64, error) {
	if n == 0 {
		return 1, nil
	}

	blocks := reuseIntSlice(ws, n, func(w *LyapunovWorkspace) *[]int { return &w.blocks })
	blockStart := reuseIntSlice(ws, n, func(w *LyapunovWorkspace) *[]int { return &w.blockStart })
	i := 0
	for i < n {
		if i+1 < n && t[(i+1)*ldt+i] != 0 {
			blocks = append(blocks, 2)
			blockStart = append(blockStart, i)
			i += 2
		} else {
			blocks = append(blocks, 1)
			blockStart = append(blockStart, i)
			i++
		}
	}
	nblk := len(blocks)

	scale := 1.0
	smin := math.Abs(t[0])
	for i := 1; i < n; i++ {
		if v := math.Abs(t[i*ldt+i]); v > smin {
			smin = v
		}
	}
	smin = math.Max(smin*eps(), math.SmallestNonzeroFloat64)

	// yRead reads Y[i,k] from the upper triangle of c (Y is symmetric).
	yRead := func(i, k int) float64 {
		if i <= k {
			return c[i*ldc+k]
		}
		return c[k*ldc+i]
	}

	var buf []float64
	if ws != nil {
		if len(ws.buf) < n*2 {
			ws.buf = make([]float64, n*2)
		}
		buf = ws.buf[:n*2]
	} else {
		buf = make([]float64, n*2)
	}

	for lb := nblk - 1; lb >= 0; lb-- {
		j1 := blockStart[lb]
		dl := blocks[lb]
		j2 := j1 + dl

		// Step 1: Subtract contribution from solved columns (q >= j2).
		// C[:j2, j1:j2] -= (T[:j2,:] * Y[:, j2:n] * T[j1:j2, j2:n]')[:j2, :]
		// Compute v[i,jj] = sum_{k>=j2} Y[i,k]*T[j1+jj,k], then C[:j2, j1:j2] -= T[:j2,:]*v
		if j2 < n {
			for i := range n {
				for jj := range dl {
					sum := 0.0
					for k := j2; k < n; k++ {
						sum += yRead(i, k) * t[(j1+jj)*ldt+k]
					}
					buf[i*dl+jj] = sum
				}
			}
			for i := range j2 {
				for jj := range dl {
					sum := 0.0
					for p := range n {
						sum += t[i*ldt+p] * buf[p*dl+jj]
					}
					c[i*ldc+j1+jj] -= sum
				}
			}
		}

		// Step 2: Subtract contribution from lower-triangle rows (p >= j2) within current column.
		// These are Y[p, j1:j2] = Y[j1:j2, p]' for p >= j2, known from symmetry.
		// C[:j2, j1:j2] -= T[:j2, j2:n] * Y[j2:n, j1:j2] * T_ll'
		if j2 < n {
			for i := range j2 {
				for jj := range dl {
					sum := 0.0
					for p := j2; p < n; p++ {
						sum += t[i*ldt+p] * yRead(p, j1+jj)
					}
					buf[i*dl+jj] = sum
				}
			}
			for i := range j2 {
				for jj := range dl {
					val := 0.0
					for pp := range dl {
						val += buf[i*dl+pp] * t[(j1+jj)*ldt+j1+pp]
					}
					c[i*ldc+j1+jj] -= val
				}
			}
		}

		// Step 3: Solve diagonal block T_ll * Y_ll * T_ll' - Y_ll = C_ll
		if dl == 1 {
			denom := t[j1*ldt+j1]*t[j1*ldt+j1] - 1
			if math.Abs(denom) <= smin {
				return scale, ErrSingularEquation
			}
			c[j1*ldc+j1] /= denom
		} else {
			s, err := solveDiscrLyap2(
				t[j1*ldt+j1], t[j1*ldt+j1+1],
				t[(j1+1)*ldt+j1], t[(j1+1)*ldt+j1+1],
				c, j1, ldc)
			if err != nil {
				return scale, err
			}
			scale *= s
		}

		// Step 4: Back-substitute off-diagonal rows (k < l) within column block.
		for kb := lb - 1; kb >= 0; kb-- {
			i1 := blockStart[kb]
			dk := blocks[kb]

			// Update: C[i1:i2, j1:j2] -= (sum_{p=kb+1..lb} T[i1:i2, p_rows] * Y[p_rows, j1:j2]) * T_ll'
			var s [4]float64
			for mb := kb + 1; mb <= lb; mb++ {
				m1 := blockStart[mb]
				dm := blocks[mb]
				for ii := range dk {
					for jj := range dl {
						for mm := range dm {
							s[ii*dl+jj] += t[(i1+ii)*ldt+m1+mm] * c[(m1+mm)*ldc+j1+jj]
						}
					}
				}
			}
			for ii := range dk {
				for jj := range dl {
					val := 0.0
					for pp := range dl {
						val += s[ii*dl+pp] * t[(j1+jj)*ldt+j1+pp]
					}
					c[(i1+ii)*ldc+j1+jj] -= val
				}
			}

			sc, err := solveDiscrKron(dk, dl,
				t, i1, ldt,
				t, j1, ldt,
				c, i1, j1, ldc)
			if err != nil {
				return scale, err
			}
			scale *= sc
		}
	}

	// Copy upper triangle to lower for symmetry
	for i := range n {
		for j := i + 1; j < n; j++ {
			c[j*ldc+i] = c[i*ldc+j]
		}
	}

	return scale, nil
}

// solveDiscrLyap2 solves T*Y*T' - Y = C for 2×2 symmetric T,C,Y.
// C is stored in the matrix c at position (r,r) with stride ldc.
// Exploits symmetry: 3 unknowns (y11, y12, y22) → 3×3 system.
func solveDiscrLyap2(t11, t12, t21, t22 float64, c []float64, r, ldc int) (float64, error) {
	// Balance the block by D = diag(1, d), d a power of two near √|t21/t12|:
	// a non-normal block (|t12| ≫ |t21|) otherwise gives a 3×3 system whose
	// scaling, not its conditioning, trips Dgetc2's perturbed-pivot test.
	d := 1.0
	if t12 != 0 && t21 != 0 {
		d = pow2Near(math.Sqrt(math.Abs(t21)) / math.Sqrt(math.Abs(t12)))
		t12, t21 = t12*d, t21/d
	}
	c11 := c[r*ldc+r]
	c12 := c[r*ldc+r+1] / d
	c22 := c[(r+1)*ldc+r+1] / (d * d)

	// Build 3×3 system M*[y11, y12, y22]' = [c11, c12, c22]'
	// From T*Y*T' - Y = C, with Y symmetric (3 unknowns):
	// Row for (1,1): t11*t11*y11 + 2*t11*t12*y12 + t12*t12*y22 - y11 = c11
	// Row for (1,2): t11*t21*y11 + (t11*t22+t12*t21)*y12 + t12*t22*y22 - y12 = c12
	// Row for (2,2): t21*t21*y11 + 2*t21*t22*y12 + t22*t22*y22 - y22 = c22
	m := [9]float64{
		t11*t11 - 1, 2 * t11 * t12, t12 * t12,
		t11 * t21, t11*t22 + t12*t21 - 1, t12 * t22,
		t21 * t21, 2 * t21 * t22, t22*t22 - 1,
	}
	rhs := [3]float64{c11, c12, c22}

	var ipiv, jpiv [3]int
	if impl.Dgetc2(3, m[:], 3, ipiv[:], jpiv[:]) >= 0 {
		return 1, ErrSingularEquation
	}
	scale := impl.Dgesc2(3, m[:], 3, rhs[:], ipiv[:], jpiv[:])

	c[r*ldc+r] = rhs[0]
	c[r*ldc+r+1] = rhs[1] * d
	c[(r+1)*ldc+r] = rhs[1] * d
	c[(r+1)*ldc+r+1] = rhs[2] * d * d

	if scale == 0 {
		return 1, ErrSingularEquation
	}
	return scale, nil
}

// solveDiscrKron solves T_kk * X * T_ll' - X = C_kl for small blocks.
// A block starts at t[aRow, aRow] with size da, B block at t[bRow, bRow] with size db.
// C/X block at c[aRow, bCol] with size da×db.
// Vectorizes to (da*db)×(da*db) system: (T_ll ⊗ T_kk - I)*vec(X) = vec(C).
func solveDiscrKron(da, db int, at []float64, aRow, ldat int, bt []float64, bRow, ldbt int,
	c []float64, cRow, cCol, ldc int) (float64, error) {

	nn := da * db
	if nn == 1 {
		denom := at[aRow*ldat+aRow]*bt[bRow*ldbt+bRow] - 1
		smin := math.Max(math.Abs(at[aRow*ldat+aRow])*eps(), math.SmallestNonzeroFloat64)
		if math.Abs(denom) <= smin {
			return 1, ErrSingularEquation
		}
		c[cRow*ldc+cCol] /= denom
		return 1, nil
	}

	// Extract small A block (da×da) and B block (db×db)
	var aBlk [4]float64
	for i := range da {
		for j := range da {
			aBlk[i*da+j] = at[(aRow+i)*ldat+aRow+j]
		}
	}
	var bBlk [4]float64
	for i := range db {
		for j := range db {
			bBlk[i*db+j] = bt[(bRow+i)*ldbt+bRow+j]
		}
	}
	// Balance each 2×2 block as solveDiscrLyap2 does, T = D·T̃·D⁻¹ with
	// D = diag(1, d): Y = Da⁻¹·X·Db⁻¹ solves T̃_kk·Y·T̃_llᵀ − Y = Da⁻¹·C·Db⁻¹.
	sa, sb := kronBalance(da, aBlk[:]), kronBalance(db, bBlk[:])

	// Build Kronecker product (B ⊗ A) - I of size nn×nn
	// vec(A*X*B') = (B ⊗ A) * vec(X), so (T_ll ⊗ T_kk - I)*vec(X) = vec(C)
	var kron [16]float64
	for i := range db {
		for j := range db {
			for k := range da {
				for l := range da {
					row := i*da + k
					col := j*da + l
					kron[row*nn+col] = bBlk[i*db+j] * aBlk[k*da+l]
				}
			}
		}
	}
	for i := range nn {
		kron[i*nn+i] -= 1
	}

	// Extract RHS
	var rhs [4]float64
	for i := range da {
		for j := range db {
			rhs[j*da+i] = c[(cRow+i)*ldc+cCol+j] / (sa[i] * sb[j])
		}
	}

	var ipiv, jpiv [4]int
	if impl.Dgetc2(nn, kron[:nn*nn], nn, ipiv[:nn], jpiv[:nn]) >= 0 {
		return 1, ErrSingularEquation
	}
	scale := impl.Dgesc2(nn, kron[:nn*nn], nn, rhs[:nn], ipiv[:nn], jpiv[:nn])

	for i := range da {
		for j := range db {
			c[(cRow+i)*ldc+cCol+j] = rhs[j*da+i] * sa[i] * sb[j]
		}
	}

	if scale == 0 {
		return 1, ErrSingularEquation
	}
	return scale, nil
}

// kronBalance balances the row-major 2×2 block blk (size 2; size 1 is
// left alone) in place by D = diag(1, d), d a power of two near
// √|t21/t12|, and returns D's diagonal.
func kronBalance(size int, blk []float64) [2]float64 {
	s := [2]float64{1, 1}
	if size == 2 && blk[1] != 0 && blk[2] != 0 {
		s[1] = pow2Near(math.Sqrt(math.Abs(blk[2])) / math.Sqrt(math.Abs(blk[1])))
		blk[1], blk[2] = blk[1]*s[1], blk[2]/s[1]
	}
	return s
}

type lyapunovProblem struct {
	A  *mat.Dense
	Q  *mat.Dense
	ws *LyapunovWorkspace
	n  int
}

func newLyapunovProblem(A, Q *mat.Dense, opts *LyapunovOpts) (lyapunovProblem, error) {
	n, nc := A.Dims()
	if n != nc {
		return lyapunovProblem{}, fmt.Errorf("A is %d×%d, want square: %w", n, nc, ErrDimensionMismatch)
	}
	qr, qc := Q.Dims()
	if qr != n || qc != n {
		return lyapunovProblem{}, fmt.Errorf("Q is %d×%d, want %d×%d: %w", qr, qc, n, n, ErrDimensionMismatch)
	}
	if n == 0 {
		return lyapunovProblem{A: A, Q: Q, n: n}, nil
	}
	if !isSymmetric(Q, eps()*denseNorm(Q)) {
		return lyapunovProblem{}, fmt.Errorf("Q: %w", ErrNotSymmetric)
	}

	var ws *LyapunovWorkspace
	if opts != nil {
		ws = opts.Workspace
	}
	return lyapunovProblem{A: A, Q: Q, ws: ws, n: n}, nil
}

// lyapunovResidual writes into r the residual A·X + X·Aᵀ + Q (continuous) or
// A·X·Aᵀ − X + Q (discrete) for the symmetric x and the symmetric part of q,
// as compensated dot products (Ogita–Rump–Oishi Dot2) accurate as if computed
// in twice the working precision. The float64 conversions keep products from
// fusing. axHi and axLo are n×n scratch of the discrete case.
func lyapunovResidual(A *mat.Dense, x, q []float64, ldq int, discrete bool, axHi, axLo, r []float64) {
	n, _ := A.Dims()
	aRaw := A.RawMatrix()
	a, lda := aRaw.Data, aRaw.Stride
	if discrete {
		for i := range n {
			ai := a[i*lda : i*lda+n]
			for j := range n {
				var p, e float64
				for l, av := range ai {
					xv := x[l*n+j]
					h := float64(av * xv)
					lo := twoProductLo(av, xv, h)
					s := p + h
					bb := s - p
					e += ((p - (s - bb)) + (h - bb)) + lo
					p = s
				}
				axHi[i*n+j], axLo[i*n+j] = p, e
			}
		}
		for i := range n {
			hi, lo := axHi[i*n:i*n+n], axLo[i*n:i*n+n]
			for j := i; j < n; j++ {
				aj := a[j*lda : j*lda+n]
				var p, e float64
				for l, y := range hi {
					av := aj[l]
					h := float64(y * av)
					pe := twoProductLo(y, av, h)
					s := p + h
					bb := s - p
					e += ((p - (s - bb)) + (h - bb)) + pe + lo[l]*av
					p = s
				}
				{
					h := -x[i*n+j]
					s := p + h
					bb := s - p
					e += (p - (s - bb)) + (h - bb)
					p = s
				}
				p, e = lyapConstTerm(p, e, q, ldq, i, j)
				v := p + e
				r[i*n+j] = v
				r[j*n+i] = v
			}
		}
		return
	}
	for i := range n {
		ai := a[i*lda : i*lda+n]
		xi := x[i*n : i*n+n]
		for j := i; j < n; j++ {
			aj := a[j*lda : j*lda+n]
			xj := x[j*n : j*n+n]
			var p, e float64
			for l, av := range ai {
				xv := xj[l]
				h := float64(av * xv)
				lo := twoProductLo(av, xv, h)
				s := p + h
				bb := s - p
				e += ((p - (s - bb)) + (h - bb)) + lo
				p = s
				av, xv = aj[l], xi[l]
				h = float64(av * xv)
				lo = twoProductLo(av, xv, h)
				s = p + h
				bb = s - p
				e += ((p - (s - bb)) + (h - bb)) + lo
				p = s
			}
			p, e = lyapConstTerm(p, e, q, ldq, i, j)
			v := p + e
			r[i*n+j] = v
			r[j*n+i] = v
		}
	}
}

// lyapConstTerm adds the (i,j) entry of the symmetric part of q to the
// compensated sum p + e.
func lyapConstTerm(p, e float64, q []float64, ldq, i, j int) (float64, float64) {
	for _, h := range [2]float64{0.5 * q[i*ldq+j], 0.5 * q[j*ldq+i]} {
		s := p + h
		bb := s - p
		e += (p - (s - bb)) + (h - bb)
		p = s
	}
	return p, e
}
