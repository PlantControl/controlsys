package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// gramianFactorTol is the largest relative correction of a gramian RᵀR that
// leaves its factor R verified.
const gramianFactorTol = 1e-6

// gramian holds the solution X = RᵀR·4ᵉ of
//
//	A·X + X·Aᵀ + F·Fᵀ = 0  (continuous)
//	A·X·Aᵀ − X + F·Fᵀ = 0  (discrete)
//
// for a stable A, R upper triangular with a nonnegative diagonal.
type gramian struct {
	n int
	r []float64
	e int
	// x is RᵀR refined to the relative correction xCorr.
	x     []float64
	xCorr float64
}

// newGramian solves for the factor R itself, by Hammarling's method on the
// complex Schur form, so that X keeps the small eigenvalues that forming
// F·Fᵀ would lose. The error wraps ErrAccuracyUnverified when R is returned
// but X is not accurate to gramianFactorTol.
func newGramian(op string, A, F *mat.Dense, discrete bool) (*gramian, error) {
	n, _ := A.Dims()
	_, k := F.Dims()
	g := &gramian{n: n, r: make([]float64, n*n), x: make([]float64, n*n)}
	if k == 0 {
		return g, nil
	}
	scaled, e := pow2Scaled(F)
	g.e = e
	A, d := balancedStates(A)
	if d != nil {
		f := mat.DenseCopyOf(scaled)
		for i, v := range d {
			blas64.Scal(1/v, blas64.Vector{N: k, Inc: 1, Data: f.RawRowView(i)})
		}
		scaled = f
	}
	schur, err := newSchurLyapunov(A, n, discrete, nil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	if !g.hammarling(&schur, scaled.RawMatrix(), k) {
		return nil, fmt.Errorf("%s: A is not stable to rounding: %w", op, ErrSingularEquation)
	}
	fg := scaled.RawMatrix()
	rg := blas64.General{Rows: n, Cols: n, Stride: n, Data: g.r}
	q := make([]float64, n*n)
	blas64.Gemm(blas.NoTrans, blas.Trans, 1, fg, fg, 0, blas64.General{Rows: n, Cols: n, Stride: n, Data: q})
	blas64.Gemm(blas.Trans, blas.NoTrans, 1, rg, rg, 0, blas64.General{Rows: n, Cols: n, Stride: n, Data: g.x})
	symmetrize(g.x, n, n)
	corr := schur.estimate(A, q, n, g.x)
	g.xCorr = corr
	if !(corr <= lyapunovEasyTau) {
		g.xCorr = schur.refine(A, q, n, g.x)
	}
	for i, di := range d {
		for j, dj := range d {
			g.r[i*n+j] *= dj
			g.x[i*n+j] *= di * dj
		}
	}
	if !(corr <= gramianFactorTol) {
		return g, fmt.Errorf("%s: gramian accurate to %.2g only: %w", op, corr, ErrAccuracyUnverified)
	}
	return g, nil
}

// balancedStates returns D⁻¹·A·D for the diagonal D of powers of two that
// evens out the units of the states, and D, nil when A is balanced already.
func balancedStates(A *mat.Dense) (*mat.Dense, []float64) {
	n, _ := A.Dims()
	b, d := mat.DenseCopyOf(A), make([]float64, n)
	impl.Dgebal(lapack.Scale, n, b.RawMatrix().Data, n, d)
	for _, v := range d {
		if v != 1 {
			return b, d
		}
	}
	return A, nil
}

func controllabilityGramian(op string, sys *System) (*gramian, error) {
	return newGramian(op, sys.A, sys.B, sys.IsDiscrete())
}

func observabilityGramian(op string, sys *System) (*gramian, error) {
	F := &mat.Dense{}
	if _, _, p := sys.Dims(); p > 0 {
		F = mat.DenseCopyOf(sys.C.T())
	}
	return newGramian(op, mat.DenseCopyOf(sys.A.T()), F, sys.IsDiscrete())
}

// factor returns R·2ᵉ.
func (g *gramian) factor() *mat.Dense {
	r := mat.NewDense(g.n, g.n, append([]float64(nil), g.r...))
	ldexpDense(r, g.e)
	return r
}

// times returns R·Mᵀ (R·M when trans is false), without the scale 2ᵉ.
func (g *gramian) times(M *mat.Dense, trans bool) *mat.Dense {
	r, c := M.Dims()
	t := blas.NoTrans
	if trans {
		t, c = blas.Trans, r
	}
	out := mat.NewDense(g.n, c, nil)
	blas64.Gemm(blas.NoTrans, t, 1, blas64.General{Rows: g.n, Cols: g.n, Stride: g.n, Data: g.r}, M.RawMatrix(), 0, out.RawMatrix())
	return out
}

// outputEnergy returns ‖R·M‖², without the scale 4ᵉ, from the refined X; ok
// is false when X does not give it to 1e-5.
func (g *gramian) outputEnergy(M *mat.Dense) (e float64, ok bool) {
	var xm mat.Dense
	xm.Mul(mat.NewDense(g.n, g.n, g.x), M)
	xm.MulElem(&xm, M)
	e = mat.Sum(&xm)
	m := mat.Norm(M, 2)
	return e, max(g.xCorr, lyapunovTau)*scaledNorm2(g.x)*m*m <= 1e-5*e
}

// hammarling sets R for the right-hand factor f (n×k); it reports false when
// the Schur form has an eigenvalue on or outside the stability boundary.
func (g *gramian) hammarling(schur *schurLyapunov, f blas64.General, k int) bool {
	n := g.n
	t, z := schur.complexForm()
	c := make([]complex128, n*k)
	for i := range n {
		row := z[i*n : i*n+n]
		for l := range k {
			if v := f.Data[i*f.Stride+l]; v != 0 {
				for j, zv := range row {
					c[j*k+l] += cmplx.Conj(zv) * complex(v, 0)
				}
			}
		}
	}
	// X = U·Uᴴ with U upper triangular, one column at a time from the last;
	// each column leaves the same equation for the leading block. Row j of
	// ut holds the real part of column j of U, row n+j the imaginary part.
	ut := make([]float64, 2*n*n)
	y, col, v := make([]complex128, k), make([]complex128, n), make([]complex128, n)
	for j := n - 1; j >= 0; j-- {
		tau := t[j*n+j]
		margin := -2 * real(tau)
		if schur.discrete {
			a := cmplx.Abs(tau)
			margin = (1 - a) * (1 + a)
		}
		if !(margin > 0) {
			return false
		}
		fj := c[j*k : j*k+k]
		norm := 0.0
		for _, w := range fj {
			norm = math.Hypot(norm, cmplx.Abs(w))
		}
		if norm == 0 {
			continue
		}
		alpha := math.Sqrt(margin)
		ujj := norm / alpha
		ut[j*n+j] = ujj
		for l, w := range fj {
			y[l] = w * complex(alpha/norm, 0)
		}
		ct := cmplx.Conj(tau)
		for i := range j {
			s := t[i*n+j] * complex(ujj, 0)
			if schur.discrete {
				s *= ct
			}
			ci := c[i*k : i*k+k]
			for l, w := range ci {
				s += w * cmplx.Conj(y[l])
			}
			col[i] = -s
		}
		for i := j - 1; i >= 0; i-- {
			row := t[i*n : i*n+j]
			s := cdotu(row[i+1:], col[i+1:j])
			if schur.discrete {
				col[i] = (col[i] - ct*s) / (ct*row[i] - 1)
			} else {
				col[i] = (col[i] - s) / (row[i] + ct)
			}
		}
		for i, w := range col[:j] {
			ut[j*n+i], ut[(n+j)*n+i] = real(w), imag(w)
		}
		if !schur.discrete {
			for i := range j {
				ci := c[i*k : i*k+k]
				for l, w := range y {
					ci[l] -= col[i] * w
				}
			}
			continue
		}
		// The new right-hand factor is [v F]·P with v = T₁₁·u + t·υ and P an
		// orthonormal basis of the complement of the unit vector [τ̄; yᴴ],
		// the last k columns of a Householder reflection.
		for i := range j {
			v[i] = t[i*n+j]*complex(ujj, 0) + cdotu(t[i*n+i:i*n+j], col[i:j])
		}
		phase := complex(1, 0)
		if a := cmplx.Abs(ct); a > 0 {
			phase = ct / complex(a, 0)
		}
		w0 := ct + phase
		h := complex(1/(1+cmplx.Abs(ct)), 0)
		for i := range j {
			ci := c[i*k : i*k+k]
			s := v[i] * w0
			for l, w := range ci {
				s += w * cmplx.Conj(y[l])
			}
			s *= h
			for l := range ci {
				ci[l] -= s * y[l]
			}
		}
	}

	// X = Re(Z·U·Uᴴ·Zᴴ) = [Re L Im L]·[Re L Im L]ᵀ, L = Z·U.
	parts := make([]float64, 4*n*n)
	zr, zi, m := parts[:n*n], parts[n*n:2*n*n], parts[2*n*n:]
	complexZ := false
	for i, zv := range z {
		zr[i], zi[i] = real(zv), imag(zv)
		complexZ = complexZ || zi[i] != 0
	}
	stacked := func(d []float64) blas64.General { return blas64.General{Rows: 2 * n, Cols: n, Stride: n, Data: d} }
	square := func(d []float64) blas64.General { return blas64.General{Rows: n, Cols: n, Stride: n, Data: d} }
	blas64.Gemm(blas.NoTrans, blas.Trans, 1, stacked(ut), square(zr), 0, stacked(m))
	if complexZ {
		// i·U has the parts −Im U and Re U.
		for i, re := range ut[:n*n] {
			ut[i], ut[n*n+i] = -ut[n*n+i], re
		}
		blas64.Gemm(blas.NoTrans, blas.Trans, 1, stacked(ut), square(zi), 1, stacked(m))
	}
	tauQR := make([]float64, n)
	var wq [1]float64
	impl.Dgeqrf(2*n, n, m, n, tauQR, wq[:], -1)
	work := make([]float64, int(wq[0]))
	impl.Dgeqrf(2*n, n, m, n, tauQR, work, len(work))
	for i := range n {
		sign := math.Copysign(1, m[i*n+i])
		for j := i; j < n; j++ {
			g.r[i*n+j] = sign * m[i*n+j]
		}
	}
	return finiteSlice(g.r)
}

// complexForm returns the complex Schur form A = Z·T·Zᴴ: the real one with
// each 2×2 diagonal block triangularized by a rotation.
func (s *schurLyapunov) complexForm() (t, z []complex128) {
	n := s.n
	t, z = make([]complex128, n*n), make([]complex128, n*n)
	for i := range n * n {
		t[i], z[i] = complex(s.t[i], 0), complex(s.u[i], 0)
	}
	for m := n - 1; m > 0; m-- {
		sub := s.t[m*n+m-1]
		if sub == 0 {
			continue
		}
		a, b, d := s.t[(m-1)*n+m-1], s.t[(m-1)*n+m], s.t[m*n+m]
		half := (a - d) / 2
		mu := complex(half, 0) + cmplx.Sqrt(complex(half*half+b*sub, 0))
		r := math.Hypot(cmplx.Abs(mu), sub)
		c, sn := mu/complex(r, 0), complex(sub/r, 0)
		for j := m - 1; j < n; j++ {
			x, y := t[(m-1)*n+j], t[m*n+j]
			t[(m-1)*n+j] = cmplx.Conj(c)*x + sn*y
			t[m*n+j] = c*y - sn*x
		}
		rotate := func(q []complex128, rows int) {
			for i := range rows {
				x, y := q[i*n+m-1], q[i*n+m]
				q[i*n+m-1] = x*c + y*sn
				q[i*n+m] = y*cmplx.Conj(c) - x*sn
			}
		}
		rotate(t, m+1)
		rotate(z, n)
		t[m*n+m-1] = 0
	}
	return t, z
}
