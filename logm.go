package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// zohLog returns the principal logarithm (l, g) of [ad bd; 0 I] =
// exp([l g; 0 0]), the state and input matrices over a unit step whose
// zero-order hold is (ad, bd). bd may be nil. A negative real eigenvalue
// takes the logarithm with imaginary part +π, so l and g are then complex.
//
// It is the inverse scaling and squaring method on the complex Schur form
// (Al-Mohy and Higham, Improved inverse scaling and squaring algorithms for
// the matrix logarithm, 2012): the diagonal of each square root less I, and of the
// result, comes from the logarithms of the eigenvalues, so poles near one
// keep their relative accuracy and poles at one give exactly zero.
func zohLog(ad, bd *mat.Dense) (l, g [][]complex128, err error) {
	n, _ := ad.Dims()
	m := 0
	if bd != nil {
		_, m = bd.Dims()
	}
	h := mat.DenseCopyOf(ad)
	perm, scales, ilo, ihi := balancePermuted(h)
	zr, ok := schurWithin(h, ilo, ihi)
	if !ok {
		return nil, nil, fmt.Errorf("logarithm: %w", ErrSchurFailed)
	}
	schur := schurLyapunov{n: n, t: h.RawMatrix().Data, u: zr.RawMatrix().Data}
	ts, z := schur.complexForm()
	q := n + m
	x := complexSquare(q)
	logs := make([]complex128, q)
	for i := range n {
		w := ts[i*n+i]
		if w == 0 {
			return nil, nil, fmt.Errorf("a pole at z = 0 has no continuous counterpart: %w", ErrSingularTransform)
		}
		logs[i] = cmplx.Log(w)
		for j := i + 1; j < n; j++ {
			x[i][j] = ts[i*n+j]
		}
		for j := range m {
			for k := range n {
				x[i][n+j] += cmplx.Conj(z[k*n+i]) * complex(bd.At(perm[k], j)/scales[k], 0)
			}
		}
	}
	// x is the current root less I; its diagonal is e^{logs·scale} − 1.
	scale, roots := 1.0, 0
	setDiagonal := func() {
		for i, w := range logs {
			x[i][i] = cexpm1(w * complex(scale, 0))
		}
	}
	setDiagonal()
	for ; complexNorm1(x) > logRootNorm; roots++ {
		if roots == 128 {
			return nil, nil, fmt.Errorf("logarithm: no convergence: %w", ErrSingularTransform)
		}
		// S + S² = X for the strict upper part of the root I + S.
		scale /= 2
		old := make([]complex128, q)
		for j := range q {
			for i := range q {
				old[i] = x[i][j]
			}
			sjj := cexpm1(logs[j] * complex(scale, 0))
			for i := j - 1; i >= 0; i-- {
				v := old[i]
				for k := i + 1; k < j; k++ {
					v -= x[i][k] * x[k][j]
				}
				sii := cexpm1(logs[i] * complex(scale, 0))
				x[i][j] = v / (2 + sii + sjj)
			}
		}
		setDiagonal()
	}
	// log(I + X) = ∫₀¹ X·(I + tX)⁻¹ dt by Gauss–Legendre quadrature, the
	// diagonal Padé approximant.
	y := complexSquare(q)
	for k, node := range logNodes {
		for _, t := range []float64{(1 + node) / 2, (1 - node) / 2} {
			// Solve Y·(I + tX) = X for the upper triangular Y.
			row := make([]complex128, q)
			for i := range q {
				for j := i; j < q; j++ {
					v := x[i][j]
					for p := i; p < j; p++ {
						v -= row[p] * complex(t, 0) * x[p][j]
					}
					row[j] = v / (1 + complex(t, 0)*x[j][j])
					y[i][j] += complex(logWeights[k]/2, 0) * row[j]
				}
			}
		}
	}
	back := complex(math.Ldexp(1, roots), 0)
	for i := range q {
		for j := i + 1; j < q; j++ {
			y[i][j] *= back
		}
		y[i][i] = logs[i]
	}
	l, g = complexRect(n, n), complexRect(n, m)
	for i := range n {
		row := make([]complex128, q)
		for k := range n {
			for j := k; j < q; j++ {
				row[j] += z[i*n+k] * y[k][j]
			}
		}
		for j := range n {
			var v complex128
			for k := range n {
				v += row[k] * cmplx.Conj(z[j*n+k])
			}
			l[perm[i]][perm[j]] = v * complex(scales[i]/scales[j], 0)
		}
		for j := range m {
			g[perm[i]][j] = row[n+j] * complex(scales[i], 0)
		}
	}
	return l, g, nil
}

// logRootNorm is the norm of X up to which the 7-point quadrature of
// log(I + X) is exact to rounding.
const logRootNorm = 0.25

var (
	logNodes   = [4]float64{0.9491079123427585, 0.7415311855993945, 0.4058451513773972, 0}
	logWeights = [4]float64{0.1294849661688697, 0.2797053914892766, 0.3818300505051189, 0.4179591836734694 / 2}
)

// cexpm1 returns e^w − 1 without cancellation for small w.
func cexpm1(w complex128) complex128 {
	re, im := real(w), imag(w)
	half := math.Sin(im / 2)
	return complex(math.Expm1(re)*math.Cos(im)-2*half*half, math.Exp(re)*math.Sin(im))
}

func complexRect(r, c int) [][]complex128 {
	out := make([][]complex128, r)
	data := make([]complex128, r*c)
	for i := range out {
		out[i] = data[i*c : (i+1)*c : (i+1)*c]
	}
	return out
}

func complexSquare(n int) [][]complex128 { return complexRect(n, n) }

func complexNorm1(x [][]complex128) float64 {
	norm := 0.0
	for j := range x {
		s := 0.0
		for i := range x {
			s += cmplx.Abs(x[i][j])
		}
		norm = math.Max(norm, s)
	}
	return norm
}
