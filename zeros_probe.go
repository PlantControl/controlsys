package controlsys

import (
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
)

// pencilProbe bounds σ_min(P(z))/σ₁(P(z)) from above for the square pencil
// P(z) = M − z·N, M = [A B; C D] and N = [I 0; 0 0], at many points z. One
// reduction Qᵀ·M·Z = H, Qᵀ·N·Z = T to Hessenberg-triangular form makes each
// point an O(k²) solve.
type pencilProbe struct {
	n, k    int
	m       []float64 // k×k, unreduced
	h, t, z []float64
	lu      []complex128
	y       []complex128
	xr, xi  []float64
	rr, ri  []float64
}

func newPencilProbe(sys *System) *pencilProbe {
	n, m, _ := sys.Dims()
	k := n + m
	f := make([]float64, 4*k*k+4*k)
	take := func(size int) []float64 {
		out := f[:size:size]
		f = f[size:]
		return out
	}
	pp := &pencilProbe{n: n, k: k, lu: make([]complex128, k*k), y: make([]complex128, k)}
	pp.m, pp.h, pp.t, pp.z = take(k*k), take(k*k), take(k*k), take(k*k)
	pp.xr, pp.xi, pp.rr, pp.ri = take(k), take(k), take(k), take(k)
	a, b, c, d := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix(), sys.D.RawMatrix()
	copyBlock(pp.m, k, 0, 0, a.Data, a.Stride, 0, 0, n, n)
	copyBlock(pp.m, k, 0, n, b.Data, b.Stride, 0, 0, n, m)
	copyBlock(pp.m, k, n, 0, c.Data, c.Stride, 0, 0, m, n)
	copyBlock(pp.m, k, n, n, d.Data, d.Stride, 0, 0, m, m)
	copy(pp.h, pp.m)
	for i := range n {
		pp.t[i*k+i] = 1
	}
	impl.Dgghrd(lapack.OrthoNone, lapack.OrthoExplicit, k, 0, k-1, pp.h, k, pp.t, k, nil, 1, pp.z, k)
	return pp
}

// ratioBound returns ‖P(z)x‖/‖x‖ over a lower bound of σ₁(P(z)) for an x that
// inverse iteration drives to the smallest singular direction, +Inf when that
// fails. The residual is formed from the unreduced pencil, so the bound does
// not rest on the accuracy of the reduction or of the solve.
func (pp *pencilProbe) ratioBound(z complex128) float64 {
	if !pp.solve(z) {
		return math.Inf(1)
	}
	n, k := pp.n, pp.k
	zg := blas64.General{Rows: k, Cols: k, Stride: k, Data: pp.z}
	mg := blas64.General{Rows: k, Cols: k, Stride: k, Data: pp.m}
	for i, v := range pp.y {
		pp.rr[i], pp.ri[i] = real(v), imag(v)
	}
	blas64.Gemv(blas.NoTrans, 1, zg, rvec(pp.rr), 0, rvec(pp.xr))
	blas64.Gemv(blas.NoTrans, 1, zg, rvec(pp.ri), 0, rvec(pp.xi))
	blas64.Gemv(blas.NoTrans, 1, mg, rvec(pp.xr), 0, rvec(pp.rr))
	blas64.Gemv(blas.NoTrans, 1, mg, rvec(pp.xi), 0, rvec(pp.ri))
	for i := range n {
		w := z * complex(pp.xr[i], pp.xi[i])
		pp.rr[i] -= real(w)
		pp.ri[i] -= imag(w)
	}
	x := math.Hypot(blas64.Nrm2(rvec(pp.xr)), blas64.Nrm2(rvec(pp.xi)))
	r := math.Hypot(blas64.Nrm2(rvec(pp.rr)), blas64.Nrm2(rvec(pp.ri)))
	// A row norm is at most σ₁.
	top := 0.0
	for i := range k {
		row := blas64.Nrm2(rvec(pp.m[i*k : (i+1)*k]))
		if i < n {
			d := pp.m[i*k+i]
			row = max(cmplx.Abs(complex(d, 0)-z), row-math.Abs(d))
		}
		top = max(top, row)
	}
	ratio := r / x / top
	if math.IsNaN(ratio) {
		return math.Inf(1)
	}
	return ratio
}

// solve sets y to (H − z·T)⁻¹·b, b all ones, scaled to a largest entry near
// one. LU with adjacent-row pivoting replaces a vanishing pivot by a rounding
// of the matrix, as inverse iteration does. It reports false on overflow.
func (pp *pencilProbe) solve(z complex128) bool {
	k, lu, y := pp.k, pp.lu, pp.y
	size := 0.0
	for i := range k {
		h, t, row := pp.h[i*k:(i+1)*k], pp.t[i*k:(i+1)*k], lu[i*k:(i+1)*k]
		for j := max(i-1, 0); j < k; j++ {
			row[j] = complex(h[j], 0) - z*complex(t[j], 0)
			size = max(size, cabs1(row[j]))
		}
		y[i] = 1
	}
	tiny := complex(eps()*size, 0)
	if size == 0 || math.IsInf(size, 0) || math.IsNaN(size) {
		return false
	}
	for j := range k {
		row := lu[j*k : (j+1)*k]
		if j+1 < k {
			next := lu[(j+1)*k : (j+2)*k]
			if cabs1(next[j]) > cabs1(row[j]) {
				for l := j; l < k; l++ {
					row[l], next[l] = next[l], row[l]
				}
				y[j], y[j+1] = y[j+1], y[j]
			}
		}
		if cabs1(row[j]) < real(tiny) {
			row[j] = tiny
		}
		if j+1 < k {
			next := lu[(j+1)*k : (j+2)*k]
			f := next[j] / row[j]
			caxpy(-f, row[j+1:], next[j+1:])
			y[j+1] -= f * y[j]
		}
	}
	big := 0.0
	for i := k - 1; i >= 0; i-- {
		y[i] = (y[i] - cdotu(lu[i*k+i+1:(i+1)*k], y[i+1:])) / lu[i*k+i]
		big = max(big, cabs1(y[i]))
	}
	if !(big > 0) || math.IsInf(big, 0) {
		return false
	}
	s := complex(1/big, 0)
	for i := range y {
		y[i] *= s
	}
	return true
}
