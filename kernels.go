package controlsys

import (
	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/blas/cblas128"
)

// kernelMin is the vector length from which a gonum kernel repays its call
// overhead. Shorter vectors, those of most models, are summed in place.
const kernelMin = 16

func rvec(x []float64) blas64.Vector { return blas64.Vector{N: len(x), Inc: 1, Data: x} }

func cvec(x []complex128) cblas128.Vector { return cblas128.Vector{N: len(x), Inc: 1, Data: x} }

// rdot returns xᵀ·y for y at least as long as x.
func rdot(x, y []float64) float64 {
	y = y[:len(x)]
	if len(x) >= kernelMin {
		return blas64.Dot(rvec(x), rvec(y))
	}
	s := 0.0
	for i, v := range x {
		s += v * y[i]
	}
	return s
}

// cdotu returns xᵀ·y, unconjugated, for y at least as long as x.
func cdotu(x, y []complex128) complex128 {
	y = y[:len(x)]
	if len(x) >= kernelMin {
		return cblas128.Dotu(cvec(x), cvec(y))
	}
	var re, im float64
	for i, v := range x {
		w := y[i]
		re += real(v)*real(w) - imag(v)*imag(w)
		im += real(v)*imag(w) + imag(v)*real(w)
	}
	return complex(re, im)
}

// caxpy adds alpha·x to y, which is at least as long as x.
func caxpy(alpha complex128, x, y []complex128) {
	y = y[:len(x)]
	if len(x) >= 2*kernelMin {
		cblas128.Axpy(alpha, cvec(x), cvec(y))
		return
	}
	for i, v := range x {
		y[i] += alpha * v
	}
}

// addMulVec sets y to alpha·A·x + beta·y, alpha and beta being ±1 or 0.
func addMulVec(alpha float64, a blas64.General, x []float64, beta float64, y blas64.Vector) {
	if a.Rows >= kernelMin && a.Cols >= kernelMin {
		blas64.Gemv(blas.NoTrans, alpha, a, rvec(x[:a.Cols]), beta, y)
		return
	}
	for i := range a.Rows {
		v := alpha * rdot(a.Data[i*a.Stride:i*a.Stride+a.Cols], x)
		if beta != 0 {
			v += beta * y.Data[i*y.Inc]
		}
		y.Data[i*y.Inc] = v
	}
}

// addRowsMulTrans adds x·aᵀ to y. With few rows in x it takes one Dgemv per
// row, because Dgemm would repack all of a for them on every call. The limits
// are measured: once a leaves the cache, Dgemm wins from fewer rows.
func addRowsMulTrans(x, a, y blas64.General) {
	if x.Rows > 12 || x.Rows > 4 && a.Rows*a.Cols > 512*512 {
		blas64.Gemm(blas.NoTrans, blas.Trans, 1, x, a, 1, y)
		return
	}
	for i := range x.Rows {
		blas64.Gemv(blas.NoTrans, 1, a, rvec(x.Data[i*x.Stride:i*x.Stride+x.Cols]), 1, rvec(y.Data[i*y.Stride:i*y.Stride+y.Cols]))
	}
}
