package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

// timeBalance is the state similarity x = P·D·x̂ of DGEBAL on A: Â =
// D⁻¹PᵀAPD, B̂ = D⁻¹PᵀB, Ĉ = CPD, with D a diagonal of powers of two.
type timeBalance struct {
	perm []int
	d    []float64
}

// gradedTimeResponse prepares sys for a time response. A model whose A is
// graded beyond storedEigen's range (largest entry above geevBignum) is
// simulated in its balanced coordinates, an exact similarity, so the
// response and its horizon see the same poles as Poles. Where that is not
// available (descriptor or internal-delay models, or a balanced B, C or x0
// that leaves the normal range) the stored model is simulated and unverified
// is set: its response is returned with ErrAccuracyUnverified.
func gradedTimeResponse(sys *System, x0 *mat.VecDense) (out *System, x0Out *mat.VecDense, unverified bool) {
	if sys == nil || sys.A == nil {
		return sys, x0, false
	}
	n, _, _ := sys.Dims()
	if n == 0 || !(maxAbsEntry(sys.A) > geevBignum) || (x0 != nil && x0.Len() != n) {
		return sys, x0, false
	}
	if sys.IsDescriptor() || sys.LFT != nil {
		return sys, x0, true
	}
	tb, a := newTimeBalance(sys.A)
	b, okB := tb.rows(sys.B)
	c, okC := tb.cols(sys.C)
	if !okB || !okC {
		return sys, x0, true
	}
	if x0 != nil {
		xm, ok := tb.rows(mat.NewDense(n, 1, mat.Col(nil, 0, x0)))
		if !ok {
			return sys, x0, true
		}
		x0 = mat.NewVecDense(n, xm.RawMatrix().Data)
	}
	out = sys.Copy()
	out.A, out.B, out.C = a, b, c
	return out, x0, false
}

// newTimeBalance balances A by DGEBAL and returns the similarity with Â.
func newTimeBalance(A *mat.Dense) (timeBalance, *mat.Dense) {
	n, _ := A.Dims()
	a := mat.DenseCopyOf(A)
	raw := a.RawMatrix()
	scale := make([]float64, n)
	ilo, ihi := gonum.Implementation{}.Dgebal(lapack.PermuteScale, n, raw.Data, raw.Stride, scale)
	tb := timeBalance{perm: make([]int, n), d: make([]float64, n)}
	for i := range n {
		tb.perm[i], tb.d[i] = i, 1
	}
	for i := n - 1; i > ihi; i-- {
		k := int(scale[i])
		tb.perm[i], tb.perm[k] = tb.perm[k], tb.perm[i]
	}
	for i := range ilo {
		k := int(scale[i])
		tb.perm[i], tb.perm[k] = tb.perm[k], tb.perm[i]
	}
	for i := ilo; i <= ihi; i++ {
		tb.d[i] = scale[i]
	}
	return tb, a
}

// rows returns D⁻¹PᵀM, false if an entry leaves the normal range.
func (tb timeBalance) rows(m *mat.Dense) (*mat.Dense, bool) {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		srow := src.Data[tb.perm[i]*src.Stride : tb.perm[i]*src.Stride+c]
		for j, v := range srow {
			w := v / tb.d[i]
			if !normalScaled(v, w) {
				return nil, false
			}
			dst.Data[i*dst.Stride+j] = w
		}
	}
	return out, true
}

// cols returns MPD, false if an entry leaves the normal range.
func (tb timeBalance) cols(m *mat.Dense) (*mat.Dense, bool) {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		for j := range c {
			v := src.Data[i*src.Stride+tb.perm[j]]
			w := v * tb.d[j]
			if !normalScaled(v, w) {
				return nil, false
			}
			dst.Data[i*dst.Stride+j] = w
		}
	}
	return out, true
}

// normalScaled reports whether w, a power-of-two scaling of v, kept v exactly.
func normalScaled(v, w float64) bool {
	return v == 0 || (!math.IsInf(w, 0) && math.Abs(w) >= 0x1p-1022)
}

func gradedTimeResponseErr(op string, resp *TimeResponse, err error, unverified bool) (*TimeResponse, error) {
	if err == nil && unverified {
		err = fmt.Errorf("%s: A spans more than the eigensolver's range and cannot be balanced: %w", op, ErrAccuracyUnverified)
	}
	return resp, err
}
