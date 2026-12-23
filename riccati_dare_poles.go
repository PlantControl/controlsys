package controlsys

import (
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// The squared norm bounds the scale of cancellation in tr(C²). Once an
// ulp at this scale spans one, rounding C can change stability outright.
func dareLoopSensitive(norm float64) bool {
	return norm*eps()*norm >= 1
}

func darePolesStable(poles []complex128, n int) bool {
	if len(poles) != n {
		return false
	}
	for _, v := range poles {
		if !(cmplx.Abs(v) < 1) {
			return false
		}
	}
	return true
}

// With M = [A B; K I] and L = diag(E, 0), det(zL-M) is
// (-1)^m det(zE-A+BK). No entry of BK or E⁻¹(A-BK) is rounded.
// A resolved nil spectrum means that the exact loop is not Schur stable.
func exactDarePoles(A, B, K, E *mat.Dense, scale float64) (poles []complex128, resolved bool) {
	n, m := B.Dims()
	size := n + m
	if size > exactPencilMaxStates+1 || !dareLoopSensitive(scale) || !allFiniteDense(K) {
		return nil, false
	}
	l, a := make([]float64, size*size), make([]float64, size*size)
	put := func(dst []float64, src *mat.Dense) {
		raw := src.RawMatrix()
		copyStrided(dst, size, raw.Data, raw.Stride, raw.Rows, raw.Cols)
	}
	put(a, A)
	put(a[n:], B)
	put(a[n*size:], K)
	for i := n; i < size; i++ {
		a[i*size+i] = 1
	}
	if E == nil {
		for i := range n {
			l[i*size+i] = 1
		}
	} else {
		put(l, E)
	}
	li, mi, ok := integerPencil(l, a)
	if !ok || !exactPencilWithinBudget(li, mi, size) {
		return nil, false
	}
	p := integerDescending(exactDetPoly(li, mi, size, n))
	if len(p) != n+1 {
		return nil, false
	}
	if !intSchur(p) {
		return nil, true
	}
	roots, ok := verifiedIntegerRoots(p)
	if !ok || !darePolesStable(roots, n) {
		return nil, false
	}
	return roots, true
}
