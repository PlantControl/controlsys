package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// gradedTimeResponse prepares sys for a time response. A model whose A is
// graded beyond xGEEV's range (geevFlushes) is simulated in the coordinates
// of Ssbal, an exact power-of-two similarity that balances A, B and C
// together, so the response and its horizon see the poles Poles returns.
// Where that is not available (descriptor or internal-delay models, or a
// scaling that leaves the normal range) the stored model is simulated and
// unverified is set: its response is returned with ErrAccuracyUnverified.
func gradedTimeResponse(sys *System, x0 *mat.VecDense) (out *System, x0Out *mat.VecDense, unverified bool) {
	if sys == nil || sys.A == nil {
		return sys, x0, false
	}
	n, _, _ := sys.Dims()
	if n == 0 || !geevFlushes(sys.A) || (x0 != nil && x0.Len() != n) {
		return sys, x0, false
	}
	if sys.IsDescriptor() || sys.LFT != nil {
		return sys, x0, true
	}
	bal, err := Ssbal(sys)
	if err != nil {
		return sys, x0, true
	}
	t := make([]float64, n)
	for i := range n {
		t[i] = bal.T.At(i, i)
	}
	if !scaledExactly(sys, bal.Sys, t) {
		return sys, x0, true
	}
	if x0 != nil {
		xs := mat.NewVecDense(n, nil)
		for i := range n {
			v := x0.AtVec(i)
			w := v * t[i]
			if !normalScaled(v, w) {
				return sys, x0, true
			}
			xs.SetVec(i, w)
		}
		x0 = xs
	}
	return bal.Sys, x0, false
}

// scaledExactly reports whether b is (T·A/T, T·B, C/T) of a with no entry
// rounded, T = diag(t).
func scaledExactly(a, b *System, t []float64) bool {
	n, m, p := a.Dims()
	e := make([]int, n)
	for i, v := range t {
		_, e[i] = math.Frexp(v)
	}
	for i := range n {
		for j := range n {
			if !normalScaled(a.A.At(i, j), b.A.At(i, j)) || b.A.At(i, j) != math.Ldexp(a.A.At(i, j), e[i]-e[j]) {
				return false
			}
		}
		for j := range m {
			if !normalScaled(a.B.At(i, j), b.B.At(i, j)) {
				return false
			}
		}
	}
	for i := range p {
		for j := range n {
			if !normalScaled(a.C.At(i, j), b.C.At(i, j)) {
				return false
			}
		}
	}
	return true
}

// normalScaled reports whether w, a power-of-two scaling of v, kept v
// exactly: v is zero or w is finite and normal.
func normalScaled(v, w float64) bool {
	return v == 0 || (!math.IsInf(w, 0) && !math.IsNaN(w) && math.Abs(w) >= 0x1p-1022)
}

func gradedTimeResponseErr(op string, resp *TimeResponse, err error, unverified bool) (*TimeResponse, error) {
	if err == nil && unverified {
		err = fmt.Errorf("%s: A is graded beyond the eigensolver's range and cannot be balanced: %w", op, ErrAccuracyUnverified)
	}
	return resp, err
}
