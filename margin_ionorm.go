package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// ioNormalBits limits the difference in binary exponents before rescaling
// an input or output to avoid losing a crossing during balancing.
const ioNormalBits = 26

// ioNormal is a SISO loop with B scaled by 2^−p and C by 2^−q, D by 2^−k
// with k = p + q, every entry exactly: L = 2^k·L_N, so the phase and the
// real-axis crossings of L_N are those of L.
type ioNormal struct {
	sys *System
	k   int
}

func normalizedIO(sys *System, p, q int) *ioNormal {
	if p == 0 && q == 0 {
		return nil
	}
	ns := sys.Copy()
	scale := func(dst, src *mat.Dense, k int) bool {
		return k == 0 || scaleExact(dst, src, func(int, int) int { return -k })
	}
	if !scale(ns.B, sys.B, p) || !scale(ns.C, sys.C, q) || !scale(ns.D, sys.D, p+q) {
		return nil
	}
	return &ioNormal{sys: ns, k: p + q}
}

// Equalize tiny channels by an exact state similarity. It preserves the
// transfer and reduces the risk of state underflow in solves and tuning.
func sisoBalancedIO(sys *System) *System {
	if sys.n() == 0 || sys.internalDelayCount() != 0 {
		return sys
	}
	b, c := maxAbsEntry(sys.B), maxAbsEntry(sys.C)
	if b == 0 || c == 0 {
		return sys
	}
	_, eb := math.Frexp(b)
	_, ec := math.Frexp(c)
	if min(eb, ec) >= 1-ioNormalBits || max(eb, ec)-min(eb, ec) <= 2*ioNormalBits {
		return sys
	}
	p := (eb - ec + 1) >> 1
	if io := normalizedIO(sys, p, -p); io != nil {
		return io.sys
	}
	return sys
}

// scaleExact sets dst[i,j] = src[i,j]·2^e(i,j) and reports whether
// every entry is exact: finite and recovered by the inverse scaling.
func scaleExact(dst, src *mat.Dense, e func(i, j int) int) bool {
	if src == nil {
		return true
	}
	r, c := src.Dims()
	s, d := src.RawMatrix(), dst.RawMatrix()
	for i := range r {
		for j := range c {
			x := s.Data[i*s.Stride+j]
			y := math.Ldexp(x, e(i, j))
			if math.IsInf(y, 0) || math.Ldexp(y, -e(i, j)) != x {
				return false
			}
			d.Data[i*d.Stride+j] = y
		}
	}
	return true
}
