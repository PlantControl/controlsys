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

// ioNormalised returns the I/O normalisation of the SISO model sys without
// internal delays whose B or C sits more than ioNormalBits binary orders
// above max(|A|, |E|) or below min(1, max(|A|, |E|)). E is I for
// an explicit model. Return nil when the model is already in range or
// the scaling would not be exact. The identity keeps
// B and C of a loop with A ~ 1e-190 after time scaling at order 1: scaled to
// A's order, the boundary pencils pass the solve's rounding test, and
// polish drops crossings their noisy phase cannot verify.
// Balancing [A B; C 0] with B or C ≫ A, as under an I/O scaling of 2^300,
// distorts Â by up to 1e75, and the pivots of the solve at a regular ω fall
// below its singularity threshold (UZHTIE); the QZ of L − L~ loses its
// boundary roots the same way.
func ioNormalised(sys *System) *ioNormal {
	n, m, p := sys.Dims()
	if n == 0 || m != 1 || p != 1 || sys.internalDelayCount() > 0 {
		return nil
	}
	ref := maxAbsEntry(sys.A)
	if sys.E != nil {
		ref = max(ref, maxAbsEntry(sys.E))
	} else {
		ref = max(ref, 1)
	}
	if ref == 0 || !isFinite(ref) {
		return nil
	}
	_, eRef := math.Frexp(ref)
	shift := func(v *mat.Dense) int {
		mx := maxAbsEntry(v)
		if mx == 0 || !isFinite(mx) {
			return 0
		}
		_, e := math.Frexp(mx)
		if e-eRef > ioNormalBits {
			return e - eRef
		}
		lo := min(1, eRef)
		if lo-e > ioNormalBits {
			return e - lo
		}
		return 0
	}
	return normalizedIO(sys, shift(sys.B), shift(sys.C))
}

func normalizedIO(sys *System, p, q int) *ioNormal {
	if p == 0 && q == 0 {
		return nil
	}
	ns := sys.Copy()
	scale := func(dst, src *mat.Dense, k int) bool {
		return k == 0 || pidScaleExact(dst, src, func(int, int) int { return -k })
	}
	if !scale(ns.B, sys.B, p) || !scale(ns.C, sys.C, q) || !scale(ns.D, sys.D, p+q) {
		return nil
	}
	return &ioNormal{sys: ns, k: p + q}
}

// scaleUp is h·2^k, ok false on overflow or inexact underflow.
func (io *ioNormal) scaleUp(h complex128) (complex128, bool) {
	re, im := math.Ldexp(real(h), io.k), math.Ldexp(imag(h), io.k)
	if !isFinite(re) || !isFinite(im) || io.k < 0 && (math.Ldexp(re, -io.k) != real(h) || math.Ldexp(im, -io.k) != imag(h)) {
		return 0, false
	}
	return complex(re, im), true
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
