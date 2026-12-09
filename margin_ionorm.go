package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// ioNormalBits is the binary-exponent excess of max|B| or max|C| over
// ioNormalised's reference past which it scales them down.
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
// above the largest |A| or |E| entry, E = I for an explicit model, nil
// otherwise or where a scaled entry would not be exact. The identity keeps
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
	ref := maxAbsSlice(sys.A.RawMatrix().Data)
	if sys.E != nil {
		ref = max(ref, maxAbsSlice(sys.E.RawMatrix().Data))
	} else {
		ref = max(ref, 1)
	}
	if ref == 0 || !isFinite(ref) {
		return nil
	}
	_, eRef := math.Frexp(ref)
	excess := func(v []float64) int {
		mx := maxAbsSlice(v)
		if mx == 0 || !isFinite(mx) {
			return 0
		}
		_, e := math.Frexp(mx)
		if e-eRef <= ioNormalBits {
			return 0
		}
		return e - eRef
	}
	b, c, d := mat.Col(nil, 0, sys.B), mat.Row(nil, 0, sys.C), sys.D.At(0, 0)
	pb, qc := excess(b), excess(c)
	if pb+qc == 0 {
		return nil
	}
	bs, ok := ldexpExact(b, -pb)
	if !ok {
		return nil
	}
	cs, ok := ldexpExact(c, -qc)
	if !ok {
		return nil
	}
	ds, ok := ldexpExact([]float64{d}, -(pb + qc))
	if !ok {
		return nil
	}
	ns := sys.Copy()
	for i := range n {
		ns.B.Set(i, 0, bs[i])
		ns.C.Set(0, i, cs[i])
	}
	ns.D.Set(0, 0, ds[0])
	return &ioNormal{sys: ns, k: pb + qc}
}

// scaleUp is h·2^k, ok false where it leaves float64 range.
func (io *ioNormal) scaleUp(h complex128) (complex128, bool) {
	re, im := math.Ldexp(real(h), io.k), math.Ldexp(imag(h), io.k)
	if math.IsInf(re, 0) || math.IsInf(im, 0) {
		return 0, false
	}
	return complex(re, im), true
}
