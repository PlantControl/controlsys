package controlsys

import (
	"math"
	"math/cmplx"
)

// verifiedIntegerRoots takes integer coefficients in descending powers.
// Each square-free factor contributes a separate set of root bounds.
func verifiedIntegerRoots(q ipoly) ([]complex128, bool) {
	degree := len(q) - 1
	out := make([]complex128, 0, degree)
	for len(q) > 1 {
		f, g, ok := rootFactor(q)
		if !ok {
			return nil, false
		}
		roots, ok := verifiedSimpleRoots(f)
		if !ok {
			return nil, false
		}
		out = append(out, roots...)
		q = g
	}
	return out, len(out) == degree
}

// Disjoint disks around the high-precision iterates account for the full
// degree. Distinct roots can round to the same complex128.
func verifiedSimpleRoots(f ipoly) ([]complex128, bool) {
	n := len(f) - 1
	roots, ok := aberthFactor(f)
	if !ok {
		return nil, false
	}
	z, ok := roundedPolyRoots(roots)
	if !ok || len(z) != n {
		return nil, false
	}
	z, ok = matchedConjugateClosed(z)
	if !ok {
		return nil, false
	}
	x := zpkExactRoots{cp: f}
	radii := make([]float64, n)
	for i, v := range z {
		mag := cmplx.Abs(v)
		if math.IsInf(mag, 1) || math.IsNaN(mag) || v == 0 && f[n].Sign() != 0 {
			return nil, false
		}
		// Scale the radius before rounding it, including for subnormal roots.
		frac, e := math.Frexp(mag)
		x.e = -e
		w := zpkBigC{roots[i].re, roots[i].im}
		r := x.bound(w)
		delta := w.sub(zpkBigCOf(v))
		delta.re.SetMantExp(delta.re, -e)
		delta.im.SetMantExp(delta.im, -e)
		if !(r+delta.abs() <= 1e-12*frac) {
			return nil, false
		}
		if r > 0 {
			r = math.Nextafter(math.Ldexp(r, e), math.Inf(1))
		}
		for j := range i {
			if w.sub(zpkBigC{roots[j].re, roots[j].im}).abs() <= 2*(r+radii[j]) {
				return nil, false
			}
		}
		radii[i] = r
	}
	return z, true
}
