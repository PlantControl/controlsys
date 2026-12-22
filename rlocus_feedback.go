package controlsys

import (
	"math"
	"math/cmplx"
)

// Form det(sI-A) + K(D det(sI-A) + C adj(sI-A) B) before rounding.
// Keep hidden modes even when the transfer function cancels them.
func feedbackPoles(lp *loopPolys, gain float64) ([]complex128, bool) {
	if lp == nil {
		return nil, false
	}
	k := xpDyadicInts([]dyadic{newDyadic(1), newDyadic(gain)})
	p := ipolyAxpy(k[0], lp.denZ, k[1], lp.numZ)
	if len(p) != len(lp.denZ) {
		return nil, false
	}
	if lp.dt == 0 {
		for i, x := range p {
			x.Lsh(x, uint(i*lp.k))
		}
	}
	q := ipolyReverse(p)
	out := make([]complex128, 0, len(p)-1)
	for len(q) > 1 {
		f, g, ok := rootFactor(q)
		if !ok {
			return nil, false
		}
		roots, ok := feedbackSimplePoles(f)
		if !ok {
			return nil, false
		}
		out = append(out, roots...)
		q = g
	}
	return out, len(out) == len(p)-1
}

// Disjoint disks around the high-precision iterates account for the full
// degree. Distinct roots can round to the same complex128.
func feedbackSimplePoles(f ipoly) ([]complex128, bool) {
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
		// Scale the radius before rounding it, including for subnormal poles.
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

// A backward error of n·ε on the spectral scale costs more than
// 2⁻³² relative accuracy on poles smaller than n·2⁻²⁰ of that scale.
func feedbackSmall(n int, smallest, largest float64) bool {
	return n > 1 && n <= marginCountMaxOrder && smallest < float64(n)*0x1p-20*largest
}

// Disjoint B and C can send several poles out together without
// changing the trace. Compare the product outside the open-loop
// disk and check the slowest pole on both spectral scales.
func feedbackSpread(poles []complex128, radius float64) bool {
	if len(poles) < 2 || radius == 0 {
		return false
	}
	growth := float64(len(poles))
	count := 0
	smallest, largest := math.Inf(1), radius
	for _, p := range poles {
		r := cmplx.Abs(p)
		smallest = min(smallest, r)
		largest = max(largest, r)
		if r > 2*radius {
			growth *= r / radius
			count++
		}
	}
	return feedbackSmall(len(poles), smallest, largest) || len(poles) > 2 && count >= 2 && growth > 0x1p20
}
