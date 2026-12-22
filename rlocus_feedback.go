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
	return verifiedIntegerRoots(ipolyReverse(p))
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
