package controlsys

import (
	"math"
	"math/cmplx"
)

// pidtuneSignedMargins returns the phase margin 180°+∠L, wrapped to
// (−180°, 180°] as MATLAB margin reports it, at every gain crossover of L on
// [wMin, wMax] (log sweep, bisected), and the sampled peak of 1/|1+L|.
func pidtuneSignedMargins(L func(float64) complex128, wMin, wMax float64) (pms []float64, ms float64) {
	f := func(w float64) float64 { return cmplx.Abs(L(w)) - 1 }
	prevW, prev := wMin, f(wMin)
	for w := wMin * 1.001; w <= wMax; w *= 1.001 {
		ms = math.Max(ms, 1/cmplx.Abs(1+L(w)))
		cur := f(w)
		if prev*cur <= 0 && prev != cur {
			lo, hi := prevW, w
			for range 60 {
				mid := math.Sqrt(lo * hi)
				if f(lo)*f(mid) <= 0 {
					hi = mid
				} else {
					lo = mid
				}
			}
			pm := 180 + cmplx.Phase(L(lo))*180/math.Pi
			if pm > 180 {
				pm -= 360
			}
			pms = append(pms, pm)
		}
		prevW, prev = w, cur
	}
	return pms, ms
}
