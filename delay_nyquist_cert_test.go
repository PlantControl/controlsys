package controlsys

import (
	"fmt"
)

// closeZeroPairLoop returns L = (Q − D)/D·e^{−τs} with D = (s+1)⁴ and
// Q = ((s+δ)² + (ω₀−ε)²)((s+δ)² + (ω₀+ε)²), so that for small τ the
// closed-loop roots sit near −δ ± j(ω₀ ± ε): two zeros of 1+L within one
// sampling interval of the axis, which turn its phase by 2π between two
// grid points whose wrapped phase step is small.
func closeZeroPairLoop(w0, eps, delta, tau float64) quasiLoop {
	q1 := []float64{1, 2 * delta, delta*delta + (w0-eps)*(w0-eps)}
	q2 := []float64{1, 2 * delta, delta*delta + (w0+eps)*(w0+eps)}
	d := polyMul(polyMul([]float64{1, 1}, []float64{1, 1}), polyMul([]float64{1, 1}, []float64{1, 1}))
	num := polyAdd(polyMul(q1, q2), polyScale(d, -1))[1:]
	return quasiLoop{name: fmt.Sprintf("w0=%g/eps=%g/delta=%g/tau=%g", w0, eps, delta, tau), num: num, den: d, tau: tau, box: 200}
}
