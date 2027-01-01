package controlsys

import (
	"math"
)

func gammaN(k int) float64 {
	ku := float64(k) * eps()
	return ku / (1 - ku)
}

// denseSampler evaluates the strictly proper response C(sI−A)⁻¹B of an explicit
// realization by GEPP at each point.
type denseSampler struct {
	balancedRealization
	x    []complex128 // row-major n×n
	u    []complex128 // row-major n×m
	absU []float64
	piv  []int
}

func newDenseSampler(br balancedRealization) *denseSampler {
	n, m := br.n, br.m
	work := make([]complex128, n*n+n*m)
	return &denseSampler{br, work[:n*n], work[n*n:], make([]float64, n*m), make([]int, n)}
}

// sampleInto sets the row-major p×m g to the response at s and terms to each
// entry's own terms Σ_l |C_il||X_lj|, X = (sI−A)⁻¹B. It reports false at an
// exactly zero or non-finite pivot.
func (d *denseSampler) sampleInto(s complex128, g []complex128, terms []float64) bool {
	n, m := d.n, d.m
	for i, a := range d.a {
		d.x[i] = complex(-a, 0)
	}
	for i := range n {
		d.x[i*n+i] += s
	}
	if !cLUFactor(d.x, d.piv, n) {
		return false
	}
	for i, b := range d.b {
		d.u[i] = complex(b, 0)
	}
	cLUSolve(d.x, d.piv, d.u, n, m)
	for i, z := range d.u {
		d.absU[i] = cabs(z)
	}
	for i := range d.p {
		ci := d.c[i*n : (i+1)*n]
		for j := range m {
			var gr, gi, t float64
			for l, c := range ci {
				z := d.u[l*m+j]
				gr += c * real(z)
				gi += c * imag(z)
				t += math.Abs(c) * d.absU[l*m+j]
			}
			g[i*m+j], terms[i*m+j] = complex(gr, gi), t
		}
	}
	return true
}

// cabs is |z|, by math.Hypot only where the squares leave the normal range.
func cabs(z complex128) float64 {
	re, im := real(z), imag(z)
	if s := re*re + im*im; s > 0x1p-1000 && s < 0x1p1000 {
		return math.Sqrt(s)
	}
	return math.Hypot(re, im)
}
