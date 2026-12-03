package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Time responses of census stiff internal-delay rows (stiffLFTRows) on the
// automatic grid: strad2-lft/8 (cond(E) 2.9e9) takes the parts with the hold
// for Step and Initial and, at dt 1e-7, Lsim; at dt 1e-2 Lsim takes the
// exact chain of the fold; Impulse is the fold's free response;
// strad1m-lft/12 is a band Impulse (cond(E) 3.8e5).
func BenchmarkTimeResponseStiffLFT(b *testing.B) {
	r := stiffLFTRowNamed(b, "strad2-lft/8")
	sys := r.system(b)
	x0 := mat.NewVecDense(r.n, r.x0)
	band := stiffLFTRowNamed(b, "strad1m-lft/12").system(b)
	fine, uf := stiffLFTLsimInput(1e-7)
	coarse, uc := stiffLFTLsimInput(1e-2)
	for _, bc := range []struct {
		name string
		run  func()
	}{
		{"Step", func() { Step(sys, 0) }},
		{"Initial", func() { Initial(sys, x0, 0) }},
		{"Lsim/parts", func() { Lsim(sys, uf, fine, nil) }},
		{"Lsim/fold", func() { Lsim(sys, uc, coarse, nil) }},
		{"Impulse", func() { Impulse(sys, 0) }},
		{"Impulse/band", func() { Impulse(band, 0) }},
	} {
		b.Run(bc.name, func(b *testing.B) {
			for b.Loop() {
				bc.run()
			}
		})
	}
}
