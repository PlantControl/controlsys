package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Time responses and C2D of strad1m-lft/212, an internal-delay descriptor
// with LU cond(E) 1.1e5 in the band [1e4, 1e6): Step and Initial on the
// automatic grid, Lsim at dt 1e-2 and 1, and ZOH C2D at dt 1e-2.
func BenchmarkTimeResponseInternalDelayBand(b *testing.B) {
	r := stiffLFTRowNamed(b, "strad1m-lft/212")
	sys := r.system(b)
	x0 := mat.NewVecDense(r.n, r.x0)
	t2, u2 := stiffLFTLsimInput(1e-2)
	t0, u0 := stiffLFTLsimInput(1)
	for _, bc := range []struct {
		name string
		run  func()
	}{
		{"Step", func() { Step(sys, 0) }},
		{"Initial", func() { Initial(sys, x0, 0) }},
		{"Lsim/dt1e-2", func() { Lsim(sys, u2, t2, nil) }},
		{"Lsim/dt1", func() { Lsim(sys, u0, t0, nil) }},
		{"C2D/zoh", func() { sys.C2D(1e-2, C2DOptions{}) }},
	} {
		b.Run(bc.name, func(b *testing.B) {
			for b.Loop() {
				bc.run()
			}
		})
	}
}
