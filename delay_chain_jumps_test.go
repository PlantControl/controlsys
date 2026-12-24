package controlsys

import (
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDelayChainPaddedJumps(t *testing.T) {
	s, err := NewFromSlices(2, 1, 1, []float64{-1.2, .4, -.3, -.8}, []float64{1, .3}, []float64{.7, -.4}, []float64{.1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	const tau = .113
	if err = s.SetInternalDelay([]float64{tau},
		mat.NewDense(2, 1, []float64{.4, -.2}), mat.NewDense(1, 2, []float64{.5, .1}),
		mat.NewDense(1, 1, []float64{.2}), mat.NewDense(1, 1, []float64{.1}), mat.NewDense(1, 1, []float64{.25})); err != nil {
		t.Fatal(err)
	}
	const steps = 113
	c, ok := newDelayChain(s, tau, []int{0}, .01, steps, 1)
	if !ok {
		t.Fatal("chain over budget")
	}
	pulse := []float64{1, 0, -.25}
	for _, shift := range []float64{0, .017, .04} {
		run := func(amp []float64) []float64 {
			y := mat.NewDense(1, steps, nil)
			src := []chainSource{{shift: shift, dir: []float64{0, 0, 1}, amp: amp}}
			if err := c.simulate(t.Context(), src, y, 0, []int{0}); err != nil {
				t.Fatal(err)
			}
			return y.RawRowView(0)
		}
		want := run(pulse)
		if slices.Max(want) <= 0 {
			t.Fatal("no response")
		}
		for _, pad := range []int{0, 17, steps - 1, steps} {
			a := make([]float64, steps)
			a[0] = math.Copysign(0, -1)
			copy(a[pad:], pulse)
			for k, v := range run(a) {
				ref := 0.
				if k >= pad {
					ref = want[k-pad]
				}
				if math.Float64bits(v) != math.Float64bits(ref) {
					t.Fatalf("shift %g, prefix %d, sample %d: %.17g want %.17g", shift, pad, k, v, ref)
				}
			}
		}
	}
}
