package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStepAndInitialLongActiveDelay(t *testing.T) {
	const rate, tau, end = 5e4, .05, 4.89
	for _, ratio := range []float64{1.25, -.875} {
		s, err := NewFromSlices(4, 1, 1,
			[]float64{-1.5 * rate, .5 * rate, 0, 0, 0, -2 * rate, rate, 0, 0, 0, -1.25 * rate, .25 * rate, 0, 0, 0, -rate},
			[]float64{rate, rate, rate, rate}, []float64{.25, .75, 0, 0}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		b := ratio * rate
		err = s.SetInternalDelay([]float64{tau}, mat.NewDense(4, 1, []float64{b, b, b, b}),
			mat.NewDense(1, 4, []float64{0, .5, .25, .25}), mat.NewDense(1, 1, []float64{.125}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
		if err != nil {
			t.Fatal(err)
		}
		step, err := Step(s, end)
		if err != nil {
			t.Fatal(err)
		}
		initial, err := Initial(s, mat.NewVecDense(4, []float64{1, 1, 1, 1}), end)
		if err != nil {
			t.Fatal(err)
		}

		// All four states coincide. Wave j of the free response is
		// ratio^j exp(-z) z^j/j!, z=rate*(t-j*tau). Integrate for Step.
		state := func(tm float64) (forced, free float64) {
			weight := 1.
			for j := 0; float64(j)*tau <= tm; j++ {
				z := rate * (tm - float64(j)*tau)
				term := math.Exp(-z)
				sum := term
				for k := 1; k <= j && term != 0; k++ {
					term *= z / float64(k)
					sum += term
				}
				free += weight * term
				forced += weight * (1 - sum)
				weight *= ratio
			}
			return forced, free
		}
		for k, r := range []*TimeResponse{step, initial} {
			if len(r.T) != autoMaxSamples || r.T[0] != 0 || math.Abs(r.T[len(r.T)-1]-end) > 1e-12 {
				t.Fatalf("unexpected grid (samples %d)", len(r.T))
			}
			var peak, worst float64
			var at int
			for j, tm := range r.T {
				u := math.Remainder(tm, tau)
				if j%283 != 0 && math.Abs(u) > 61*r.T[1] && j != len(r.T)-1 {
					continue
				}
				f, h := state(tm)
				fd, hd := state(tm - tau)
				want := []float64{f + .125*fd, h + .125*hd}[k]
				got := r.Y.At(0, j)
				peak = math.Max(peak, math.Abs(want))
				if !isFinite(got) {
					t.Fatalf("non-finite at %g", tm)
				}
				if d := math.Abs(got - want); d > worst {
					worst = d
					at = j
				}
			}
			if !(worst <= 1e-8*peak) {
				t.Errorf("gain %g, %s at %g: peak-relative error %.4g", ratio, []string{"Step", "Initial"}[k], r.T[at], worst/peak)
			}
		}
	}
}
