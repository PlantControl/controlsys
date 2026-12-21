package controlsys

import (
	"math"
	"testing"
)

// For L=(1+1/z)^2/8 + (c3/z^3 + c4/z^4)/8 and y=1+cos θ,
// Im(8L)/sin θ is 3e−2y or e−2y to O(ey). At the interior
// crossing L=−e/4 to O(e²). At Nyquist L is exactly ±e/8.
func TestAllMarginDistinctCrossingsAtRoundedNyquist(t *testing.T) {
	for _, dt := range []float64{1, 0.01, 8} {
		for _, e := range []float64{0x1p-80, 0x1p-114, 0x1p-200} {
			for _, gain := range []float64{1, 2 / e} {
				for _, pair := range []bool{false, true} {
					c3, c4 := -e, 0.0
					angle := math.Sqrt(3 * e)
					want := []float64{-20 * math.Log10(gain*e/4)}
					if pair {
						c3, c4 = 5*e, 4*e
						angle = math.Sqrt(e)
						want = append(want, -20*math.Log10(gain*e/8))
					}
					sys, err := NewFromSlices(4, 1, 1,
						[]float64{0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0},
						[]float64{1, 0, 0, 0}, []float64{gain / 4, gain / 8, gain * c3 / 8, gain * c4 / 8}, []float64{gain / 8}, dt)
					if err != nil {
						t.Fatal(err)
					}
					r, err := AllMargin(sys)
					if err != nil {
						t.Fatalf("dt=%g e=%g gain=%g pair=%v: %v", dt, e, gain, pair, err)
					}
					if len(r.PhaseCrossFreqs) != len(want) || len(r.GainMargins) != len(want) {
						t.Errorf("dt=%g e=%g gain=%g: crossings %.17g margins %g, want %g", dt, e, gain, r.PhaseCrossFreqs, r.GainMargins, want)
						continue
					}
					for i, gm := range want {
						w := math.Pi / dt
						if i == 0 {
							w = (math.Pi - angle) / dt
						}
						got := r.PhaseCrossFreqs[i]
						if !(math.Abs(got-w) <= 3*eps()*w && got <= math.Pi/dt && math.Abs(r.GainMargins[i]-gm) <= 1e-10) {
							t.Errorf("dt=%g e=%g gain=%g i=%d: frequency %.17g GM %g, want %.17g GM %g", dt, e, gain, i, got, r.GainMargins[i], w, gm)
						}
					}
					if dt == 1 {
						single, err := Margin(sys)
						if err != nil {
							t.Fatal(err)
						}
						w, ok := single.PhaseCrossover()
						if !ok || w != r.PhaseCrossFreqs[0] || !(math.Abs(single.GainMargin-want[0]) <= 1e-10) {
							t.Errorf("Margin e=%g gain=%g: GM=%g w=%g ok=%v, want %g", e, gain, single.GainMargin, w, ok, want[0])
						}
					}
				}
			}
		}
	}
}
