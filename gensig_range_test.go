package controlsys

import (
	"math"
	"testing"
)

func TestGenSigExtremePhase(t *testing.T) {
	const tiny = math.SmallestNonzeroFloat64
	s := math.Sqrt(3) / 2
	for _, tc := range []struct {
		tau, ts             float64
		sine, square, pulse []float64
	}{
		{1e308, 5e307, []float64{0, 0, 0}, []float64{0, 1, 0}, []float64{0, 0, 1}},
		{4 * tiny, tiny, []float64{0, 1, 0, -1, 0}, []float64{0, 0, 1, 1, 0}, []float64{0, 0, 0, 0, 1}},
		{3 * tiny, 0x1p900, []float64{0, s, -s}, []float64{0, 0, 1}, []float64{0, 1, 1}},
		// t[3] rounds up by two and is 2 modulo 3.
		{3, 0x1p53 + 2, []float64{0, s, -s, -s}, []float64{0, 0, 1, 1}, []float64{0, 1, 1, 1}},
	} {
		for wave, want := range map[string][]float64{"sine": tc.sine, "square": tc.square, "pulse": tc.pulse} {
			tf := float64(len(want)-1) * tc.ts
			u, grid, err := GenSig(wave, tc.tau, tf, tc.ts)
			if err != nil || len(grid) != len(want) || len(u) != len(want) {
				t.Fatalf("%s tau=%g ts=%g: got %v, %v, %v", wave, tc.tau, tc.ts, u, grid, err)
			}
			for k, w := range want {
				if grid[k] != float64(k)*tc.ts || !(math.Abs(u[k]-w) <= 1e-14) {
					t.Errorf("%s tau=%g at %g: got %g, want %g", wave, tc.tau, grid[k], u[k], w)
				}
			}
		}
	}
}
