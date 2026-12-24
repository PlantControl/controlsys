package controlsys

import (
	"math"
	"testing"
)

// checkDCGainExactLimitEntries checks that every entry of g is the float
// model's exact limit: the same infinity, or within 1e-9 when finite.
func checkDCGainExactLimitEntries(t *testing.T, name string, n, m, p int, a, b, c, d, g []float64, dt float64) {
	t.Helper()
	x0 := 0.0
	if dt > 0 {
		x0 = 1
	}
	want := dcGainRationalLimit(n, m, p, a, b, c, d, x0)
	for k, v := range g {
		w := want[k]
		if math.IsInf(w, 0) || w == 0 {
			if v != w {
				t.Errorf("%s: entry %d = %v, exact limit %v", name, k, v, w)
			}
		} else if !(math.Abs(v-w) <= 1e-9*math.Abs(w)) {
			t.Errorf("%s: entry %d = %.17g, exact limit %.17g", name, k, v, w)
		}
	}
}
