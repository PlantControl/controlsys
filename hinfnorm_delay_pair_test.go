package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// matrixWraps are the constant U, V, d of the 2×2 gains U·diag(G, d)·V.
var matrixWraps = []struct {
	name string
	d    float64
	u, v []float64
}{
	{"diag", 0.01, []float64{1, 0, 0, 1}, []float64{1, 0, 0, 1}},
	{"coupled", 0.3, []float64{1, 0.4, -0.3, 0.8}, []float64{0.7, -0.2, 0.5, 1.1}},
}

// wrapMatrixGain returns U·diag(G, d)·V for the SISO sys with response
// resp, and σ_max of its response in closed form.
func wrapMatrixGain(t testing.TB, sys *System, resp func(float64) complex128, d float64, u, v []float64) (*System, func(float64) float64) {
	t.Helper()
	gain := func(r, c int, x []float64) *System {
		g, err := NewGain(mat.NewDense(r, c, x), 0)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	ap, err := Append(sys, gain(1, 1, []float64{d}))
	if err != nil {
		t.Fatal(err)
	}
	if ap, err = Series(gain(2, 2, v), ap); err != nil {
		t.Fatal(err)
	}
	if ap, err = Series(ap, gain(2, 2, u)); err != nil {
		t.Fatal(err)
	}
	sigma := func(w float64) float64 {
		g := [2]complex128{resp(w), complex(d, 0)}
		var m [2][2]complex128
		for i := range 2 {
			for j := range 2 {
				for k := range 2 {
					m[i][j] += complex(u[i*2+k]*v[k*2+j], 0) * g[k]
				}
			}
		}
		return oracleSigmaMax2(m)
	}
	return ap, sigma
}

func BenchmarkHinfNorm_DelayMatrixLimitAtInf(b *testing.B) {
	for _, c := range limitAtInfCases[:3] {
		sys, resp, _ := feedthroughDifferenceResponse(b, c.d22, c.d12, c.d21, []float64{c.h, 2 * c.h}, [2]float64{1, 2})
		for _, m := range matrixWraps {
			ms, _ := wrapMatrixGain(b, sys, resp, m.d, m.u, m.v)
			b.Run(c.name+"/"+m.name, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, w, err := delayedPeak(ms); err != nil || !math.IsInf(w, 1) {
						b.Fatal(w, err)
					}
				}
			})
		}
	}
}
