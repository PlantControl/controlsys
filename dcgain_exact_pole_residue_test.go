package controlsys

import (
	"math"
	"testing"
)

// dcGainRationalLimit is the σ → 0 limit of each entry of the float model at
// x0, by exact rational arithmetic independent of the library's solver.
func dcGainRationalLimit(n, m, p int, a, b, c, d []float64, x0 float64) []float64 {
	den, at := fzCharPolyExact(a, n), fzRat(x0)
	out := make([]float64, p*m)
	bj := make([]float64, n)
	for i := range p {
		for j := range m {
			for k := range n {
				bj[k] = b[k*m+j]
			}
			num := fzPencilDetRat(n, 1, a, bj, c[i*n:(i+1)*n], []float64{d[i*m+j]})
			out[i*m+j] = fzLimitAt(num, den, at)
		}
	}
	return out
}

func checkDCGainAgainstRationalLimit(t *testing.T, name string, n, m, p int, a, b, c, d []float64, dt float64) {
	t.Helper()
	sys, err := NewFromSlices(n, m, p, a, b, c, d, dt)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	g, err := sys.DCGain()
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	x0 := 0.0
	if dt > 0 {
		x0 = 1
	}
	want := dcGainRationalLimit(n, m, p, a, b, c, d, x0)
	for k, v := range g.RawMatrix().Data {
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

// The second output channel of a SIMO integrator with no state coupling
// stays 0 beside the +Inf of the first.
func TestDCGainSIMOIntegratorBesideZeroChannel(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 2, []float64{0}, []float64{1}, []float64{1, 0}, []float64{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	g, err := sys.DCGain()
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(g.At(0, 0), 1) || g.At(1, 0) != 0 {
		t.Errorf("DCGain = [%v %v], want [+Inf 0]", g.At(0, 0), g.At(1, 0))
	}
}
