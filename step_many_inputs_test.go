package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// manyInputModel is a discrete model of lag and delay-chain sections, each
// driven by one input and read by one output. coupling fills the rest of A.
func manyInputModel(tb testing.TB, sections, length, inputs, outputs int, coupling float64) *System {
	tb.Helper()
	n := sections * length
	a, b := mat.NewDense(n, n, nil), mat.NewDense(n, inputs, nil)
	c, d := mat.NewDense(outputs, n, nil), mat.NewDense(outputs, inputs, nil)
	if coupling != 0 {
		for i := range n {
			for j := range n {
				a.Set(i, j, coupling*math.Sin(float64(3*i+7*j+1))/float64(n))
			}
		}
	}
	for s := range sections {
		first := s * length
		a.Set(first, first, 0.9-0.5*float64(s)/float64(sections))
		for i := first + 1; i < first+length; i++ {
			a.Set(i, i-1, 1)
		}
		b.Set(first, s%inputs, 1+float64(s))
		c.Set((s/inputs)%outputs, first+length-1, 2-float64(s)/float64(sections))
	}
	d.Set(outputs-1, 0, 0.25)
	sys, err := New(a, b, c, d, 1)
	if err != nil {
		tb.Fatal(err)
	}
	return sys
}

func TestManyInputResponseMatchesSimulate(t *testing.T) {
	const steps = 60
	for _, tc := range []struct {
		name     string
		coupling float64
	}{{"sparse", 0}, {"dense", 0.3}} {
		sys := manyInputModel(t, 12, 5, 4, 3, tc.coupling)
		_, m, p := sys.Dims()
		for _, kind := range []standardInputResponse{stepResponse, impulseResponse} {
			respond := Step
			if kind == impulseResponse {
				respond = Impulse
			}
			got, err := respond(sys, steps-1)
			if err != nil {
				t.Fatal(err)
			}
			peak := 0.0
			for j := range m {
				u := mat.NewDense(m, steps, nil)
				kind.fill(u.RawRowView(j))
				want, err := sys.Simulate(u, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				for i := range p {
					for k := range steps {
						g, w := got.Y.At(j*p+i, k), want.Y.At(i, k)
						peak = max(peak, math.Abs(w))
						if math.Abs(g-w) > 1e-12*(1+math.Abs(w)) {
							t.Fatalf("%s kind %v: y[%d,%d](%d) = %g, want %g", tc.name, kind, i, j, k, g, w)
						}
					}
				}
			}
			if peak < 1 {
				t.Fatalf("%s kind %v: responses are all below 1", tc.name, kind)
			}
		}
	}
}

func BenchmarkStepManyInputs(b *testing.B) {
	for _, tc := range []struct {
		name                              string
		sections, length, inputs, outputs int
		coupling                          float64
	}{
		{"DelayChains_N1200", 150, 8, 18, 36, 0},
		{"Dense_N200", 40, 5, 4, 4, 0.3},
		{"Dense_N20", 4, 5, 2, 2, 0.3},
	} {
		b.Run(tc.name, func(b *testing.B) {
			sys := manyInputModel(b, tc.sections, tc.length, tc.inputs, tc.outputs, tc.coupling)
			for b.Loop() {
				if _, err := Step(sys, 120); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
