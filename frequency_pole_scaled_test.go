package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"plantcontrol.org/v1/gonum/mat"
	"testing"
)

func TestPoleLimitScaledChannel(t *testing.T) {
	for _, dt := range []float64{0, 0.125} {
		for _, descriptor := range []bool{false, true} {
			for _, k := range []int{0, -20, -40, -300, -900} {
				v := math.Ldexp(1, k)
				s, err := NewFromSlices(2, 3, 1, []float64{0, 1, -1, 0}, []float64{0, 0, 0, 1, v, 0}, []float64{1, 0}, []float64{0, 0, .25}, dt)
				if err != nil {
					t.Fatal(err)
				}
				if descriptor {
					s.E = mat.NewDense(2, 2, []float64{2, 0, 0, 2})
					s.A.Scale(2, s.A)
					s.B.Scale(2, s.B)
				}
				check := func(name string, got []complex128, err error) {
					if err != nil || len(got) != 3 || !cmplx.IsInf(got[0]) || !cmplx.IsInf(got[1]) || got[2] != .25 {
						t.Errorf("%s dt=%g descriptor=%v k=%d got %v, %v", name, dt, descriptor, k, got, err)
					}
				}
				for _, z := range []complex128{1i, -1i} {
					g, e := s.EvalFr(z)
					if len(g) != 1 {
						t.Fatalf("at %v: lost value %v", z, e)
					}
					check("EvalFr", g[0], e)
				}
				if dt == 0 {
					for _, f := range []func([]float64) (*FreqResponseMatrix, error){s.FreqResponse, s.FreqResponsePointwise} {
						g, e := f([]float64{1})
						if g == nil {
							t.Fatalf("lost sweep %v", e)
						}
						check("FreqResponse", g.Data, e)
					}
				}
			}
		}
	}
}

func TestPoleLimitRoundedDescriptor(t *testing.T) {
	sys, _ := poleOscLag2x2(t, .1)
	twin := poleDescriptorTwin(t, sys)
	// The product forming the lag block rounds. The stored pencil has
	// a tiny nonzero residue in the nominally decoupled channel.
	g, err := twin.EvalFr(1i)
	if len(g) != 2 || len(g[0]) != 2 || !cmplx.IsInf(g[0][0]) {
		t.Fatalf("oscillator at i: %v %v", g, err)
	}
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("tiny residue %v, %v", g[0][1], err)
	}
}
