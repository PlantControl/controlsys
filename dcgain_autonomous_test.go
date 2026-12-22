package controlsys

import (
	"math"
	"plantcontrol.org/v1/gonum/mat"
	"testing"
)

func TestDCGainAutonomousDelayLoop(t *testing.T) {
	for _, dt := range []float64{0, .05} {
		a, b, tau := -2., 3., .3
		if dt != 0 {
			a, b, tau = .5, .75, 2
		}
		s, err := NewFromSlices(1, 1, 1, []float64{a}, []float64{b}, []float64{2}, []float64{1}, dt)
		if err != nil {
			t.Fatal(err)
		}
		for _, test := range []struct {
			name                  string
			b2, c2, d12, d21, d22 []float64
			want                  float64
		}{
			{"unforced", []float64{2}, []float64{0}, []float64{1}, []float64{0}, []float64{1}, 4},
			{"unobserved", []float64{0}, []float64{1}, []float64{0}, []float64{2}, []float64{1}, 4},
			// The middle channel is driven and observed. At DC it adds
			// 1/(1-0.5). Its two neighbors each have unit feedback.
			{"partial", []float64{2, 0, 0}, []float64{0, 0, 1}, []float64{1, 1, 0}, []float64{0, 1, 2},
				[]float64{1, 0, 0, 1, .5, 0, 0, 1, 1}, 6},
		} {
			block := func(v []float64) *mat.Dense { return mat.NewDense(1, len(v), v) }
			col := func(v []float64) *mat.Dense { return mat.NewDense(len(v), 1, v) }
			n := len(test.b2)
			delays := make([]float64, n)
			for j := range delays {
				delays[j] = tau * float64(j+1)
			}
			err := s.SetInternalDelay(delays, block(test.b2), col(test.c2), block(test.d12), col(test.d21), mat.NewDense(n, n, test.d22))
			if err != nil {
				t.Fatal(err)
			}
			g, err := s.DCGain()
			if err != nil || g == nil || g.At(0, 0) != test.want {
				t.Errorf("%s dt=%g gain %v, %v, want %g", test.name, dt, g, err, test.want)
			}
			f, err := s.FreqResponse([]float64{0})
			if err != nil || f == nil || f.At(0, 0, 0) != complex(test.want, 0) {
				t.Errorf("%s dt=%g response %v, %v, want %g", test.name, dt, f, err, test.want)
			}
			if s.internalDelayCount() != n || s.LFT.D22.At(0, 0) != 1 {
				t.Fatal("modified delay loop")
			}
		}
	}
}

func TestDCGainActiveDelayPoleRetained(t *testing.T) {
	s, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	m := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	if err = s.SetInternalDelay([]float64{.2}, m(0), m(0), m(1), m(0x1p-200), m(1)); err != nil {
		t.Fatal(err)
	}
	if g, e := s.DCGain(); e == nil && (g == nil || !math.IsInf(g.At(0, 0), 1)) {
		t.Fatalf("active delay pole gave %v with nil error", g)
	}
}

func TestDCGainRemovableDelayPole(t *testing.T) {
	for _, dt := range []float64{0, .125} {
		pole, tau := -1., .5
		if dt != 0 {
			pole, tau = .5, 4
		}
		m := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
		s, err := New(m(pole), m(1), m(0), m(1), dt)
		if err != nil {
			t.Fatal(err)
		}
		scale := -pole
		if dt != 0 {
			scale = 1 - pole
		}
		// Writing h = s or z-1, the drive h/(h+scale) cancels
		// the zero of exp(tau*s)-1 or z^tau-1 at DC.
		if err = s.SetInternalDelay([]float64{tau}, m(0), m(-scale), m(1), m(1), m(1)); err != nil {
			t.Fatal(err)
		}
		want := 1 + 1/(scale*tau)
		g, err := s.DCGain()
		if err != nil || g == nil || g.At(0, 0) != want {
			t.Errorf("dt=%g gain %v, %v, want %g", dt, g, err, want)
		}
		r, err := s.FreqResponse([]float64{0})
		if err != nil || r == nil || r.At(0, 0, 0) != complex(want, 0) {
			t.Errorf("dt=%g response %v, %v, want %g", dt, r, err, want)
		}
	}
}

func TestDCGainDescriptorDelayDrive(t *testing.T) {
	// sE-A drives the loop through E[0,1]. The transfer from u
	// to x[0] is s/(s+1)^2 and the loop contributes 1/(exp(4s)-1).
	m := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}),
		mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, nil), m(0), mat.NewDense(2, 2, []float64{1, -1, 0, 1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = s.SetInternalDelay([]float64{4}, mat.NewDense(2, 1, nil), mat.NewDense(1, 2, []float64{1, 0}), m(1), m(0), m(1)); err != nil {
		t.Fatal(err)
	}
	g, err := s.DCGain()
	if err != nil || g == nil || g.At(0, 0) != .25 {
		t.Fatalf("gain %v, %v, want .25", g, err)
	}
}
