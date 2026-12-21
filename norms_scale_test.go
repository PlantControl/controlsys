package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestNormCommonScaleLoss(t *testing.T) {
	a := []float64{-1, 0, 0, -1}
	b := []float64{0x1p-800, 0, 0, 0x1p900}
	c := []float64{0x1p800, 0}
	const h = 1 / math.Sqrt2
	for _, tc := range []struct {
		name                string
		a, b, c, d          []float64
		dt, peak, omega, h2 float64
	}{
		{"hidden input", a, b, c, nil, 0, 1, 0, h},
		{"hidden output", a, c, b, nil, 0, 1, 0, h},
		// The extra path has gain 2⁻¹⁸⁷⁴. Preserve the unit path in both orientations.
		{"tiny second output", a, b, []float64{0x1p800, 0, math.SmallestNonzeroFloat64, 0}, nil, 0, 1, 0, h},
		{"tiny second input", a, []float64{0x1p800, math.SmallestNonzeroFloat64, 0, 0}, b, nil, 0, 1, 0, h},
		{"folded input", a, []float64{0x1p-817, 0, 0, 0x1p816}, []float64{0x1p817, 0}, nil, 0, 1, 0, h},
		{"both live", a, b, []float64{0x1p800, 0x1p-900}, nil, 0, math.Sqrt2, 0, 1},
		{"rounded input", a, []float64{0x1.8p-800, 0, 0, 0x1p273}, c, nil, 0, 1.5, 0, 1.5 * h},
		{"smallest scaled input", a, []float64{0x1p-800, 0, 0, 0x1p273}, c, nil, 0, 1, 0, h},
		// G(s) = [1/(s+1)², 0]. Neither live state touches both B and C.
		{"indirect", []float64{-1, 1, 0, 0, -1, 0, 0, 0, -1},
			[]float64{0, 0, 0x1p-800, 0, 0, 0x1p900}, []float64{0x1p800, 0, 0}, nil, 0, 1, 0, .5},
		// G(z) = [1/(z+1/2) - 1/2, 0] peaks at z=-1.
		{"Nyquist", []float64{-.5, 0, 0, .25}, b, c, []float64{-.5, 0}, .5, 2.5, 2 * math.Pi, math.Sqrt(19.0 / 12)},
		{"infinite frequency", a, b, []float64{-0x1p800, 0}, []float64{1, 0}, 0, 1, math.Inf(1), math.Inf(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := int(math.Sqrt(float64(len(tc.a))))
			sys, err := NewFromSlices(n, len(tc.b)/n, len(tc.c)/n, tc.a, tc.b, tc.c, tc.d, tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			before := sys.Copy()
			peak, w, err := HinfNorm(sys)
			if err != nil || !(math.Abs(peak/tc.peak-1) <= 1e-10) || w != tc.omega {
				t.Errorf("HinfNorm = %g at %g, %v, want %g at %g", peak, w, err, tc.peak, tc.omega)
			}
			if got, err := Norm(sys, math.Inf(1)); err != nil || got != peak {
				t.Errorf("Norm(Inf) = %g, %v, want %g", got, err, peak)
			}
			h2, err := H2Norm(sys)
			if err != nil || h2 != tc.h2 && !(math.Abs(h2/tc.h2-1) <= 1e-12) {
				t.Errorf("H2Norm = %g, %v, want %g", h2, err, tc.h2)
			}
			if got, err := Norm(sys, NormH2); err != nil || got != h2 {
				t.Errorf("Norm(2) = %g, %v, want %g", got, err, h2)
			}
			if !sameModel(sys, before) {
				t.Fatal("norm evaluation mutated the model")
			}
		})
	}
}

func TestNormCommonScaleHiddenUnstable(t *testing.T) {
	for _, tc := range []struct{ dt, pole, hidden, linf float64 }{
		{0, -1, 1, 1}, {.5, -.5, 2, 2}, {0, -1, 0, math.Inf(1)}, {.5, -.5, 1, math.Inf(1)},
	} {
		sys, err := NewFromSlices(2, 2, 1, []float64{tc.pole, 0, 0, tc.hidden}, []float64{0x1p-800, 0, 0, 0x1p900}, []float64{0x1p800, 0}, nil, tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		if g, w, err := HinfNorm(sys); err != nil || !math.IsInf(g, 1) || !math.IsInf(w, 1) {
			t.Errorf("hidden pole %g: HinfNorm = %g at %g, %v", tc.hidden, g, w, err)
		}
		if g, err := H2Norm(sys); !errors.Is(err, ErrUnstable) {
			t.Errorf("hidden pole %g: H2Norm = %g, %v", tc.hidden, g, err)
		}
		if g, err := Norm(sys, math.Inf(1)); err != nil || g != tc.linf && !(math.Abs(g/tc.linf-1) <= 1e-10) {
			t.Errorf("hidden pole %g: Norm(Inf) = %g, %v, want %g", tc.hidden, g, err, tc.linf)
		}
	}
}

func TestNormCommonScaleLossless(t *testing.T) {
	sys, err := NewFromSlices(2, 2, 1, []float64{-1, 0, 0, -1}, []float64{0x1p600, 0, 0, 0x1p610}, []float64{0x1p-600, 0}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, exponents := range []func(*System) (int, int){gramianIOExponents, peakIOExponents} {
		if got, _, _ := normIOBasis(sys, exponents); got != sys {
			t.Fatal("lossless scaling changed state coordinates")
		}
	}
}
