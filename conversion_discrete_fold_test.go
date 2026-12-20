package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestD2CDescriptorFoldBoundary(t *testing.T) {
	const dt = 0.125
	c, d := mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, []float64{16})
	for _, k := range []float64{1, 9999, 1e4, 1e5, 0x1p40} {
		sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{0.5, 0.125, 0, k / 4}), mat.NewDense(2, 1, []float64{1, k / 2}), c, d, mat.NewDense(2, 2, []float64{1, 0, 0, k}), dt)
		if err != nil {
			t.Fatal(err)
		}
		ref, _, err := sys.explicitForm("reference")
		if err != nil {
			t.Fatal(err)
		}
		check := func(op string, got, want *System, gotErr, wantErr error) {
			t.Helper()
			if wantErr != nil || want == nil {
				t.Fatalf("%s: explicit conversion: %v", op, wantErr)
			}
			warn := k >= 1e4
			if got == nil || warn && !errors.Is(gotErr, ErrAccuracyUnverified) || !warn && gotErr != nil {
				t.Errorf("%s: cond(E)=%g: model %t, err %v, want warning %t", op, k, got != nil, gotErr, warn)
				return
			}
			assertSystemMatricesClose(t, op, want, got)
		}
		for _, method := range []C2DMethod{C2DMethodZOH, C2DMethodTustin, C2DMethodFOH, C2DMethodMatched} {
			opt := D2COptions{Method: method}
			want, werr := ref.D2C(opt)
			got, gerr := sys.D2C(opt)
			check("D2C/"+string(method), got, want, gerr, werr)
			if method == C2DMethodMatched {
				continue
			}
			want, wmap, werr := ref.D2CMap(opt)
			got, gmap, gerr := sys.D2CMap(opt)
			check("D2CMap/"+string(method), got, want, gerr, werr)
			if gmap == nil || !mat.Equal(gmap, wmap) {
				t.Errorf("D2CMap/%s: lost state map at cond(E)=%g", method, k)
			}
			if method == C2DMethodFOH {
				continue
			}
			want, werr = ref.D2D(dt/2, D2DOptions{Method: method})
			got, gerr = sys.D2D(dt/2, D2DOptions{Method: method})
			check("D2D/"+string(method), got, want, gerr, werr)
		}
		for _, rate := range []float64{dt, math.Nextafter(dt, 1)} {
			got, err := sys.D2D(rate, D2DOptions{})
			if err != nil || got == nil || got == sys || got.Dt != dt || !mat.Equal(got.A, sys.A) {
				t.Errorf("same-rate copy at cond(E)=%g: %v", k, err)
			}
		}
		if out, err := sys.D2D(dt/2, D2DOptions{Method: C2DMethodFOH}); out != nil || !errors.Is(err, ErrInvalidConversionOptions) {
			t.Errorf("unsupported resampling: result %t, error %v", out != nil, err)
		}
		if out, g, err := sys.D2CMap(D2COptions{Method: C2DMethodMatched}); out != nil || g != nil || !errors.Is(err, ErrOptionUnsupported) {
			t.Errorf("unsupported state map: model %t, map %t, error %v", out != nil, g != nil, err)
		}
	}
}

func TestD2CDescriptorFoldReduction(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{0.5, 1, 0, -1}), mat.NewDense(2, 1, []float64{1, 0}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1, 0, 0, 0}), 0.125)
	if err != nil {
		t.Fatal(err)
	}
	if out, err := sys.D2C(D2COptions{}); err != nil || out == nil || out.n() != 1 {
		t.Errorf("proper reduction: got %v", err)
	}
	if out, err := sys.D2D(0.25, D2DOptions{}); err != nil || out == nil || out.n() != 1 {
		t.Errorf("reduced resampling: got %v", err)
	}
	if out, g, err := sys.D2CMap(D2COptions{}); out != nil || g != nil || !errors.Is(err, ErrDescriptorInitialState) {
		t.Errorf("algebraic state map: got %v", err)
	}
}
