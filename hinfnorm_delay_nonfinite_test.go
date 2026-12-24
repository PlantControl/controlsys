package controlsys

import (
	"errors"
	"math"
	"testing"
	"time"

	"plantcontrol.org/v1/gonum/mat"
)

// OAIXFO: the delay peak search and the delay Nyquist test hung on
// non-finite internal-delay data reached past the public entry checks.

const delayNonFiniteLimit = 10 * time.Second

func delayNonFiniteModel(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(2, 2, []float64{-1, 2, -.5, -3}), mat.NewDense(2, 1, []float64{1, .5}),
		mat.NewDense(1, 2, []float64{1, .3}), mat.NewDense(1, 1, []float64{.1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{.3}, mat.NewDense(2, 1, []float64{.2, .1}), mat.NewDense(1, 2, []float64{.5, -.4}),
		mat.NewDense(1, 1, []float64{.3}), mat.NewDense(1, 1, []float64{.7}), mat.NewDense(1, 1, []float64{.2})); err != nil {
		t.Fatal(err)
	}
	return sys
}

func delayNonFiniteBlock(sys *System, name string) *mat.Dense {
	switch name {
	case "A":
		return sys.A
	case "B":
		return sys.B
	case "C":
		return sys.C
	case "D":
		return sys.D
	case "B2":
		return sys.LFT.B2
	case "C2":
		return sys.LFT.C2
	case "D12":
		return sys.LFT.D12
	case "D21":
		return sys.LFT.D21
	}
	return sys.LFT.D22
}

func TestHinfNormDelayedNonFiniteModel(t *testing.T) {
	entries := map[string]func(*System) error{
		"hinfNormDelayed": func(s *System) error { _, _, err := hinfNormDelayed(s); return err },
		"linfNormDelayed": func(s *System) error { _, _, err := linfNormDelayed(s); return err },
		"internalDelayStable": func(s *System) error {
			_, err := internalDelayStable(s)
			return err
		},
	}
	for _, blk := range []string{"A", "B", "C", "D", "B2", "C2", "D12", "D21", "D22"} {
		for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			for name, f := range entries {
				sys := delayNonFiniteModel(t)
				delayNonFiniteBlock(sys, blk).Set(0, 0, v)
				var err error
				finishesWithin(t, delayNonFiniteLimit, func() { err = f(sys) })
				if !errors.Is(err, ErrInvalidArgument) {
					t.Errorf("%s with %s[0,0]=%g: err = %v, want ErrInvalidArgument", name, blk, v, err)
				}
			}
		}
	}
}

func TestHinfNormDelayedNonFiniteStaticModel(t *testing.T) {
	for _, v := range []float64{math.NaN(), math.Inf(1)} {
		sys, err := NewGain(mat.NewDense(1, 1, []float64{.1}), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInternalDelay([]float64{.3}, nil, nil, mat.NewDense(1, 1, []float64{.3}),
			mat.NewDense(1, 1, []float64{.7}), mat.NewDense(1, 1, []float64{.5})); err != nil {
			t.Fatal(err)
		}
		sys.LFT.D22.Set(0, 0, v)
		var errH, errS error
		finishesWithin(t, delayNonFiniteLimit, func() {
			_, _, errH = hinfNormDelayed(sys)
			_, errS = internalDelayStable(sys)
		})
		if !errors.Is(errH, ErrInvalidArgument) || !errors.Is(errS, ErrInvalidArgument) {
			t.Errorf("D22=%g: hinfNormDelayed err = %v, internalDelayStable err = %v, want ErrInvalidArgument", v, errH, errS)
		}
	}
}

func TestHinfNormDelayedFiniteUnchanged(t *testing.T) {
	sys := delayNonFiniteModel(t)
	norm, w, err := hinfNormDelayed(sys)
	if err != nil {
		t.Fatalf("hinfNormDelayed: %v", err)
	}
	const want = 1.9571428571428573
	if math.Abs(norm-want) > 1e-12*want || w != 0 {
		t.Errorf("hinfNormDelayed = %.17g at ω=%g, want %.17g at 0", norm, w, want)
	}
	linf, _, err := linfNormDelayed(sys)
	if err != nil || math.Abs(linf-want) > 1e-12*want {
		t.Errorf("linfNormDelayed = %.17g, %v, want %.17g", linf, err, want)
	}
	if ok, err := internalDelayStable(sys); err != nil || !ok {
		t.Errorf("internalDelayStable = %v, %v, want true", ok, err)
	}
}
