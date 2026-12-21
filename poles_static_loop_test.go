package controlsys

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStaticInternalDelayPoles(t *testing.T) {
	const n = exactDetMaxOrder + 1
	cycle := mat.NewDense(n, n, nil)
	for i := range n {
		cycle.Set(i, (i+1)%n, 1)
	}
	for i, v := range []float64{0x1p600, 0x1p600, 0x1p-600, 0x1p-600} {
		cycle.Set(i, i+1, v)
	}
	open := mat.DenseCopyOf(cycle)
	open.Set(n-1, 0, 0.5)
	mixed := mat.NewDense(n, n, nil)
	for i := range n {
		mixed.Set(i, (i+1)%n, 1)
	}
	mixed.Set(0, 2, 0x1p-60)
	prime := mat.DenseCopyOf(mixed)
	prime.Set(0, 2, -modPPrime*0x1p-100)
	split := mat.DenseCopyOf(mixed)
	split.Set(0, 1, 0.5)
	split.Set(0, 2, 0.5)

	for _, tc := range []struct {
		name     string
		d22      *mat.Dense
		singular bool
	}{
		{"unit", mat.NewDense(1, 1, []float64{1}), true},
		{"regular", mat.NewDense(1, 1, []float64{0.5}), false},
		{"coupled", mat.NewDense(2, 2, []float64{0, 2, 0.5, 0}), true},
		{"triangular", mat.NewDense(2, 2, []float64{0, 0x1p80, 0, 0}), false},
		{"rounded shift", mat.NewDense(2, 2, []float64{0x1p-60, 2, 0.5, 0}), false},
		{"unit cycle", cycle, true},
		{"regular cycle", open, false},
		{"cycle with chord", mixed, false},
		{"chord divisible by first prime", prime, false},
		{"two paths", split, true},
	} {
		for _, dt := range []float64{0, 0.25} {
			t.Run(fmt.Sprintf("%s/dt=%g", tc.name, dt), func(t *testing.T) {
				sys, err := NewGain(mat.NewDense(1, 1, nil), dt)
				if err != nil {
					t.Fatal(err)
				}
				k, _ := tc.d22.Dims()
				tau := make([]float64, k)
				for i := range tau {
					tau[i] = 1
				}
				if err := sys.SetInternalDelay(tau, nil, nil, mat.NewDense(1, k, tau), mat.NewDense(k, 1, tau), tc.d22); err != nil {
					t.Fatal(err)
				}
				p, pe := sys.Poles()
				d, de := sys.PolesDetail()
				f, fe := Damp(sys)
				if !tc.singular {
					if pe != nil || de != nil || fe != nil || len(p)+len(d)+len(f) != 0 || d == nil || f == nil {
						t.Fatalf("Poles (%v, %v), PolesDetail (%v, %v), Damp (%v, %v)", p, pe, d, de, f, fe)
					}
					return
				}
				if p != nil || d != nil || f != nil {
					t.Errorf("singular loop returned %v, %v, %v", p, d, f)
				}
				_, ze := sys.ZeroDelayApprox()
				for op, err := range map[string]error{"ZeroDelayApprox": ze, "Poles": pe, "PolesDetail": de, "Damp": fe} {
					var loop *AlgebraicLoopError
					if !errors.Is(err, ErrAlgebraicLoop) || !errors.As(err, &loop) || op != "ZeroDelayApprox" && !math.IsInf(loop.Condition, 1) {
						t.Errorf("%s: %v, want singular loop with infinite condition", op, err)
					}
				}
			})
		}
	}
}
