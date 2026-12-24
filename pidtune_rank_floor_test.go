package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The stored determinant divided by d² is 1 + 2⁻⁵²(s − s²). Dropping
// its quadratic term along the least singular pair leaves a finite pole
// near ±1.84e16. Swapping x and y changes its sign. Rounding the outer
// product before interpolation can change the sign again at small d.
func TestPidtuneRankFloorHiddenPole(t *testing.T) {
	cs, err := (&PID{Kp: 1}).System()
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range []float64{1, 0x1p-60, 0x1p-120} {
		for _, stable := range []bool{false, true} {
			x, y := .75, .25
			if stable {
				x, y = y, x
			}
			a := mat.NewDense(2, 2, []float64{d, d * (x + 1), d * (y - 1), d * (x*y + y - x)})
			e := mat.NewDense(2, 2, []float64{d, d * x, d * y, d * (x*y - 0x1p-52)})
			sys, err := NewDescriptor(a, mat.NewDense(2, 1, nil), mat.NewDense(1, 2, nil), mat.NewDense(1, 1, []float64{1}), e, 0)
			if err != nil {
				t.Fatal(err)
			}
			if got, ok := pidTuningExactStable(sys, cs); !ok || got != stable {
				t.Errorf("d=%g exact stability %v,%v, want %v,true", d, got, ok, stable)
			}
			if got := pidTuningPolesStable(nil, a, sys, cs); got != stable {
				t.Errorf("d=%g empty pole set gave stability %v, want %v", d, got, stable)
			}
			c, err := Pidtune(sys, PidtuneP, 1, nil)
			if stable {
				if err != nil || c == nil || c.Kp != 1 {
					t.Errorf("d=%g stable witness got %v, %v", d, c, err)
				}
			} else if c != nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("d=%g unstable witness got %v, %v", d, c, err)
			}
		}
	}
}
