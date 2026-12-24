package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestLqiSingularDescriptor(t *testing.T) {
	for _, dt := range []float64{0, 0.1} {
		sys := obsTestPlant(t, dt, true)
		E := mat.DenseCopyOf(sys.E)
		for j := range 3 {
			E.Set(2, j, 0)
		}
		singular, err := NewDescriptor(sys.A, sys.B, sys.C, sys.D, E, dt)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Lqi(singular, eyeDense(5), eyeDense(2), nil); !errors.Is(err, ErrDescriptorSingular) {
			t.Errorf("dt=%v singular E: err = %v, want ErrDescriptorSingular", dt, err)
		}
	}
}
