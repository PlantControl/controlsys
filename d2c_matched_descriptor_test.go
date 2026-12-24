package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestD2CMatched_ImproperDescriptorFails(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{1, 0, 0, 0.5})
	e := mat.NewDense(2, 2, []float64{0, 1, 0, 0})
	desc, err := NewDescriptor(a, mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), e, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if proper, _ := desc.IsProper(); proper {
		t.Fatal("model expected improper")
	}
	if _, err := desc.D2C(D2COptions{Method: C2DMethodMatched}); err == nil {
		t.Fatal("improper descriptor: nil error")
	} else if !errors.Is(err, ErrDescriptorUnsupported) {
		t.Fatalf("err = %v, want ErrDescriptorUnsupported", err)
	}
}
