package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorScaledDormantDrive(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.C.Set(0, 0, 0x1p600)
	s.D.Set(0, 0, 0x1p1023)
	x := mat.NewVecDense(1, []float64{0x1p-990})
	for name, run := range map[string]func() (*TimeResponse, error){
		"Initial": func() (*TimeResponse, error) { return Initial(s, x, .25) },
		"Lsim":    func() (*TimeResponse, error) { return Lsim(s, mat.NewDense(2, 1, nil), []float64{0, .25}, x) },
	} {
		s.E.Set(0, 0, 1024)
		s.D.Set(0, 0, 0x1p1023)
		r, err := run()
		if err != nil || r == nil || !slices.Equal(r.Y.RawRowView(0), []float64{0x1p-390, -0x1p-390}) {
			t.Fatalf("%s: %v, %v", name, r, err)
		}
		s.D.Set(0, 0, math.Inf(1))
		if r, err := run(); r != nil || !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("%s nonfinite D: %v, %v", name, r, err)
		}
		s.D.Set(0, 0, 0)
		s.E.Set(0, 0, 0)
		if r, err := run(); r != nil || !errors.Is(err, ErrDescriptorInitialState) {
			t.Fatalf("%s singular E: %v, %v", name, r, err)
		}
	}
}
