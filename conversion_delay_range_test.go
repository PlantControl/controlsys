package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func conversionDelayRangeModel(t *testing.T, dt, tau float64) *System {
	t.Helper()
	h, err := NewGain(mat.NewDense(2, 2, []float64{1, 1, 1, 0}), dt)
	if err != nil {
		t.Fatal(err)
	}
	sys, err := SetDelayModel(h, []float64{tau})
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestD2CDelayRange(t *testing.T) {
	const huge = 0x1p1023
	gain, err := NewGain(mat.NewDense(1, 1, []float64{1}), 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"InputDelay", "OutputDelay", "Delay", "Tau"} {
		sys := gain.Copy()
		switch field {
		case "InputDelay":
			sys.InputDelay = []float64{huge}
		case "OutputDelay":
			sys.OutputDelay = []float64{huge}
		case "Delay":
			sys.Delay = mat.NewDense(1, 1, []float64{huge})
		case "Tau":
			sys = conversionDelayRangeModel(t, 2, huge)
		}
		for _, method := range []C2DMethod{"", C2DMethodFOH, C2DMethodTustin} {
			out, err := sys.D2C(D2COptions{Method: method})
			if out != nil || !errors.Is(err, ErrOverflow) {
				t.Errorf("%s %q: got %v, %v, want nil and ErrOverflow", field, method, out, err)
			}
		}
	}
	sys := conversionDelayRangeModel(t, 2, math.MaxFloat64/2)
	sys.InputDelay, sys.OutputDelay = []float64{2}, []float64{3}
	sys.Delay = mat.NewDense(1, 1, []float64{4})
	out, err := sys.D2C(D2COptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(out.InputDelay) != 1 || out.InputDelay[0] != 4 || len(out.OutputDelay) != 1 || out.OutputDelay[0] != 6 ||
		out.Delay == nil || out.Delay.At(0, 0) != 8 || out.LFT == nil || len(out.LFT.Tau) != 1 || out.LFT.Tau[0] != math.MaxFloat64 {
		t.Errorf("D2C lost representable delays: %+v", out)
	}
}

func TestC2DTustinDelayRange(t *testing.T) {
	opts := C2DOptions{Method: C2DMethodTustin}
	sys := conversionDelayRangeModel(t, 0, 0x1p1023)
	out, err := sys.C2D(0.5, opts)
	if out != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("overflowing internal delay: got %v, %v, want nil and ErrOverflow", out, err)
	}
	for _, tau := range []float64{1.5, math.MaxFloat64 / 2} {
		sys := conversionDelayRangeModel(t, 0, tau)
		out, err := sys.C2D(0.5, opts)
		if err != nil || out == nil || out.LFT == nil || len(out.LFT.Tau) != 1 || out.LFT.Tau[0] != 2*tau {
			t.Errorf("Tustin delay %g: got %v, %v", tau, out, err)
		}
	}
}
