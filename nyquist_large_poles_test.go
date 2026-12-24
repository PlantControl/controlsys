package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func nyquistLargePolePair(t *testing.T, c1, c2 float64) *System {
	t.Helper()
	const h = 1.5e308
	sys, err := New(mat.NewDense(2, 2, []float64{h, -h, h, h}), mat.NewDense(2, 1, []float64{h, 0}), mat.NewDense(1, 2, []float64{c1, c2}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestNyquistDelayedDescriptorTransportGain(t *testing.T) {
	for _, input := range []bool{true, false} {
		base := nyquistDelayedPower(t, 1, .5, 0, 0, 0, 1)
		if !input {
			base.InputDelay = nil
			base.OutputDelay = []float64{1}
		}
		lft := nyquistDelayForms(t, base)[1]
		for _, gain := range []float64{2, -.125, 0x1p-600} {
			if input {
				lft.LFT.D21.Set(0, 0, gain)
			} else {
				lft.LFT.D12.Set(0, 0, gain)
			}
			if r, err := lft.Nyquist([]float64{.25}, 0); r != nil || !errors.Is(err, ErrDelayUnsupported) {
				t.Fatalf("input=%t, gain=%g: got %v, %v", input, gain, r, err)
			}
		}
	}
}
