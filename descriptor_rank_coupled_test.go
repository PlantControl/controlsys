package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorRecoveredCoupledInput(t *testing.T) {
	// The balanced right-hand side is normal. The off-diagonal
	// product in the first row of the solve rounds to zero.
	b := mat.NewDense(2, 1, []float64{0, 0x1p-540})
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-0x1p-90, 0x1p630, 0, -0x1p-10}), b,
		mat.NewDense(1, 2, []float64{0x1p1004, 0}), mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{0x1p-70, 0x1p-550, 0, 0x1p10}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if !descriptorERankDeficient(sys.E) || sys.recoveredPencil() == nil {
		t.Fatal("expected full rank only after balancing")
	}
	want := mat.NewDense(2, 1, []float64{-0x1p-1030, 0x1p-550})
	check := func(name string, internal bool) {
		t.Helper()
		got, err := sys.ToExplicit()
		if got == nil || valueErr(err) != nil || sys.LFT != nil && err != nil {
			t.Fatalf("%s: ToExplicit: %v, %v", name, got, err)
		}
		if err := got.Validate(); err != nil {
			t.Fatal(err)
		}
		if got.E != nil || !mat.Equal(got.C, sys.C) || got.internalDelayCount() != sys.internalDelayCount() {
			t.Fatalf("%s: unexpected realization: %+v", name, got)
		}
		x := got.B
		if internal {
			x = got.LFT.B2
		}
		if !mat.Equal(x, want) || got.C.At(0, 0)*x.At(0, 0) != -0x1p-26 {
			t.Errorf("%s: folded input %v, want %v", name, mat.Formatted(x), mat.Formatted(want))
		}
	}
	check("external", false)
	if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(2, 1, nil), mat.NewDense(1, 2, nil),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	check("disconnected", false)
	sys.B, sys.LFT.B2 = sys.LFT.B2, sys.B
	sys.LFT.D21.Set(0, 0, 1)
	check("internal", true)
}
