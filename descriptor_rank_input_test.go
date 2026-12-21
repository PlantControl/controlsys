package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func subnormalDescriptorInput(t *testing.T, dt float64) *System {
	t.Helper()
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-0x1p-90, 0x1p40, 0, -0x1p-10}),
		mat.NewDense(2, 1, []float64{0x1p-1074, 0}),
		mat.NewDense(1, 2, []float64{0x1p1004, 0}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{0x1p-70, 0, 0, 0x1p10}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestDescriptorBalancedSubnormalInput(t *testing.T) {
	for _, dt := range []float64{0, 0.25} {
		sys := subnormalDescriptorInput(t, dt)
		sys.B = mat.NewDense(2, 2, []float64{0x1p-1074, math.MaxFloat64, 0, math.MaxFloat64}).Slice(0, 2, 0, 1).(*mat.Dense)
		ex, err := sys.ToExplicit()
		if err != nil || ex == nil {
			t.Fatalf("dt=%g: ToExplicit: %v", dt, err)
		}
		wantA := mat.NewDense(2, 2, []float64{-0x1p-20, 0x1p110, 0, -0x1p-20})
		wantB := mat.NewDense(2, 1, []float64{0x1p-1004, 0})
		if ex.E != nil || !mat.Equal(ex.A, wantA) || !mat.Equal(ex.B, wantB) || !mat.Equal(ex.C, sys.C) || ex.Dt != dt {
			t.Fatalf("dt=%g: fold A=%v B=%v C=%v", dt, mat.Formatted(ex.A), mat.Formatted(ex.B), mat.Formatted(ex.C))
		}
		if sys.B.At(0, 0) != 0x1p-1074 || sys.C.At(0, 0) != 0x1p1004 {
			t.Fatal("changed caller's maps")
		}
	}
}

func TestDescriptorBalancedSubnormalResponse(t *testing.T) {
	for _, c := range []float64{0x1p1004, 0x1p930} {
		sys := subnormalDescriptorInput(t, 0)
		sys.C.Set(0, 0, c)
		gain := c * 0x1p-1004
		step, err := Step(sys, 1)
		if step == nil || valueErr(err) != nil {
			t.Fatalf("Step: %v", err)
		}
		impulse, err := Impulse(sys, 1)
		if impulse == nil || valueErr(err) != nil {
			t.Fatalf("Impulse: %v", err)
		}
		if got, want := step.Y.At(0, len(step.T)-1), -gain*math.Expm1(-0x1p-20)*0x1p20; !(math.Abs(got/want-1) < 1e-10) {
			t.Fatalf("Step(1): got %g, want %g", got, want)
		}
		if got := impulse.Y.At(0, 0); got != gain {
			t.Fatalf("Impulse(0): got %g, want %g", got, gain)
		}
	}
}

func TestDescriptorBalancedSubnormalInternalInput(t *testing.T) {
	sys := subnormalDescriptorInput(t, 0)
	sys.B = mat.NewDense(2, 1, []float64{0, 0x1p10})
	sys.LFT = &LFTDelay{
		Tau: []float64{0.5},
		B2:  mat.NewDense(2, 1, []float64{3 * 0x1p-1074, 0}),
		C2:  mat.NewDense(1, 2, []float64{0x1p1004, 1}),
		D12: mat.NewDense(1, 1, []float64{1}),
		D21: mat.NewDense(1, 1, []float64{1}),
		D22: mat.NewDense(1, 1, nil),
	}
	ex, err := sys.ToExplicit()
	if err != nil || ex == nil || ex.LFT == nil {
		t.Fatalf("ToExplicit: %v", err)
	}
	if !mat.Equal(ex.B, mat.NewDense(2, 1, []float64{0, 1})) || !mat.Equal(ex.C, sys.C) ||
		!mat.Equal(ex.LFT.B2, mat.NewDense(2, 1, []float64{3 * 0x1p-1004, 0})) || !mat.Equal(ex.LFT.C2, sys.LFT.C2) {
		t.Fatalf("B=%v, B2=%v, C2=%v", mat.Formatted(ex.B), mat.Formatted(ex.LFT.B2), mat.Formatted(ex.LFT.C2))
	}
	if ex.LFT.Tau[0] != 0.5 || !mat.Equal(ex.LFT.D12, sys.LFT.D12) || !mat.Equal(ex.LFT.D21, sys.LFT.D21) {
		t.Fatal("changed delay or direct paths")
	}
}

func TestDescriptorBalancedInputSpansSolveRange(t *testing.T) {
	sys := subnormalDescriptorInput(t, 0)
	sys.B.Set(1, 0, 0x1p983)
	ex, err := sys.ToExplicit()
	if ex == nil || !errors.Is(err, ErrAccuracyUnverified) || ex.B.At(1, 0) != 0x1p973 {
		t.Fatalf("wide input: %v, %v", ex, err)
	}
	if pencilInputSolveOK(sys.E, mat.NewDense(2, 1, []float64{0, 0x1p973}), sys.B) {
		t.Fatal("zeroed first row passed the residual check")
	}
}

func TestDescriptorBalancedInputCancellationWarning(t *testing.T) {
	const k = 0x1p-80
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-0.1875 * k, 0.75 * k, -0.25, -2}),
		mat.NewDense(2, 1, []float64{0x1p930, math.SmallestNonzeroFloat64}),
		mat.NewDense(1, 2, []float64{0.25, 1}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{0.1875 * k, -0.375 * k, 0.25, 1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	// C is the second row of E. The exact C·(E⁻¹B) is the smallest
	// subnormal, even though the two terms of the dot product round to opposites.
	ex, err := sys.ToExplicit()
	if ex == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("wide input: %v, %v", ex, err)
	}
	if err := ex.Validate(); err != nil {
		t.Fatal(err)
	}
	const want = 0x1p1015 / 9
	if ex.E != nil || !mat.Equal(ex.C, sys.C) || math.Abs(ex.B.At(0, 0)/want-1) > 4*eps() ||
		math.Abs(ex.B.At(1, 0)/(-want/4)-1) > 4*eps() {
		t.Fatalf("fold: %+v", ex)
	}
}

func TestDescriptorRecoveredUnstableHorizon(t *testing.T) {
	sys := gradedRankModel(t, 2, 0)
	if got := autoHorizon(sys, 0); !(math.Abs(got-3.5) <= 1e-13) {
		t.Fatalf("horizon: got %g, want seven time constants of the growing pole", got)
	}
	if got := autoHorizon(sys, 1.5); got != 1.5 {
		t.Fatalf("supplied horizon: got %g, want 1.5", got)
	}
}
