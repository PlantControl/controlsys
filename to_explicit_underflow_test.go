package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func underflowDescriptor(t *testing.T, dt float64) *System {
	t.Helper()
	sys, err := NewDescriptor(mat.NewDense(1, 1, []float64{-0x1p10}),
		mat.NewDense(1, 1, []float64{0x1p-1074}), mat.NewDense(1, 1, []float64{0x1p1004}),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p10}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestToExplicitUnderflow(t *testing.T) {
	for _, dt := range []float64{0, 0.25} {
		sys := underflowDescriptor(t, dt)
		sys.StateName = []string{"position"}
		want, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}),
			mat.NewDense(1, 1, []float64{0x1p-80}), mat.NewDense(1, 1, nil), dt)
		if err != nil {
			t.Fatal(err)
		}
		got, err := sys.ToExplicit()
		if err != nil || got == nil || got.E != nil || got.Dt != dt || got.A.At(0, 0) != -1 {
			t.Fatalf("dt=%g: ToExplicit = %v, %v", dt, got, err)
		}
		if got.B.At(0, 0)*got.C.At(0, 0) != 0x1p-80 {
			t.Fatalf("dt=%g: B=%g C=%g", dt, got.B.At(0, 0), got.C.At(0, 0))
		}
		assertExplicitOverflowEvalFr(t, got, want, 1e-14)
		if got.StateName[0] != "position" || sys.B.At(0, 0) != math.SmallestNonzeroFloat64 || sys.C.At(0, 0) != 0x1p1004 {
			t.Fatal("lost state name or mutated input")
		}
	}
}

func TestToExplicitUnderflowInternalDelay(t *testing.T) {
	sys := underflowDescriptor(t, 0)
	sys.B.Set(0, 0, 0)
	sys.LFT = &LFTDelay{
		Tau: []float64{0.5},
		B2:  mat.NewDense(1, 1, []float64{0x1p-1074}),
		C2:  mat.NewDense(1, 1, []float64{0x1p1003}),
		D12: mat.NewDense(1, 1, nil),
		D21: mat.NewDense(1, 1, []float64{1}),
		D22: mat.NewDense(1, 1, nil),
	}
	got, err := sys.ToExplicit()
	if err != nil || got == nil || got.E != nil || got.LFT == nil {
		t.Fatalf("ToExplicit = %v, %v", got, err)
	}
	b2 := got.LFT.B2.At(0, 0)
	if b2*got.C.At(0, 0) != 0x1p-80 || b2*got.LFT.C2.At(0, 0) != 0x1p-81 ||
		got.LFT.Tau[0] != 0.5 || got.LFT.D21.At(0, 0) != 1 || sys.LFT.B2.At(0, 0) != 0x1p-1074 {
		t.Fatalf("inconsistent internal loop: %+v", got.LFT)
	}
}

func TestToExplicitUnderflowPreservesBasis(t *testing.T) {
	sys := underflowDescriptor(t, 0)
	sys.B.Set(0, 0, 0x1p-1064)
	got, err := sys.ToExplicit()
	if err != nil || got == nil || got.E != nil || got.B.At(0, 0) != 0x1p-1074 || !mat.Equal(got.C, sys.C) {
		t.Fatalf("exact subnormal changed basis: %v, %v", got, err)
	}
	sys.B = mat.NewDense(1, 2, []float64{0x1p-1074, 0x1p10})
	sys.C = mat.NewDense(2, 1, []float64{0x1p1004, 0x1p-1074})
	sys.D = mat.NewDense(2, 2, nil)
	got, err = sys.ToExplicit()
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.E != nil || got.B.At(0, 1) != 1 || !mat.Equal(got.C, sys.C) {
		t.Fatalf("incompatible input/output range: %v, %v", got, err)
	}
}

func TestToExplicitUnderflowStateEquation(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-0x1p10, 0x1p-1074, 0, -0x1p10}),
		mat.NewDense(2, 1, []float64{0, 0x1p10}), mat.NewDense(1, 2, []float64{0x1p1004, 0}),
		mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{0x1p10, 0, 0, 0x1p10}), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.ToExplicit()
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.E != nil || got.A.At(0, 0) != -1 || got.B.At(1, 0) != 1 {
		t.Fatalf("lost A₁₂: %v, %v", got, err)
	}
	sys.A.Set(0, 1, 0x1p-1064)
	got, err = sys.ToExplicit()
	if err != nil || got == nil || got.A.At(0, 1) != 0x1p-1074 {
		t.Fatalf("exact A₁₂: %v, %v", got, err)
	}

	sys.A.Set(0, 1, 0)
	sys.E.Set(0, 1, 0x1p-1074)
	got, err = sys.ToExplicit()
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.E != nil ||
		got.B.At(0, 0)*got.C.At(0, 0) != -0x1p-80 {
		t.Fatalf("lost coupling through E₁₂: %v, %v", got, err)
	}
}

func TestToExplicitUnderflowCoupledSolve(t *testing.T) {
	e := mat.NewDense(3, 3, []float64{1024, 0x1p-590, 0, 0, 1024, 0x1p-590, 0, 0, 1024})
	a := mat.NewDense(3, 3, nil)
	a.Scale(-1, e)
	sys, err := NewDescriptor(a, mat.NewDense(3, 1, []float64{0, 0, 1024}),
		mat.NewDense(1, 3, []float64{0x1p1004, 0, 0}), mat.NewDense(1, 1, nil), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.ToExplicit()
	if err != nil || got == nil || got.E != nil || got.B.At(0, 0)*got.C.At(0, 0) != 0x1p-196 {
		t.Fatalf("E⁻¹B = [2⁻¹²⁰⁰, −2⁻⁶⁰⁰, 1]ᵀ: %v, %v", got, err)
	}
}
