package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func tinyDriveSystem(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(1, 1, []float64{-1}),
		mat.NewDense(1, 1, []float64{0x1p-1074}), mat.NewDense(1, 1, []float64{0x1p1004}),
		mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestSimulateTinyDrive(t *testing.T) {
	sys := tinyDriveSystem(t)
	u := mat.NewDense(1, 2, []float64{0.5, 0})
	for _, tc := range []struct {
		x0   *mat.VecDense
		want []float64
	}{
		{nil, []float64{0, 0x1p-71}},
		{mat.NewVecDense(1, []float64{0x1p-1074}), []float64{0x1p-70, -0x1p-71}},
	} {
		want := mat.NewDense(1, 2, tc.want)
		got, err := sys.Simulate(u, tc.x0, nil)
		if err != nil || got == nil || !mat.Equal(got.Y, want) || got.XFinal != nil {
			t.Fatalf("Simulate: %v, %v", got, err)
		}
		ls, err := Lsim(sys, mat.DenseCopyOf(u.T()), []float64{0, 0.25}, tc.x0)
		if valueErr(err) != nil || ls == nil || !mat.Equal(ls.Y, want) {
			t.Fatalf("Lsim: %v, %v", ls, err)
		}
	}
	if sys.B.At(0, 0) != math.SmallestNonzeroFloat64 || sys.C.At(0, 0) != 0x1p1004 || u.At(0, 0) != 0.5 {
		t.Fatal("mutated model or input")
	}
}

func TestSimulateTinyDriveState(t *testing.T) {
	sys := tinyDriveSystem(t)
	opts := &SimulateOpts{FinalState: true, Workspace: mat.NewVecDense(1, nil)}
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 1.5}), nil, opts)
	if err != nil || got == nil || got.Y.At(0, 1) != 0x1p-71 || got.XFinal == opts.Workspace || got.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("representable final state: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 1, []float64{0.5}), nil, opts)
	if !errors.Is(err, ErrOverflow) || got != nil {
		t.Fatalf("unrepresentable final state: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 1, []float64{1.5}), nil, opts)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.XFinal.AtVec(0) != 0x1p-1073 {
		t.Fatalf("rounded final state: %v, %v", got, err)
	}
}

func TestSimulateTinyDriveDelayed(t *testing.T) {
	sys := tinyDriveSystem(t)
	sys.InputDelay, sys.OutputDelay = []float64{1}, []float64{2}
	got, err := sys.Simulate(mat.NewDense(1, 5, []float64{0.5, 0, 0, 0, 0}), nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 5, []float64{0, 0, 0, 0, 0x1p-71})) {
		t.Fatalf("external delay: %v, %v", got, err)
	}
	sys.InputDelay, sys.OutputDelay = nil, nil
	sys.B.Set(0, 0, 0)
	sys.LFT = &LFTDelay{
		Tau: []float64{1},
		B2:  mat.NewDense(1, 1, []float64{0x1p-1074}),
		C2:  mat.NewDense(1, 1, []float64{0x1p1003}),
		D12: mat.NewDense(1, 1, nil),
		D21: mat.NewDense(1, 1, []float64{1}),
		D22: mat.NewDense(1, 1, nil),
	}
	u := mat.NewDense(1, 3, []float64{0.5, 1.5, 0})
	got, err = sys.Simulate(u, nil, &SimulateOpts{FinalState: true})
	if err != nil || got == nil || got.Y.At(0, 2) != 0x1p-71 || got.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("internal delay: %v, %v", got, err)
	}
	ls, err := Lsim(sys, mat.DenseCopyOf(u.T()), []float64{0, 0.25, 0.5}, nil)
	if valueErr(err) != nil || ls == nil || !mat.Equal(ls.Y, got.Y) {
		t.Fatalf("internal Lsim: %v, %v", ls, err)
	}
}

func TestSimulateTinyDriveUnused(t *testing.T) {
	sys := tinyDriveSystem(t)
	sys.C.Set(0, 0, 0x1p-10)
	x0 := mat.NewVecDense(1, []float64{0x1p1023})
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{0, 0.5}), x0, nil)
	if err != nil || got == nil || got.Y.At(0, 1) != -0x1p1013 {
		t.Fatalf("last sample affected Y: %v, %v", got, err)
	}
	sys.InputDelay = []float64{2}
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 0}), x0, &SimulateOpts{FinalState: true})
	if err != nil || got == nil || got.XFinal.AtVec(0) != 0x1p1023 {
		t.Fatalf("pending input affected XFinal: %v, %v", got, err)
	}
}

func TestSimulateTinyDriveCoupled(t *testing.T) {
	sys, err := New(mat.NewDense(2, 2, []float64{0, 0x1p-100, 0, 0}),
		mat.NewDense(2, 2, []float64{0, 0, 0x1p-1074, 0}), mat.NewDense(1, 2, []float64{0x1p1004, 0}),
		mat.NewDense(1, 2, []float64{0, 1}), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(2, 4, []float64{0.5, 0, 0, math.MaxFloat64, 2, 0, 0, math.MaxFloat64}).Slice(0, 2, 0, 3).(*mat.Dense)
	got, err := sys.Simulate(u, nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 3, []float64{2, 0, 0x1p-171})) {
		t.Fatalf("coupled state or feedthrough: %v, %v", got, err)
	}
}

func TestSimulateTinyDriveDescriptorLimit(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1024, 0, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 0x1p-1064}), mat.NewDense(1, 2, []float64{0, 0x1p1004}),
		mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	x0 := mat.NewVecDense(2, []float64{0x1p1023, 0})
	u := mat.NewDense(1, 2, []float64{0.5, 0})
	got, err := sys.Simulate(u, x0, nil)
	if err != nil || got == nil || got.Y.At(0, 1) != 0x1p-71 {
		t.Fatalf("zero uniform shift: %v, %v", got, err)
	}
	ls, err := Lsim(sys, mat.DenseCopyOf(u.T()), []float64{0, 0.25}, x0)
	if valueErr(err) != nil || ls == nil || !mat.Equal(ls.Y, got.Y) {
		t.Fatalf("zero-shift Lsim: %v, %v", ls, err)
	}
}

func TestSimulateTinyDriveDescriptorReplay(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	sys.A.Set(0, 0, 0x1p360)
	sys.B.Set(0, 0, 0x1p-1064)
	sys.C.Set(0, 0, 1)
	u := mat.NewDense(1, 4, []float64{0x1p1000, 0, 0, 0})
	want := mat.NewDense(1, 4, []float64{0, 0x1p-74, 0x1p276, 0x1p626})
	for _, x0 := range []*mat.VecDense{nil, mat.NewVecDense(1, nil)} {
		got, err := sys.Simulate(u, x0, &SimulateOpts{FinalState: true})
		if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !mat.Equal(got.Y, want) || got.XFinal.AtVec(0) != 0x1p976 {
			t.Fatalf("Simulate replay: %v, %v", got, err)
		}
		ls, err := Lsim(sys, mat.DenseCopyOf(u.T()), []float64{0, 0.25, 0.5, 0.75}, x0)
		if valueErr(err) != nil || ls == nil || !mat.Equal(ls.Y, want) {
			t.Fatalf("Lsim replay: %v, %v", ls, err)
		}
	}
}
