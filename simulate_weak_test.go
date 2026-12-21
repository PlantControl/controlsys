package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func weakStateSystem(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(2, 2, []float64{0, 0x1p-1074, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0x1p1004, 0}),
		mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestSimulateWeakState(t *testing.T) {
	sys := weakStateSystem(t)
	u := mat.NewDense(1, 3, []float64{0.5, 0, 0})
	want := mat.NewDense(1, 3, []float64{0, 0, 0x1p-71})
	got, err := sys.Simulate(u, nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, want) || got.XFinal != nil {
		t.Fatalf("forced: %v, %v", got, err)
	}
	workspace := mat.NewDense(2, 2, []float64{0, 9, 0, 8})
	opts := &SimulateOpts{Workspace: workspace.ColView(0).(*mat.VecDense), FinalState: true}
	got, err = sys.Simulate(u, nil, opts)
	if err != nil || got == nil || !mat.Equal(got.Y, want) ||
		got.XFinal == opts.Workspace || !mat.Equal(got.XFinal, mat.NewVecDense(2, nil)) {
		t.Fatalf("workspace: %v, %v", got, err)
	}
	if workspace.At(0, 1) != 9 || workspace.At(1, 1) != 8 || sys.A.At(0, 1) != math.SmallestNonzeroFloat64 || u.At(0, 0) != 0.5 {
		t.Fatal("mutated padding, model or input")
	}

	x0 := mat.NewVecDense(2, []float64{0, 0.5})
	want = mat.NewDense(1, 2, []float64{0, 0x1p-71})
	got, err = sys.Simulate(mat.NewDense(1, 2, nil), x0, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, want) || got.XFinal != nil {
		t.Fatalf("initial: %v, %v", got, err)
	}
	auto, err := New(sys.A, nil, sys.C, nil, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	got, err = auto.Simulate(nil, x0, &SimulateOpts{Steps: 2})
	if err != nil || got == nil || !mat.Equal(got.Y, want) || x0.AtVec(1) != 0.5 {
		t.Fatalf("autonomous: %v, %v", got, err)
	}
}

func TestSimulateWeakStateRepeated(t *testing.T) {
	sys, err := New(mat.NewDense(1, 1, []float64{0x1p-100}), mat.NewDense(1, 1, []float64{1}),
		mat.NewDense(1, 1, []float64{0x1p500}), mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(1, 13, nil)
	u.Set(0, 0, 1)
	got, err := sys.Simulate(u, nil, nil)
	if err != nil || got == nil || got.Y.At(0, 12) != 0x1p-600 {
		t.Fatalf("attenuated state: %v, %v", got, err)
	}
}

func TestSimulateWeakStateFinal(t *testing.T) {
	sys := weakStateSystem(t)
	opts := &SimulateOpts{FinalState: true}
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{1, 0}), nil, opts)
	if err != nil || got == nil || got.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("exact: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{1.5, 0}), nil, opts)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.XFinal.AtVec(0) != 0x1p-1073 {
		t.Fatalf("rounded: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 0}), nil, opts)
	if !errors.Is(err, ErrOverflow) || got != nil {
		t.Fatalf("outside range: %v, %v", got, err)
	}
}

func TestSimulateWeakStateDelayed(t *testing.T) {
	sys := weakStateSystem(t)
	sys.InputDelay, sys.OutputDelay = []float64{1}, []float64{2}
	got, err := sys.Simulate(mat.NewDense(1, 6, []float64{0.5, 0, 0, 0, 0, 0}), nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 6, []float64{0, 0, 0, 0, 0, 0x1p-71})) {
		t.Fatalf("external: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 4, nil), mat.NewVecDense(2, []float64{0, 0.5}), nil)
	if err != nil || got == nil || got.Y.At(0, 3) != 0x1p-71 {
		t.Fatalf("delayed free response: %v, %v", got, err)
	}
	opts := &SimulateOpts{FinalState: true}
	got, err = sys.Simulate(mat.NewDense(1, 3, []float64{1, 0, 0}), nil, opts)
	if err != nil || got == nil || got.XFinal.AtVec(0) != 0x1p-1074 || got.Y.At(0, 2) != 0 {
		t.Fatalf("delayed final state: %v, %v", got, err)
	}
	sys.InputDelay, sys.OutputDelay = nil, nil
	sys.B.Zero()
	sys.LFT = &LFTDelay{
		Tau: []float64{1},
		B2:  mat.NewDense(2, 1, []float64{0, 1}),
		C2:  mat.NewDense(1, 2, []float64{0x1p1003, 0}),
		D12: mat.NewDense(1, 1, nil),
		D21: mat.NewDense(1, 1, []float64{1}),
		D22: mat.NewDense(1, 1, nil),
	}
	got, err = sys.Simulate(mat.NewDense(1, 4, []float64{0.5, 1, 0, 0}), nil, opts)
	if err != nil || got == nil || got.Y.At(0, 3) != 0x1p-71 || got.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("internal: %v, %v", got, err)
	}
}

func TestSimulateWeakStateUnresolved(t *testing.T) {
	sys := weakStateSystem(t)
	sys.A.Set(1, 0, 1)
	sys.B.Set(1, 0, 0x1p1023)
	x0 := mat.NewVecDense(2, []float64{0, 0.5})
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 0}), x0, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !allFiniteDense(got.Y) {
		t.Fatalf("estimate: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 1, nil), x0, nil)
	if err != nil || got == nil || got.Y.At(0, 0) != 0 {
		t.Fatalf("unused update: %v, %v", got, err)
	}
	sys.OutputDelay = []float64{1}
	got, err = sys.Simulate(mat.NewDense(1, 2, nil), x0, nil)
	if err != nil || got == nil || got.Y.At(0, 1) != 0 {
		t.Fatalf("pending update: %v, %v", got, err)
	}
}
