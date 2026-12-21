package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func tinyDelayDrive(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil),
		mat.NewDense(1, 1, []float64{0x1p1004}), mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p-1074}), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestSimulateTinyDelayDrive(t *testing.T) {
	sys := tinyDelayDrive(t)
	u := mat.NewDense(1, 3, []float64{0.5, 0, 0})
	want := mat.NewDense(1, 3, []float64{0, 0, 0x1p-71})
	got, err := sys.Simulate(u, nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, want) || got.XFinal != nil {
		t.Fatalf("input: %v, %v", got, err)
	}
	if sys.LFT.D21.At(0, 0) != math.SmallestNonzeroFloat64 || sys.LFT.B2.At(0, 0) != 1 || u.At(0, 0) != 0.5 {
		t.Fatal("mutated delay model or input")
	}

	sys.LFT.D21.Zero()
	sys.LFT.C2.Set(0, 0, 0x1p-1074)
	x0 := mat.NewVecDense(1, []float64{0.5})
	got, err = sys.Simulate(mat.NewDense(1, 3, nil), x0, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 3, []float64{0x1p1003, 0, 0x1p-71})) || x0.AtVec(0) != 0.5 {
		t.Fatalf("state: %v, %v", got, err)
	}
}

func TestSimulateTinyDelayLsim(t *testing.T) {
	sys := tinyDelayDrive(t)
	u := mat.NewDense(3, 1, []float64{0.5, 0, 0})
	grid := []float64{0, 0.25, 0.5}
	got, err := Lsim(sys, u, grid, nil)
	if valueErr(err) != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 3, []float64{0, 0, 0x1p-71})) {
		t.Errorf("delayed input: %v, %v", got, err)
	}
	sys.LFT.D21.Zero()
	sys.LFT.C2.Set(0, 0, 0x1p-1074)
	u.Zero()
	x0 := mat.NewVecDense(1, []float64{0.5})
	got, err = Lsim(sys, u, grid, x0)
	if valueErr(err) != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 3, []float64{0x1p1003, 0, 0x1p-71})) || x0.AtVec(0) != 0.5 {
		t.Errorf("delayed state: %v, %v", got, err)
	}
}

func TestSimulateTinyDelayFeedback(t *testing.T) {
	sys := tinyDelayDrive(t)
	sys.LFT.D21.Set(0, 0, 1)
	sys.LFT.D22.Set(0, 0, 0x1p-1074)
	u := mat.NewDense(1, 4, []float64{0.5, 0, 0, 0})
	got, err := sys.Simulate(u, nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 4, []float64{0, 0, 0x1p1003, 0x1p-71})) {
		t.Fatalf("feedback: %v, %v", got, err)
	}

	sys = tinyDelayDrive(t)
	sys.InputDelay, sys.OutputDelay = []float64{1}, []float64{2}
	u = mat.NewDense(1, 6, []float64{0.5, 0, 0, 0, 0, 0})
	got, err = sys.Simulate(u, nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 6, []float64{0, 0, 0, 0, 0, 0x1p-71})) {
		t.Fatalf("combined delays: %v, %v", got, err)
	}
}

func TestSimulateTinyDelayFinal(t *testing.T) {
	sys := tinyDelayDrive(t)
	opts := &SimulateOpts{FinalState: true}
	got, err := sys.Simulate(mat.NewDense(1, 3, []float64{0.5, 1, 0}), nil, opts)
	if err != nil || got == nil || got.Y.At(0, 2) != 0x1p-71 || got.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("restored: %v, %v", got, err)
	}
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 0}), nil, opts)
	if !errors.Is(err, ErrOverflow) || got != nil {
		t.Fatalf("outside range: %v, %v", got, err)
	}
}

func TestSimulateTinyDelayStatic(t *testing.T) {
	sys, err := New(nil, nil, nil, mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{2}, nil, nil, mat.NewDense(1, 1, []float64{0x1p1004}),
		mat.NewDense(1, 1, []float64{0x1p-1074}), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	got, err := sys.Simulate(mat.NewDense(1, 3, []float64{0.5, 0, 0}), nil, nil)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 3, []float64{0, 0, 0x1p-71})) {
		t.Fatalf("last output: %v, %v", got, err)
	}
}

func TestSimulateTinyDelayUnresolved(t *testing.T) {
	sys := tinyDelayDrive(t)
	sys.LFT.D12.Set(0, 0, 0x1p-1074)
	got, err := sys.Simulate(mat.NewDense(1, 3, []float64{0.5, 0, 0}), nil, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !allFiniteDense(got.Y) {
		t.Fatalf("estimate: %v, %v", got, err)
	}
	sys.LFT.Tau[0] = 3
	got, err = sys.Simulate(mat.NewDense(1, 3, []float64{0.5, 0, 0}), nil, nil)
	if err != nil || got == nil || !allZeroDense(got.Y) {
		t.Fatalf("pending: %v, %v", got, err)
	}
	sys = tinyDelayDrive(t)
	sys.LFT.B2.Zero()
	sys.LFT.C2.Set(0, 0, 0x1p1023)
	got, err = sys.Simulate(mat.NewDense(1, 3, []float64{0.5, 0, 0}), nil, nil)
	if err != nil || got == nil || !allZeroDense(got.Y) {
		t.Fatalf("disconnected: %v, %v", got, err)
	}
}
