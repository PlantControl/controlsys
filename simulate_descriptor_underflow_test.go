package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSimulateDescriptorUnderflow(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	u := mat.NewDense(1, 2, []float64{1, 0})
	resp, err := sys.Simulate(u, nil, nil)
	if err != nil || resp == nil || !mat.Equal(resp.Y, mat.NewDense(1, 2, []float64{0, 0x1p-80})) || resp.XFinal != nil {
		t.Fatalf("unit pulse: %v, %v", resp, err)
	}

	x0 := mat.NewVecDense(1, []float64{1})
	resp, err = sys.Simulate(u, x0, &SimulateOpts{FinalState: true})
	if err != nil || resp == nil || !mat.Equal(resp.Y, mat.NewDense(1, 2, []float64{0x1p1004, -0x1p1004})) ||
		resp.XFinal.AtVec(0) != 1 || x0.AtVec(0) != 1 {
		t.Fatalf("unit x0: %v, %v", resp, err)
	}

	sys.B.Set(0, 0, 0x1p-1064)
	u.Set(0, 0, 0.5)
	resp, err = sys.Simulate(u, nil, nil)
	if err != nil || resp == nil || resp.Y.At(0, 1) != 0x1p-71 {
		t.Fatalf("representable E⁻¹B, half input: %v, %v", resp, err)
	}
}

func TestSimulateDescriptorUnderflowInitialState(t *testing.T) {
	sys := explicitOverflowDescriptor(t, 0.25)
	x0 := mat.NewVecDense(2, []float64{0x1p-500, 0})
	resp, err := sys.Simulate(mat.NewDense(1, 2, nil), x0, nil)
	if err != nil || resp == nil || !allFiniteDense(resp.Y) || resp.Y.At(0, 0) != 0x1p-666 {
		t.Fatalf("rounded x0: %v, %v", resp, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 2, []float64{0x1p-1074, 0}), x0, nil)
	if valueErr(err) != nil || resp == nil || !allFiniteDense(resp.Y) || err == nil && resp.Y.At(0, 0) != 0x1p-666 {
		t.Fatalf("active input and tiny x0: %v, %v", resp, err)
	}
	sys = underflowDescriptor(t, 0.25)
	sys.A.Set(0, 0, 0x1p35)
	sys.C.Set(0, 0, 0x1p-300)
	x0 = mat.NewVecDense(1, []float64{0x1p990})
	resp, err = sys.Simulate(mat.NewDense(1, 2, nil), x0, nil)
	if err != nil || resp == nil || resp.Y.At(0, 1) != 0x1p715 {
		t.Fatalf("growing free state: %v, %v", resp, err)
	}
	got, err := Initial(sys, x0, 0.25)
	if err != nil || got == nil || got.Y.At(0, 1) != 0x1p715 {
		t.Fatalf("growing Initial: %v, %v", got, err)
	}
	got, err = Lsim(sys, mat.NewDense(2, 1, nil), []float64{0, 0.25}, x0)
	if err != nil || got == nil || got.Y.At(0, 1) != 0x1p715 {
		t.Fatalf("growing zero-input Lsim: %v, %v", got, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 2, []float64{1, 0}), x0, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || resp.Y.At(0, 1) != 0x1p715 {
		t.Fatalf("stored replay: %v, %v", resp, err)
	}
	got, err = Lsim(sys, mat.NewDense(2, 1, []float64{1, 0}), []float64{0, 0.25}, x0)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.Y.At(0, 1) != 0x1p715 {
		t.Fatalf("stored Lsim replay: %v, %v", got, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 1, []float64{1}), x0, &SimulateOpts{FinalState: true})
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || resp.XFinal.AtVec(0) != 0x1p1015 {
		t.Fatalf("stored XFinal replay: %v, %v", resp, err)
	}
}

func TestSimulateDescriptorUnderflowFinalState(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	opts := &SimulateOpts{FinalState: true, Workspace: mat.NewVecDense(1, nil)}
	x0 := mat.NewVecDense(1, []float64{0x1p-1074})
	resp, err := sys.Simulate(mat.NewDense(1, 2, []float64{1024, 2048}), x0, opts)
	if err != nil || resp == nil || !mat.Equal(resp.Y, mat.NewDense(1, 2, []float64{0x1p-70, 0})) ||
		resp.XFinal == opts.Workspace || resp.XFinal.AtVec(0) != 0x1p-1073 {
		t.Fatalf("exact x0 and XFinal: %v, %v", resp, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 1, []float64{1536}), nil, opts)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || resp.XFinal.AtVec(0) != 0x1p-1073 {
		t.Fatalf("rounded XFinal: %v, %v", resp, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 2, []float64{1, 0}), nil, opts)
	if !errors.Is(err, ErrOverflow) || resp != nil {
		t.Fatalf("XFinal outside range: %v, %v", resp, err)
	}
}

func TestSimulateDescriptorUnderflowHiddenInitialState(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1024, 0, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 0x1p-1074}),
		mat.NewDense(1, 2, []float64{0, 0x1p1004}), mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	x0 := mat.NewVecDense(2, []float64{1, 0})
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{0x1p-600, 0}), x0, nil)
	if err != nil || got == nil || got.Y.At(0, 1) != 0x1p-680 {
		t.Fatalf("hidden x0 erased forced output: %v, %v", got, err)
	}
	x0.SetVec(0, 0x1p900)
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{0x1p-600, 0}), x0, nil)
	if valueErr(err) != nil || got == nil || err == nil && got.Y.At(0, 1) != 0x1p-680 {
		t.Fatalf("limited state scaling: %v, %v", got, err)
	}
	ls, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p-600, 0}), []float64{0, 0.25}, x0)
	if valueErr(err) != nil || ls == nil || err == nil && ls.Y.At(0, 1) != 0x1p-680 {
		t.Fatalf("limited Lsim state scaling: %v, %v", ls, err)
	}
}

func TestSimulateDescriptorUnderflowInternalDelay(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	sys.B.Set(0, 0, 0)
	sys.LFT = &LFTDelay{
		Tau: []float64{1},
		B2:  mat.NewDense(1, 1, []float64{0x1p-1074}),
		C2:  mat.NewDense(1, 1, []float64{0x1p1003}),
		D12: mat.NewDense(1, 1, nil),
		D21: mat.NewDense(1, 1, []float64{1}),
		D22: mat.NewDense(1, 1, nil),
	}
	resp, err := sys.Simulate(mat.NewDense(1, 3, []float64{1, 0, 0}), nil, nil)
	if err != nil || resp == nil || !mat.Equal(resp.Y, mat.NewDense(1, 3, []float64{0, 0, 0x1p-80})) {
		t.Fatalf("B₂: %v, %v", resp, err)
	}
	resp, err = sys.Simulate(mat.NewDense(1, 2, []float64{1024, 0}), nil, &SimulateOpts{FinalState: true})
	if err != nil || resp == nil || resp.XFinal.AtVec(0) != 0x1p-1074 {
		t.Fatalf("internal delay XFinal: %v, %v", resp, err)
	}
}

func TestDescriptorUnderflowResponses(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	for name, run := range map[string]func(*System, float64) (*TimeResponse, error){"Step": Step, "Impulse": Impulse} {
		got, err := run(sys, 0.25)
		if err != nil || got == nil || got.Y.At(0, 1) != 0x1p-80 {
			t.Fatalf("%s: %v, %v", name, got, err)
		}
	}
	u := mat.NewDense(2, 1, []float64{1024, 0})
	x0 := mat.NewVecDense(1, []float64{0x1p-1074})
	got, err := Lsim(sys, u, []float64{0, 0.25}, x0)
	if err != nil || got == nil || !mat.Equal(got.Y, mat.NewDense(1, 2, []float64{0x1p-70, 0})) {
		t.Fatalf("Lsim: %v, %v", got, err)
	}
	got, err = Initial(sys, mat.NewVecDense(1, []float64{1}), 0.25)
	if err != nil || got == nil || got.Y.At(0, 1) != -0x1p1004 {
		t.Fatalf("Initial: %v, %v", got, err)
	}
	got, err = Step(underflowDescriptor(t, 0), 1)
	if valueErr(err) != nil || got == nil || !(math.Abs(got.Y.At(0, len(got.T)-1)/(-0x1p-80*math.Expm1(-1))-1) < 1e-10) {
		t.Fatalf("continuous Step: %v, %v", got, err)
	}
}

func TestDescriptorUnderflowResponseWarning(t *testing.T) {
	sys := underflowDescriptor(t, 0.25)
	sys.A.Set(0, 0, 0x1p-1074)
	resp, err := sys.Simulate(mat.NewDense(1, 2, []float64{1, 0}), nil, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || resp.Y.At(0, 1) != 0x1p-80 {
		t.Fatalf("Simulate: %v, %v", resp, err)
	}
	for name, run := range map[string]func() (*TimeResponse, error){
		"Step":    func() (*TimeResponse, error) { return Step(sys, 0.25) },
		"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 0.25) },
		"Initial": func() (*TimeResponse, error) { return Initial(sys, mat.NewVecDense(1, []float64{1}), 0.25) },
		"Lsim": func() (*TimeResponse, error) {
			return Lsim(sys, mat.NewDense(2, 1, []float64{1, 0}), []float64{0, 0.25}, nil)
		},
	} {
		got, err := run()
		if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !allFiniteDense(got.Y) {
			t.Errorf("%s: %v, %v", name, got, err)
		}
	}
}
