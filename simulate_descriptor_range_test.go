package controlsys

import (
	"errors"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSimulateDescriptorSampleRange(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C.Set(0, 0, 1)
	want := []float64{0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016}
	u := simulateOnes(1, len(want))
	check := func(opts *SimulateOpts, y []float64) {
		t.Helper()
		r, err := s.Simulate(u, nil, opts)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !slices.Equal(r.Y.RawRowView(0), y) {
			t.Fatalf("Y: %v, %v, want %v with warning", r, err, y)
		}
		if opts == nil {
			if r.XFinal != nil {
				t.Fatalf("unexpected XFinal %v", r.XFinal)
			}
		} else if r.XFinal == nil || r.XFinal == opts.Workspace || r.XFinal.AtVec(0) != 0x1p1016 {
			t.Fatalf("XFinal: %v, want 2^1016", r.XFinal)
		}
	}
	check(nil, want)
	opts := &SimulateOpts{Steps: len(want), FinalState: true, Workspace: mat.NewVecDense(1, nil)}
	r, err := s.Simulate(u, nil, opts)
	requireSimulateOverflow(t, "x8 = 2^1366", r, err)
	r, err = s.Simulate(simulateOnes(1, 9), nil, nil)
	requireSimulateOverflow(t, "y8 = 2^1366", r, err)

	lagged := append([]float64{0}, want[:7]...)
	s.InputDelay = []float64{1}
	check(opts, lagged)
	s.InputDelay = nil
	s.Delay = mat.NewDense(1, 1, []float64{1})
	check(opts, lagged)
	s.Delay = nil
	s.OutputDelay = []float64{1}
	check(nil, lagged)
	r, err = s.Simulate(u, nil, opts)
	requireSimulateOverflow(t, "output delay leaves x8 unchanged", r, err)
}

func TestSimulateDescriptorStateBeyondOutputRange(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C.Set(0, 0, 0x1p-500)
	// The state at t=8 is 2^1366. Only C*x is requested.
	r, err := s.Simulate(simulateOnes(1, 9), nil, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal != nil || r.Y == nil ||
		r.Y.At(0, 7) != 0x1p516 || r.Y.At(0, 8) != 0x1p866 {
		t.Fatalf("unrepresentable state, finite outputs: %v, %v", r, err)
	}
}

func TestSimulateDescriptorVisibleHorizon(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C = mat.NewDense(2, 1, []float64{1, 0})
	s.D = mat.NewDense(2, 1, []float64{0, 2})
	s.OutputDelay = []float64{1, 0}
	u := simulateOnes(1, 9)
	u.Set(0, 8, 3)
	r, err := s.Simulate(u, nil, nil)
	want := mat.NewDense(2, 9, []float64{
		0, 0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016,
		2, 2, 2, 2, 2, 2, 2, 2, 6,
	})
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !mat.Equal(r.Y, want) || r.XFinal != nil {
		t.Fatalf("delayed state and direct feedthrough: %v, %v", r, err)
	}
}

func TestSimulateDescriptorWideHiddenState(t *testing.T) {
	const eta = 0x1p-1074
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0x1p360, 1024, 0, 0}),
		mat.NewDense(2, 1, []float64{eta, eta}),
		mat.NewDense(1, 2, []float64{0, 1}), mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), .25)
	if err != nil {
		t.Fatal(err)
	}
	// The unobserved state outgrows the observed one by over 7000 bits.
	u := simulateOnes(1, 24)
	u.Scale(1024, u)
	r, err := s.Simulate(u, nil, nil)
	if valueErr(err) != nil || r == nil || r.Y == nil || r.Y.At(0, 0) != 0 || r.XFinal != nil {
		t.Fatalf("hidden state: %v, %v", r, err)
	}
	for _, y := range r.Y.RawRowView(0)[1:] {
		if y != eta {
			t.Fatalf("output %g, want %g", y, eta)
		}
	}
}

func TestSimulateDescriptorDelayedSampleRange(t *testing.T) {
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0x1p360, 1024, 0, 0}),
		mat.NewDense(2, 2, []float64{0x1p-1074, 0, 0, 0x1p-1074}),
		mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		mat.NewDense(2, 2, []float64{0, 0, 0, .5}),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), .25)
	if err != nil {
		t.Fatal(err)
	}
	s.InputDelay = []float64{1, 2}
	s.OutputDelay = []float64{1, 0}
	u := mat.NewDense(2, 10, nil).Slice(0, 2, 1, 9).(*mat.Dense)
	u.Set(0, 0, 1)
	u.Set(1, 5, 1024)
	u.Set(1, 7, 2048)
	opts := &SimulateOpts{FinalState: true}
	x := mat.NewVecDense(2, []float64{0x1p1016, 0x1p-1074})
	y := mat.NewDense(2, 8, []float64{
		0, 0, 0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316,
		0, 0, 0, 0, 0, 0, 0, 512,
	})
	r, err := s.Simulate(u, nil, opts)
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal == nil || !mat.Equal(r.XFinal, x) || r.Y == nil || !mat.Equal(r.Y, y) {
		t.Fatalf("delayed response: %v, %v", r, err)
	}
	s.C, s.D, s.OutputDelay = nil, nil, nil
	r, err = s.Simulate(u, nil, opts)
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal == nil || !mat.Equal(r.XFinal, x) || r.Y != nil {
		t.Fatalf("delayed state only: %v, %v", r, err)
	}
}
