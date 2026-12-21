package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSimulateDescriptorResidualRange(t *testing.T) {
	const eta = 0x1p-1074
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0x1p360, 1024, 0, 0}),
		mat.NewDense(2, 2, []float64{eta, 0, 0, eta}),
		mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		mat.NewDense(2, 2, []float64{0, 0, 0, 2}),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), .25)
	if err != nil {
		t.Fatal(err)
	}
	s.Delay = mat.NewDense(2, 2, []float64{0, 1, 1, 0})
	u := mat.NewDense(2, 10, nil).Slice(0, 2, 1, 9).(*mat.Dense)
	u.Set(0, 0, 1)
	want := mat.NewDense(2, 8, []float64{
		0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016,
		0, 0, 0, 0, 0, 0, 0, 0,
	})
	for _, x0 := range []*mat.VecDense{nil, mat.NewVecDense(2, nil)} {
		r, err := s.Simulate(u, x0, nil)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal != nil || r.Y == nil || !mat.Equal(r.Y, want) {
			t.Fatalf("delayed pulse: %v, %v", r, err)
		}
	}
	if r, err := s.Simulate(u, nil, &SimulateOpts{FinalState: true}); r != nil || !errors.Is(err, ErrDelayUnsupported) {
		t.Fatalf("residual final state: %v, %v", r, err)
	}
	x0 := mat.NewVecDense(2, []float64{1, 0})
	if r, err := s.Simulate(u, x0, nil); r != nil || !errors.Is(err, ErrDelayUnsupported) {
		t.Fatalf("residual initial state: %v, %v", r, err)
	}
}

func TestSimulateDescriptorResidualCancellation(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.B = mat.NewDense(1, 2, []float64{0x1p-1074, -0x1p-1074})
	s.C = mat.NewDense(2, 1, []float64{1, 1})
	s.D = mat.NewDense(2, 2, nil)
	s.Delay = mat.NewDense(2, 2, []float64{0, 0, 2, 3})
	u := mat.NewDense(2, 9, nil)
	u.Set(0, 0, 1)
	u.Set(1, 0, 1)
	// At sample 8, ±2^1366 cancel in row 0. Row 1 sees 2^666 − 2^316.
	want := mat.NewDense(2, 9, []float64{
		0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666,
	})
	r, err := s.Simulate(u, nil, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal != nil || r.Y == nil || !mat.Equal(r.Y, want) {
		t.Fatalf("cancelling inputs: %v, %v", r, err)
	}
	u.Set(1, 0, 0)
	r, err = s.Simulate(u, nil, nil)
	requireSimulateOverflow(t, "uncancelled y8 = 2^1366", r, err)
}

func TestSimulateDescriptorRangeWholeSampleDelay(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C = mat.NewDense(3, 1, []float64{1, 1, 1})
	s.D = mat.NewDense(3, 1, nil)
	s.Delay = mat.NewDense(3, 1, []float64{0, 1, 1 << 60})
	want := mat.NewDense(3, 8, []float64{
		0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016,
		0, 0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666,
		0, 0, 0, 0, 0, 0, 0, 0,
	})
	r, err := s.Simulate(simulateOnes(1, 8), nil, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !mat.Equal(r.Y, want) {
		t.Fatalf("mixed delays: %v, %v", r, err)
	}
}
