package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSimulateDescriptorReplayFinal(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.C.Set(0, 0, 1)
	opts := &SimulateOpts{Steps: 7, FinalState: true, Workspace: mat.NewVecDense(1, nil)}
	// At these growth rates each unit step after the first contributes
	// less than half an ulp. Only the boosted x7 exceeds float64.
	for _, tc := range []struct {
		a, b, drive float64
		y           []float64
		x           float64
	}{
		{0x1p360, math.SmallestNonzeroFloat64, 1, []float64{0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666}, 0x1p1016},
		{0x1p359, 0x1p-1064, .5, []float64{0, 0, 0x1p-726, 0x1p-377, 0x1p-28, 0x1p321, 0x1p670}, 0x1p1019},
	} {
		s.A.Set(0, 0, tc.a)
		s.B.Set(0, 0, tc.b)
		u := simulateOnes(1, opts.Steps)
		u.Scale(tc.drive, u)
		for _, x0 := range []*mat.VecDense{nil, mat.NewVecDense(1, nil)} {
			r, err := s.Simulate(u, x0, opts)
			if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !slices.Equal(r.Y.RawRowView(0), tc.y) ||
				r.XFinal == nil || r.XFinal == opts.Workspace || r.XFinal.AtVec(0) != tc.x {
				t.Fatalf("B=%g drive=%g: %v, %v", tc.b, tc.drive, r, err)
			}
		}
	}

	s.A.Set(0, 0, 0x1p362)
	s.B.Set(0, 0, math.SmallestNonzeroFloat64)
	u := simulateOnes(1, opts.Steps)
	r, err := s.Simulate(u, nil, nil)
	if valueErr(err) != nil || r == nil || r.Y.At(0, 6) != 0x1p676 {
		t.Fatalf("finite output: %v, %v", r, err)
	}
	r, err = s.Simulate(u, nil, opts)
	requireSimulateOverflow(t, "x7 = 2^1028", r, err)
}

func TestSimulateDescriptorReplayLastInput(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0x1p360, 1024, 0, 0}),
		mat.NewDense(2, 2, []float64{eta, 0, 0, eta}),
		mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		mat.NewDense(2, 2, []float64{0, 0, 0, .5}),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), .25)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(2, 9, nil).Slice(0, 2, 1, 8).(*mat.Dense)
	u.Set(0, 0, 1)
	u.Set(1, 6, 1024)
	opts := &SimulateOpts{FinalState: true, Workspace: mat.NewVecDense(2, nil)}
	want := mat.NewVecDense(2, []float64{0x1p1016, eta})
	check := func(input *mat.Dense, x0 *mat.VecDense) {
		t.Helper()
		r, err := s.Simulate(input, x0, opts)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.XFinal == nil || !mat.Equal(r.XFinal, want) {
			t.Fatalf("last input: %v, %v", r, err)
		}
		_, steps := input.Dims()
		if s.C == nil {
			if r.Y != nil {
				t.Fatalf("no outputs: %v", r.Y)
			}
		} else if r.Y == nil || r.Y.At(0, steps-1) != 0x1p666 || r.Y.At(1, steps-1) != 512 {
			t.Fatalf("last output: %v", r.Y)
		}
	}
	check(u, nil)
	x0 := mat.NewVecDense(2, []float64{0x1p666, 0})
	check(u.Slice(0, 2, 6, 7).(*mat.Dense), x0)
	if u.At(1, 6) != 1024 || x0.AtVec(0) != 0x1p666 || s.B.At(1, 1) != eta {
		t.Fatal("mutated input, initial state or model")
	}
	s.C, s.D = nil, nil
	check(u, nil)
	u.Set(1, 6, 512)
	r, err := s.Simulate(u, nil, opts)
	requireSimulateOverflow(t, "second state rounds to zero", r, err)
}
