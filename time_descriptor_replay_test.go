package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorGrowingInputReplay(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C.Set(0, 0, 1)
	s.OutputName = []string{"position"}
	grid := []float64{0, .25, .5, .75, 1, 1.25, 1.5}
	// At a = 2^350 each additional unit step is too small to affect
	// the pulse response after rounding. x7 can overflow while y6 fits.
	for _, tc := range []struct {
		b, drive float64
		want     []float64
	}{
		{0x1p-1064, 1, []float64{0, eta, 0x1p-724, 0x1p-374, 0x1p-24, 0x1p326, 0x1p676}},
		{eta, 1, []float64{0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666}},
		{0x1p-1064, .5, []float64{0, 0, 0x1p-725, 0x1p-375, 0x1p-25, 0x1p325, 0x1p675}},
	} {
		s.B.Set(0, 0, tc.b)
		check := func(r *TimeResponse, err error) {
			t.Helper()
			if !errors.Is(err, ErrAccuracyUnverified) || r == nil || !slices.Equal(r.T, grid) ||
				!slices.Equal(r.OutputName, s.OutputName) || !slices.Equal(r.Y.RawRowView(0), tc.want) {
				t.Fatalf("B=%g, drive=%g: %v, %v, want %v with warning", tc.b, tc.drive, r, err, tc.want)
			}
		}
		if tc.drive == 1 {
			check(Step(s, 1.5))
			check(Impulse(s, 1.5))
		}
		u := mat.NewDense(1, len(grid), nil)
		u.Set(0, 0, tc.drive)
		for _, x0 := range []*mat.VecDense{nil, mat.NewVecDense(1, nil)} {
			check(Lsim(s, mat.DenseCopyOf(u.T()), grid, x0))
			got, err := s.Simulate(u, x0, nil)
			if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.XFinal != nil || !slices.Equal(got.Y.RawRowView(0), tc.want) {
				t.Fatalf("B=%g, drive=%g: Simulate %v, %v", tc.b, tc.drive, got, err)
			}
			opts := &SimulateOpts{FinalState: true}
			got, err = s.Simulate(u.Slice(0, 1, 0, 6).(*mat.Dense), x0, opts)
			if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !slices.Equal(got.Y.RawRowView(0), tc.want[:6]) ||
				got.XFinal == nil || got.XFinal.AtVec(0) != tc.want[6] {
				t.Fatalf("B=%g, drive=%g: state %v, %v", tc.b, tc.drive, got, err)
			}
			if tc.b == 0x1p-1064 && tc.drive == 1 {
				if r, err := s.Simulate(u, x0, opts); r != nil || !errors.Is(err, ErrOverflow) {
					t.Fatalf("unrepresentable final state: %v, %v", r, err)
				}
			}
		}
		if s.B.At(0, 0) != tc.b || s.C.At(0, 0) != 1 || u.At(0, 0) != tc.drive {
			t.Fatal("mutated model or input")
		}
	}
	for _, run := range []func(*System, float64) (*TimeResponse, error){Step, Impulse} {
		if r, err := run(s, 1.75); r != nil || !errors.Is(err, ErrOverflow) {
			t.Fatalf("unrepresentable sample: %v, %v", r, err)
		}
	}
}

func TestDescriptorGrowingStateReplay(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.B.Set(0, 0, 0x1p-1064)
	s.C.Set(0, 0, 1)
	x := mat.NewVecDense(1, []float64{0x1p-1074})
	u := mat.NewDense(1, 6, []float64{1, 0, 0, 0, 0, 0})
	want := mat.NewDense(1, 6, []float64{0x1p-1074, 0x1p-724, 0x1p-374, 0x1p-24, 0x1p326, 0x1p676})
	check := func(r *TimeResponse, err error) {
		t.Helper()
		if valueErr(err) != nil || r == nil || !mat.Equal(r.Y, want) {
			t.Fatalf("growing state: %v, %v", r, err)
		}
	}
	check(Initial(s, x, 1.25))
	check(Lsim(s, mat.DenseCopyOf(u.T()), []float64{0, .25, .5, .75, 1, 1.25}, x))
	got, err := s.Simulate(u, x, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !mat.Equal(got.Y, want) || x.AtVec(0) != 0x1p-1074 {
		t.Fatalf("Simulate: %v, %v", got, err)
	}
}

func TestDescriptorGrowingNearLimitReplay(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p420)
	s.B.Set(0, 0, 0x1p-1064)
	s.C.Set(0, 0, 1)
	// Even the 52-bit shift to make B normal overflows at x6.
	u := mat.NewDense(1, 6, []float64{1, 0, 0, 0, 0, 0})
	got, err := s.Simulate(u, nil, &SimulateOpts{FinalState: true})
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.XFinal == nil || got.XFinal.AtVec(0) != 0x1p976 {
		t.Fatalf("near-limit state: %v, %v", got, err)
	}
}

func TestDescriptorGrowingChannelsReplay(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0x1p360, 1024, 0, 0}),
		mat.NewDense(2, 2, []float64{0x1p-1064, 0, 0, 0x1p-1064}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 2, nil),
		mat.NewDense(2, 2, []float64{1024, 0, 0, 1024}), .25)
	if err != nil {
		t.Fatal(err)
	}
	want := mat.NewDense(2, 7, []float64{
		0, eta, 0x1p-724, 0x1p-374, 0x1p-24, 0x1p326, 0x1p676,
		0, 0, eta, 0x1p-724, 0x1p-374, 0x1p-24, 0x1p326,
	})
	for _, run := range []func(*System, float64) (*TimeResponse, error){Step, Impulse} {
		r, err := run(sys, 1.5)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || !mat.Equal(r.Y, want) {
			t.Fatalf("batched channels: %v, %v", r, err)
		}
	}
}

func TestDescriptorScaledDormantDrive(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.C.Set(0, 0, 0x1p600)
	s.D.Set(0, 0, 0x1p1023)
	x := mat.NewVecDense(1, []float64{0x1p-990})
	for name, run := range map[string]func() (*TimeResponse, error){
		"Initial": func() (*TimeResponse, error) { return Initial(s, x, .25) },
		"Lsim":    func() (*TimeResponse, error) { return Lsim(s, mat.NewDense(2, 1, nil), []float64{0, .25}, x) },
	} {
		s.E.Set(0, 0, 1024)
		s.D.Set(0, 0, 0x1p1023)
		r, err := run()
		if err != nil || r == nil || !slices.Equal(r.Y.RawRowView(0), []float64{0x1p-390, -0x1p-390}) {
			t.Fatalf("%s: %v, %v", name, r, err)
		}
		s.D.Set(0, 0, math.Inf(1))
		if r, err := run(); r != nil || !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("%s nonfinite D: %v, %v", name, r, err)
		}
		s.D.Set(0, 0, 0)
		s.E.Set(0, 0, 0)
		if r, err := run(); r != nil || !errors.Is(err, ErrDescriptorInitialState) {
			t.Fatalf("%s singular E: %v, %v", name, r, err)
		}
	}
}
