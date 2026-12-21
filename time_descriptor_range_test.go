package controlsys

import (
	"errors"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorInputResponseRange(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C.Set(0, 0, 1)
	s.OutputName = []string{"position"}
	grid := []float64{0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2}
	want := []float64{0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016}
	for name, run := range map[string]func(*System, float64) (*TimeResponse, error){
		"Step": Step, "Impulse": Impulse,
		"Lsim": func(s *System, end float64) (*TimeResponse, error) {
			n := int(end/.25) + 1
			return Lsim(s, simulateOnes(n, 1), grid[:n], nil)
		},
	} {
		t.Run(name, func(t *testing.T) {
			check := func(want []float64) {
				t.Helper()
				r, err := run(s, grid[len(want)-1])
				if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !slices.Equal(r.Y.RawRowView(0), want) ||
					!slices.Equal(r.T, grid[:len(want)]) || !slices.Equal(r.OutputName, s.OutputName) {
					t.Fatalf("response: %v, %v, want %v with warning", r, err, want)
				}
			}
			s.InputDelay = nil
			check(want)
			if r, err := run(s, 2); !errors.Is(err, ErrOverflow) || r != nil {
				t.Fatalf("y8 = 2^1366: %v, %v", r, err)
			}
			s.InputDelay = []float64{1}
			check(append([]float64{0}, want...))
		})
	}
}

func TestDescriptorInputRangeChannels(t *testing.T) {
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
	s.OutputName = []string{"position", "rate"}
	want := mat.NewDense(4, 8, []float64{
		0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666, 0x1p1016,
		0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0x1p-734, 0x1p-384, 0x1p-34, 0x1p316, 0x1p666,
		2, 2, 2, 2, 2, 2, 2, 2,
	})
	check := func(r *TimeResponse, err error) {
		t.Helper()
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !mat.Equal(r.Y, want) ||
			!slices.Equal(r.OutputName, s.OutputName) {
			t.Fatalf("channels: %v, %v", r, err)
		}
	}
	check(Step(s, 1.75))
	clear(want.RawRowView(3)[1:])
	check(Impulse(s, 1.75))
	s.Delay = mat.NewDense(2, 2, []float64{0, 1, 1, 0})
	row := want.RawRowView(2)
	copy(row[1:], row)
	check(Impulse(s, 1.75))
	if s.B.At(0, 0) != eta || s.C.At(0, 0) != 1 || s.D.At(1, 1) != 2 {
		t.Fatal("mutated model")
	}
}

func TestDescriptorInputRangeNoSmallerShift(t *testing.T) {
	s := underflowDescriptor(t, .25)
	s.A.Set(0, 0, 0x1p360)
	s.C.Set(0, 0, 0x1p-1064)
	// Only a ten-bit shift preserves both E⁻¹B and C.
	want := []float64{0, 0, 0, 0, 0, 0x1p-748, 0x1p-398, 0x1p-48}
	for _, run := range []func(*System, float64) (*TimeResponse, error){Step, Impulse} {
		r, err := run(s, 1.75)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.Y == nil || !slices.Equal(r.Y.RawRowView(0), want) {
			t.Fatalf("minimum shift: %v, %v", r, err)
		}
	}
}
