package controlsys

import (
	"errors"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDiscreteDelayPreservesOneSample(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 3, []float64{0.5}, []float64{1}, []float64{1, 1, 1}, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(1, 2, nil)
	x0 := mat.NewVecDense(1, []float64{1})
	want := mat.NewDense(3, 2, []float64{1, 0.5, 0, 1, 0, 0})
	for _, large := range []float64{1e12, 1e300} {
		if err := sys.SetDelay(mat.NewDense(3, 1, []float64{0, 1, large})); err != nil {
			t.Fatal(err)
		}
		lft, err := sys.PullDelaysToLFT()
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range []*System{sys, lft} {
			resp, err := s.Simulate(u, x0, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !mat.Equal(resp.Y, want) {
				t.Fatalf("delay %g internal %t: Y=%v, want %v", large, s.HasInternalDelay(), mat.Formatted(resp.Y), mat.Formatted(want))
			}
		}
		free, err := Initial(sys, x0, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !mat.Equal(free.Y, want) {
			t.Fatalf("delay %g: Initial=%v, want %v", large, mat.Formatted(free.Y), mat.Formatted(want))
		}
	}
}

func TestDiscreteDelayPreservesInputShare(t *testing.T) {
	sys, err := NewFromSlices(1, 2, 3, []float64{0.5}, []float64{1, 1}, []float64{1, 1, 1}, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetDelay(mat.NewDense(3, 2, []float64{3, 4, 4, 5, 1e12, 1e12 + 1})); err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(2, 5, []float64{2, 0, 0, 0, 0, 1, 0, 0, 0, 0})
	opts := &SimulateOpts{FinalState: true}
	for _, initial := range []float64{0, 1} {
		resp, err := sys.Simulate(u, mat.NewVecDense(1, []float64{initial}), opts)
		if err != nil {
			t.Fatal(err)
		}
		// The impulses reach the state at steps 3 and 4. The second
		// output lags the first by a sample, including its free response.
		if resp.XFinal.AtVec(0) != 2+initial/32 || resp.Y.At(1, 0) != 0 || resp.Y.At(1, 1) != initial {
			t.Fatalf("x0=%g: final=%g Y=%v", initial, resp.XFinal.AtVec(0), mat.Formatted(resp.Y))
		}
	}
}

func TestDiscreteDelayUnsplitAcrossScales(t *testing.T) {
	for _, delay := range []*mat.Dense{
		mat.NewDense(4, 2, []float64{0, 0, 1, 1, 1e12, 1e12, 0, 1}),
		mat.NewDense(2, 2, []float64{0, 1, 1 << 60, 1 << 60}),
	} {
		for _, d := range []*mat.Dense{delay, mat.DenseCopyOf(delay.T())} {
			p, m := d.Dims()
			sys := withDelays(t, residualPlant(t, 1, m, p, 1), nil, nil, d)
			u := mat.NewDense(m, 3, nil)
			for j := range m {
				u.Set(j, 0, float64(j+1))
			}
			x0 := mat.NewVecDense(1, []float64{1})
			if _, err := sys.Simulate(u, x0, nil); !errors.Is(err, ErrDelayUnsupported) {
				t.Fatalf("%v: nonzero x0: %v", mat.Formatted(d), err)
			}
			if _, err := sys.Simulate(u, nil, &SimulateOpts{FinalState: true}); !errors.Is(err, ErrDelayUnsupported) {
				t.Fatalf("%v: final state: %v", mat.Formatted(d), err)
			}
			if _, err := sys.AbsorbDelay(AbsorbIO); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("%v: absorbing huge shifts: %v", mat.Formatted(d), err)
			}

			// The forced response shifts each path directly, without a split.
			want, err := sys.Simulate(u, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			lft, err := sys.PullDelaysToLFT()
			if err != nil {
				t.Fatal(err)
			}
			if n, _, _ := lft.Dims(); n != 2 {
				t.Fatalf("%v: got %d states, want two distinct delay groups", mat.Formatted(d), n)
			}
			got, err := lft.Simulate(u, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !mat.EqualApprox(got.Y, want.Y, 1e-14) {
				t.Fatalf("%v: pulled Y=%v, want %v", mat.Formatted(d), mat.Formatted(got.Y), mat.Formatted(want.Y))
			}
		}
	}
}

func TestSeriesPreservesOneSampleDifference(t *testing.T) {
	for _, tc := range []struct {
		dt            float64
		out, in, want []float64
	}{
		{1, []float64{1e12, 1e12 + 1}, nil, []float64{1e12, 1e12 + 1}},
		{1, []float64{1 << 60, 1 << 60}, []float64{0, 1}, []float64{1 << 60, 1 << 60, 1}},
		{1, []float64{1 << 60, 1 << 60}, []float64{1, 1}, []float64{1 << 60, 1 << 60, 1, 1}},
		{1, []float64{1e12, 1e12}, nil, nil},
		{0, []float64{0.1, 0.3}, []float64{0.2, 0}, nil},
	} {
		a, err := NewGain(mat.NewDense(2, 1, []float64{1, 1}), tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		b, err := NewGain(mat.NewDense(1, 2, []float64{1, -1}), tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		a.OutputDelay, b.InputDelay = tc.out, tc.in
		got, err := Series(a, b)
		if err != nil {
			t.Fatal(err)
		}
		var tau []float64
		if got.LFT != nil {
			tau = got.LFT.Tau
		}
		if !slices.Equal(tau, tc.want) {
			t.Fatalf("dt=%g out=%v in=%v: internal delays %v, want %v", tc.dt, tc.out, tc.in, tau, tc.want)
		}
	}
}
