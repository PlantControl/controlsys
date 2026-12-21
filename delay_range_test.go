package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func delayRangeGain(t *testing.T, p, m int, d []float64) *System {
	t.Helper()
	s, err := NewGain(mat.NewDense(p, m, d), 1)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestTotalDelayRange(t *testing.T) {
	const h = 1 << 60
	for _, tc := range []struct {
		dt, matrix, input, output, want float64
		err                             error
	}{
		{1, h, 1, 0, h, ErrAccuracyUnverified},
		{1, h, 128, 128, h + 256, nil},
		{1, 0x1p500, 0x1p447, 1, math.Nextafter(0x1p500, math.Inf(1)), ErrAccuracyUnverified},
		{1, 1e308, 1e308, 0, 0, ErrOverflow},
		{0, 1e308, 1e308, 0, 0, ErrOverflow},
		{1, math.MaxFloat64, 1, 0, 0, ErrOverflow},
		{1, math.MaxFloat64, 0, 0, math.MaxFloat64, nil},
	} {
		s := delayRangeGain(t, 1, 2, []float64{1, 1})
		s.Dt = tc.dt
		s.Delay = mat.NewDense(1, 2, []float64{tc.matrix, 0})
		s.InputDelay = []float64{tc.input, 0}
		s.OutputDelay = []float64{tc.output}
		got, err := s.TotalDelay()
		if !errors.Is(err, tc.err) || (got == nil) != (tc.err == ErrOverflow) {
			t.Fatalf("%+v: got %v, %v", tc, got, err)
		}
		if got != nil && (got.At(0, 0) != tc.want || got.At(0, 1) != tc.output) {
			t.Fatalf("%+v: totals %v", tc, mat.Formatted(got))
		}
	}
}

// Replace each long delay by four samples. This exposes the path through
// D22 and any missing one-sample shift without simulating a long horizon.
func checkShortenedPaths(t *testing.T, sys *System, want []float64) {
	t.Helper()
	if err := sys.Validate(); err != nil {
		t.Fatal(err)
	}
	s := sys.Copy()
	if !s.HasInternalDelay() || s.Delay != nil {
		t.Fatalf("expected separate internal paths, got Delay=%v LFT=%v", s.Delay, s.LFT)
	}
	s.Dt = 1
	for _, delays := range [][]float64{s.InputDelay, s.OutputDelay, s.LFT.Tau} {
		for i, d := range delays {
			switch d {
			case 0, 1:
			case 1 << 60, 1e308:
				delays[i] = 4
			default:
				t.Fatalf("unexpected delay %g", d)
			}
		}
	}
	u := mat.NewDense(1, len(want), nil)
	u.Set(0, 0, 1)
	r, err := s.Simulate(u, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !mat.Equal(r.Y, mat.NewDense(1, len(want), want)) {
		t.Fatalf("shortened impulse %v, want %v", mat.Formatted(r.Y), want)
	}
}

func TestSeriesWideDelayPaths(t *testing.T) {
	const h = 1 << 60
	a := delayRangeGain(t, 2, 1, []float64{1, 1})
	b := delayRangeGain(t, 1, 2, []float64{1, -1})
	a.Delay = mat.NewDense(2, 1, []float64{h, h})
	b.Delay = mat.NewDense(1, 2, []float64{0, 1})
	got, err := Series(a, b)
	if err != nil {
		t.Fatal(err)
	}
	checkShortenedPaths(t, got, []float64{0, 0, 0, 0, 1, -1})

	for _, intermediate := range []bool{false, true} {
		a := delayRangeGain(t, 1, 1, []float64{1})
		b := a.Copy()
		a.Delay = mat.NewDense(1, 1, []float64{h})
		if intermediate {
			b.InputDelay = []float64{1}
		} else {
			b.Delay = mat.NewDense(1, 1, []float64{1})
		}
		got, err := Series(a, b)
		if err != nil {
			t.Fatal(err)
		}
		checkShortenedPaths(t, got, []float64{0, 0, 0, 0, 0, 1})
	}
}

func TestParallelWideDelayPaths(t *testing.T) {
	const h = 1 << 60
	a := delayRangeGain(t, 1, 1, []float64{1})
	b := delayRangeGain(t, 1, 1, []float64{-1})
	a.InputDelay = []float64{h}
	b.InputDelay = []float64{h}
	b.OutputDelay = []float64{1}
	got, err := Parallel(a, b)
	if err != nil {
		t.Fatal(err)
	}
	checkShortenedPaths(t, got, []float64{0, 0, 0, 0, 1, -1})

	b.InputDelay, b.OutputDelay = []float64{1}, nil
	got, err = Parallel(a, b)
	if err != nil {
		t.Fatal(err)
	}
	checkShortenedPaths(t, got, []float64{0, -1, 0, 0, 1, 0})
}

func TestPullWideDelayLayers(t *testing.T) {
	for _, tc := range []struct {
		dt, matrix, input float64
		shift             int
	}{
		{1, 1 << 60, 1, 5},
		{1, 1e308, 1e308, 8},
		{0, 1e308, 1e308, 8},
	} {
		sys := delayRangeGain(t, 1, 1, []float64{1})
		sys.Dt = tc.dt
		sys.Delay = mat.NewDense(1, 1, []float64{tc.matrix})
		sys.InputDelay = []float64{tc.input}
		got, err := sys.PullDelaysToLFT()
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, tc.shift+1)
		want[tc.shift] = 1
		checkShortenedPaths(t, got, want)
	}
}

func TestPullWideSampleDifference(t *testing.T) {
	const h = 0x1p1023
	sys, err := NewFromSlices(1, 1, 2, []float64{0.5}, []float64{0}, []float64{1, 1}, []float64{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	sys.Delay = mat.NewDense(2, 1, []float64{1, h})
	got, err := sys.PullDelaysToLFT()
	if err != nil {
		t.Fatal(err)
	}
	if err := got.Validate(); err != nil {
		t.Fatal(err)
	}
	if q := got.internalDelayCount(); q < 2 || q > 22 {
		t.Fatalf("delay channels %d", q)
	}
	var total, shift big.Rat
	for i, v := range got.LFT.Tau {
		total.Add(&total, shift.SetFloat64(v))
		got.LFT.Tau[i] = 1
	}
	if total.Cmp(shift.SetFloat64(h)) != 0 {
		t.Fatalf("path delays sum to %v, want 2^1023", &total)
	}
	n := got.internalDelayCount()
	u := mat.NewDense(1, n+1, nil)
	u.Set(0, 0, 1)
	resp, err := got.Simulate(u, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := mat.NewDense(2, n+1, nil)
	want.Set(0, 1, 1)
	want.Set(1, n, 1)
	if !mat.Equal(resp.Y, want) {
		t.Fatalf("shortened paths %v", mat.Formatted(resp.Y))
	}
}
