package controlsys

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"plantcontrol.org/v1/gonum/mat"
)

type responseCancelContext struct {
	context.Context
	cancel context.CancelFunc
	after  int32
	checks atomic.Int32
}

func (c *responseCancelContext) Err() error {
	if c.checks.Add(1) == c.after {
		c.cancel()
	}
	return c.Context.Err()
}

func checkResponseContext[T any](t *testing.T, run func(context.Context) (*T, error), wantErr error) *T {
	t.Helper()
	var missing context.Context
	if got, err := run(missing); got != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil context returned %v, %v", got, err)
	}
	expired, stop := context.WithDeadline(t.Context(), time.Unix(1, 0))
	defer stop()
	if got, err := run(expired); got != nil || err != context.DeadlineExceeded {
		t.Fatalf("expired deadline returned %v, %v", got, err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mid := &responseCancelContext{Context: ctx, cancel: cancel, after: 12}
	if got, err := run(mid); got != nil || err != context.Canceled {
		t.Fatalf("mid-run cancellation returned result=%t, error=%v", got != nil, err)
	}
	if extra := mid.checks.Load() - mid.after; extra > 4 {
		t.Fatalf("continued checking context %d times after cancellation", extra)
	}
	if got, err := run(ctx); got != nil || err != context.Canceled {
		t.Fatalf("pre-canceled call returned %v, %v", got, err)
	}

	got, err := run(t.Context())
	if got == nil || fmt.Sprint(err) != fmt.Sprint(wantErr) {
		t.Fatalf("active context returned result=%t, error=%v, want error %v", got != nil, err, wantErr)
	}
	return got
}

func TestRootLocusContext(t *testing.T) {
	sys, err := NewFromSlices(2, 1, 1, []float64{0, 1, -2, -3}, []float64{0, 1}, []float64{1, 0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	gains := logspace(-3, 3, 65)
	slices.Reverse(gains)
	want, err := RootLocus(sys, gains)
	if err != nil {
		t.Fatal(err)
	}
	got := checkResponseContext(t, func(ctx context.Context) (*RootLocusResult, error) {
		return RootLocusContext(ctx, sys, gains)
	}, err)
	if !floatsIdentical(got.Gains, want.Gains) || !sameBits(got.centroid, want.centroid) ||
		!floatsIdentical(got.AsymptoteAngles, want.AsymptoteAngles) ||
		!floatsIdentical(got.DepartureAngles, want.DepartureAngles) ||
		!floatsIdentical(got.ArrivalAngles, want.ArrivalAngles) ||
		!slices.EqualFunc(got.Breakaway, want.Breakaway, sameComplexBits) ||
		!slices.EqualFunc(got.Branches, want.Branches, func(a, b []complex128) bool { return slices.EqualFunc(a, b, sameComplexBits) }) {
		t.Fatal("RootLocus changed with context")
	}
}

func TestFreqResponseContext(t *testing.T) {
	omega := logspace(-2, 2, 49)
	full := benchDenseSys(t, 32, 2, 2)
	e := newFrequencyEvaluator(full)
	if e.useDenseSweep(len(omega)) || !e.useDenseSweep(1) {
		t.Fatal("fixture requires different full-grid and single-point solvers")
	}
	for _, tc := range []struct {
		name string
		sys  *System
	}{
		{"hessenberg", full},
		{"dense", fieldPlant(t, 0)},
		{"descriptor", fieldDescriptor(t, 0)},
		{"internal-delay", fieldLFT(t, 0)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys := tc.sys
			want, err := sys.FreqResponse(omega)
			if want == nil {
				t.Fatal(err)
			}
			got := checkResponseContext(t, func(ctx context.Context) (*FreqResponseMatrix, error) {
				return sys.FreqResponseContext(ctx, omega)
			}, err)
			if !floatsIdentical(got.Omega, want.Omega) || !slices.EqualFunc(got.Data, want.Data, sameComplexBits) {
				t.Fatal("FreqResponse changed with context")
			}
		})
	}
}

func TestFreqResponseContextKeepsUnverified(t *testing.T) {
	sys, omega, want := unverifiedLaplacian(t)
	got, err := sys.FreqResponseContext(t.Context(), omega)
	wantUnverified(t, "FreqResponseContext", got != nil, err)
	if !slices.EqualFunc(got.Data, want.Data, sameComplexBits) {
		t.Fatal("unverified response changed")
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mid := &responseCancelContext{Context: ctx, cancel: cancel, after: 3}
	if got, err := sys.FreqResponseContext(mid, omega); got != nil || err != context.Canceled {
		t.Fatalf("cancellation after warning returned %v, %v", got, err)
	}
}

func TestTimeResponseContext(t *testing.T) {
	const dt = 0.125
	grid := makeTimeVector(513, dt)
	u := mat.NewDense(len(grid), 2, nil)
	for i := range grid {
		u.Set(i, 0, float64(i%7)-2)
		u.Set(i, 1, float64(i%5)/3)
	}
	x0 := mat.NewVecDense(3, []float64{1, -0.5, 0.25})
	external := fieldPlant(t, dt)
	if err := external.SetOutputDelay([]float64{0, 2, 5}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name    string
		sys     *System
		horizon float64
	}{
		{"batched", fieldPlant(t, dt), 64},
		{"external-delay", external, 64},
		{"internal-delay", fieldLFT(t, dt), 64},
		{"continuous", fieldPlant(t, 0), 8},
		{"delay-chain", fieldLFT(t, 0), 4},
	} {
		sys := tc.sys
		t.Run(tc.name+"/Step", func(t *testing.T) {
			want, err := Step(sys, tc.horizon)
			if want == nil {
				t.Fatal(err)
			}
			got := checkResponseContext(t, func(ctx context.Context) (*TimeResponse, error) {
				return StepContext(ctx, sys, tc.horizon)
			}, err)
			if !floatsIdentical(got.T, want.T) || !denseIdentical(got.Y, want.Y) {
				t.Fatal("Step changed with context")
			}
		})
		t.Run(tc.name+"/Lsim", func(t *testing.T) {
			times := grid
			if sys.IsContinuous() {
				times = makeTimeVector(len(grid), tc.horizon/float64(len(grid)-1))
			}
			want, err := Lsim(sys, u, times, x0)
			if want == nil {
				t.Fatal(err)
			}
			got := checkResponseContext(t, func(ctx context.Context) (*TimeResponse, error) {
				return LsimContext(ctx, sys, u, times, x0)
			}, err)
			if !floatsIdentical(got.T, want.T) || !denseIdentical(got.Y, want.Y) {
				t.Fatal("Lsim changed with context")
			}
		})
		if sys.IsContinuous() {
			continue
		}
		t.Run(tc.name+"/Simulate", func(t *testing.T) {
			drive := mat.DenseCopyOf(u.T())
			opts := &SimulateOpts{FinalState: true, Workspace: mat.NewVecDense(3, nil)}
			want, err := sys.Simulate(drive, x0, opts)
			if want == nil {
				t.Fatal(err)
			}
			got := checkResponseContext(t, func(ctx context.Context) (*Response, error) {
				return sys.SimulateContext(ctx, drive, x0, opts)
			}, err)
			if !denseIdentical(got.Y, want.Y) || !floatsIdentical(got.XFinal.RawVector().Data, want.XFinal.RawVector().Data) {
				t.Fatal("Simulate changed with context")
			}
		})
	}
}

func TestSimulateContextStopsStateUpdates(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{1}, []float64{1}, []float64{1}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mid := &responseCancelContext{Context: ctx, cancel: cancel, after: 12}
	opts := &SimulateOpts{Workspace: mat.NewVecDense(1, nil), FinalState: true}
	got, err := sys.SimulateContext(mid, simulateOnes(1, 1024), nil, opts)
	if got != nil || err != context.Canceled {
		t.Fatalf("mid-run cancellation returned %v, %v", got, err)
	}
	if x := opts.Workspace.AtVec(0); !(0 < x && x < 1023) {
		t.Fatalf("workspace state %g, want a partially advanced trajectory", x)
	}
}

func TestDescriptorResponseContext(t *testing.T) {
	const dt = 0.125
	sys, _ := index1Descriptor(t, dt, true)
	grid := makeTimeVector(513, dt)
	u := simulateOnes(2, len(grid))
	drive := mat.DenseCopyOf(u.T())
	t.Run("Step", func(t *testing.T) {
		want, err := Step(sys, 64)
		if want == nil {
			t.Fatal(err)
		}
		got := checkResponseContext(t, func(ctx context.Context) (*TimeResponse, error) {
			return StepContext(ctx, sys, 64)
		}, err)
		if !floatsIdentical(got.T, want.T) || !denseIdentical(got.Y, want.Y) {
			t.Fatal("reduced step response changed")
		}
	})
	t.Run("Lsim", func(t *testing.T) {
		want, err := Lsim(sys, drive, grid, nil)
		if want == nil {
			t.Fatal(err)
		}
		got := checkResponseContext(t, func(ctx context.Context) (*TimeResponse, error) {
			return LsimContext(ctx, sys, drive, grid, nil)
		}, err)
		if !floatsIdentical(got.T, want.T) || !denseIdentical(got.Y, want.Y) {
			t.Fatal("reduced input response changed")
		}
	})
	t.Run("Simulate", func(t *testing.T) {
		want, err := sys.Simulate(u, nil, nil)
		if want == nil {
			t.Fatal(err)
		}
		got := checkResponseContext(t, func(ctx context.Context) (*Response, error) {
			return sys.SimulateContext(ctx, u, nil, nil)
		}, err)
		if got.XFinal != nil || !denseIdentical(got.Y, want.Y) {
			t.Fatal("reduced simulation changed")
		}
	})
}

func TestSimulateContextDescriptorReplay(t *testing.T) {
	const steps = 513
	sys := underflowDescriptor(t, 0.25)
	sys.A.Set(0, 0, 0x1p360)
	sys.C.Set(0, 0, 1)
	u := mat.NewDense(1, steps, nil)
	for j := steps - 8; j < steps; j++ {
		u.Set(0, j, 1)
	}
	probe := &responseCancelContext{Context: t.Context()}
	got, err := sys.SimulateContext(probe, u, nil, nil)
	wantUnverified(t, "SimulateContext", got != nil, err)
	if y := got.Y.At(0, steps-1); y != 0x1p1016 {
		t.Fatalf("last replayed sample = %g, want 2^1016", y)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mid := &responseCancelContext{Context: ctx, cancel: cancel, after: probe.checks.Load() - 3}
	if r, err := sys.SimulateContext(mid, u, nil, nil); r != nil || err != context.Canceled {
		t.Fatalf("cancellation during replay returned %v, %v", r, err)
	}
}

func TestStepContextDelayCollocation(t *testing.T) {
	const rate, tau = 6400., .3137
	sys, err := NewFromSlices(1, 1, 1, []float64{-rate}, []float64{rate}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := sys.SetInternalDelay([]float64{tau}, scalar(1.18*rate), scalar(1), scalar(0), scalar(0), scalar(0)); err != nil {
		t.Fatal(err)
	}
	sys.InputDelay = []float64{.13331}
	sys.OutputDelay = []float64{.09281}
	want, err := Step(sys, 120)
	if err != nil {
		t.Fatal(err)
	}
	got := checkResponseContext(t, func(ctx context.Context) (*TimeResponse, error) { return StepContext(ctx, sys, 120) }, nil)
	if !slices.Equal(want.T, got.T) || !mat.Equal(want.Y, got.Y) {
		t.Fatal("context changed delay response")
	}
}

func TestDelayHistoryCancellation(t *testing.T) {
	const tau, dt, steps = .125, .00390625, 4097
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := sys.SetInternalDelay([]float64{tau}, scalar(.3), scalar(1), scalar(0), scalar(0), scalar(0)); err != nil {
		t.Fatal(err)
	}
	c, ok := historyChain(sys, tau, []int{0}, dt, steps, 1)
	if !ok || c.substeps == 0 {
		t.Fatal("history route unavailable")
	}
	y := mat.NewDense(1, steps, nil)
	parent, stop := context.WithCancel(t.Context())
	defer stop()
	ctx := &responseCancelContext{Context: parent, cancel: stop, after: 12}
	src := []chainSource{{dir: []float64{0, 1}, amp: []float64{1}}}
	if err := c.simulate(ctx, src, y, 0, []int{0}); err != context.Canceled || y.At(0, 1) == 0 || y.At(0, steps-1) != 0 {
		t.Fatalf("cancellation returned %v, response %.4g to %.4g", err, y.At(0, 1), y.At(0, steps-1))
	}
}
