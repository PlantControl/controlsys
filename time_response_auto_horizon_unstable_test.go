package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type autoHorizonSample struct {
	k    int
	want float64
}

func requireAutoHorizon(t *testing.T, api string, resp *TimeResponse, err error, wantLen int, wantT float64, samples []autoHorizonSample) {
	t.Helper()
	if err != nil {
		t.Fatalf("%s: %v", api, err)
	}
	requireFiniteOrNoResponse(t, api, resp, err)
	if len(resp.T) != wantLen {
		t.Fatalf("%s: %d samples, want %d", api, len(resp.T), wantLen)
	}
	if got := resp.T[len(resp.T)-1]; math.Abs(got-wantT) > 1e-12*wantT {
		t.Fatalf("%s: horizon %.17g, want %.17g", api, got, wantT)
	}
	for _, s := range samples {
		if got := resp.Y.At(0, s.k); math.Abs(got-s.want) > 1e-11*math.Abs(s.want) {
			t.Errorf("%s: y[%d] = %.17g, want %.17g", api, s.k, got, s.want)
		}
	}
}

// NVRLPD: A = [-0.005 0.3; 0 3]. The automatic horizon was 7/0.005 = 1400 s
// from the slow stable pole and overflowed (e^4200); it is now seven time
// constants of the unstable pole, 7/3 s, growth about e⁷. Wanted samples are
// the closed form C·e^{At}·x and its integral at 80 digits.
func TestStepAutoHorizonUnstableExplicit(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0.005, 0.3, 0, 3}),
		mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 1}),
		mat.NewDense(1, 1, []float64{0.5}), 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(sys, 0)
	requireAutoHorizon(t, "Step", resp, err, 141, 7.0/3, []autoHorizonSample{{70, 13.321021497126802}, {140, 404.2595743464729}})
	resp, err = Impulse(sys, 0)
	requireAutoHorizon(t, "Impulse", resp, err, 141, 7.0/3, []autoHorizonSample{{70, 37.316417800340403}, {140, 1207.0037316636201}})
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{1, -1}), 0)
	requireAutoHorizon(t, "Initial", resp, err, 141, 7.0/3, []autoHorizonSample{{70, -35.328050505298037}, {140, -1205.0269294136231}})

	if err := sys.SetDelay(mat.NewDense(1, 1, []float64{1})); err != nil {
		t.Fatal(err)
	}
	resp, err = Step(sys, 0)
	requireAutoHorizon(t, "Step with I/O delay 1", resp, err, 201, 7.0/3+1, []autoHorizonSample{{200, 404.2595743464729}})

	// The free response ignores input delays: Initial's horizon, like its
	// stable one, spans only the output delay.
	if err := sys.SetDelay(nil); err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{1, -1}), 0)
	requireAutoHorizon(t, "Initial with input delay 1", resp, err, 141, 7.0/3, []autoHorizonSample{{140, -1205.0269294136231}})
	if err := sys.SetOutputDelay([]float64{0.5}); err != nil {
		t.Fatal(err)
	}
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{1, -1}), 0)
	requireAutoHorizon(t, "Initial with input delay 1, output delay 0.5", resp, err, 171, 7.0/3+0.5, []autoHorizonSample{{170, -1205.0269294136231}})
}

// The horizon is seven time constants of the fastest-growing pole, whatever
// the stable or slower unstable poles; marginal poles (|Re s| ≤ 1e-10·|s|)
// keep the stable rule, and a slowly growing pole the 1e4 cap.
func TestStepAutoHorizonFastestGrowingPole(t *testing.T) {
	for _, c := range []struct {
		name    string
		n       int
		a, b, c []float64
		dt      float64
		wantLen int
		wantT   float64
	}{
		{"unstable poles 0.01 and 50", 2, []float64{0.01, 0, 0, 50}, []float64{1, 1}, []float64{1, 1}, 0, 141, 0.14},
		{"unstable poles 50 and 0.01", 2, []float64{50, 0, 0, 0.01}, []float64{1, 1}, []float64{1, 1}, 0, 141, 0.14},
		{"complex 0.1±10i beside -0.001", 3, []float64{0.1, 10, 0, -10, 0.1, 0, 0, 0, -0.001}, []float64{1, 0, 1}, []float64{1, 1, 1}, 0, 14002, 70},
		{"marginal 1e-11±i beside -0.01", 3, []float64{1e-11, 1, 0, -1, 1e-11, 0, 0, 0, -0.01}, []float64{1, 0, 1}, []float64{1, 1, 1}, 0, 14001, 700},
		{"growing 1e-9±i beside -0.01", 3, []float64{1e-9, 1, 0, -1, 1e-9, 0, 0, 0, -0.01}, []float64{1, 0, 1}, []float64{1, 1, 1}, 0, 100001, 1e4},
		{"discrete z 1.5 beside 0.999", 2, []float64{0.999, 0, 0, 1.5}, []float64{1, 1}, []float64{1, 1}, 0.1, 18, 1.7000000000000002},
	} {
		t.Run(c.name, func(t *testing.T) {
			sys, err := New(mat.NewDense(c.n, c.n, c.a), mat.NewDense(c.n, 1, c.b), mat.NewDense(1, c.n, c.c), mat.NewDense(1, 1, nil), c.dt)
			if err != nil {
				t.Fatal(err)
			}
			resp, err := Step(sys, 0)
			requireAutoHorizon(t, "Step", resp, err, c.wantLen, c.wantT, nil)
			resp, err = Impulse(sys, 0)
			requireAutoHorizon(t, "Impulse", resp, err, c.wantLen, c.wantT, nil)
			resp, err = Initial(sys, mat.NewVecDense(c.n, c.b), 0)
			requireAutoHorizon(t, "Initial", resp, err, c.wantLen, c.wantT, nil)
		})
	}
}

// Discrete y_k: step Σ_{j<k}(0.999^j + 1.5^j), impulse 0.999^{k-1} + 1.5^{k-1},
// free response from [1 1] 0.999^k + 1.5^k, at k = 17 (t = 1.7).
func TestStepAutoHorizonUnstableDiscrete(t *testing.T) {
	sys, err := New(mat.NewDense(2, 2, []float64{0.999, 0, 0, 1.5}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(sys, 0)
	requireAutoHorizon(t, "Step", resp, err, 18, 1.7000000000000002, []autoHorizonSample{{17, 1985.3871843400427}})
	resp, err = Impulse(sys, 0)
	requireAutoHorizon(t, "Impulse", resp, err, 18, 1.7000000000000002, []autoHorizonSample{{17, 657.82495501310473}})
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{1, 1}), 0)
	requireAutoHorizon(t, "Initial", resp, err, 18, 1.7000000000000002, []autoHorizonSample{{17, 986.2443886793075}})

	huge, err := New(mat.NewDense(2, 2, []float64{0.5, 0, 0, 1e40}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	resp, err = Step(huge, 0)
	requireOverflow(t, "Step z = 1e40 over the 10-sample floor", resp, err)
}

// A descriptor keeps the slowest-pole horizon (NVRLPD changed only explicit
// models; the descriptor default is VD7USZ): the repro model with E = 2I
// still takes 7/0.01 = 1400 s and overflows, as before, while the same
// dynamics as an explicit model take 7/1.5 s.
func TestStepAutoHorizonDescriptorUnchanged(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-0.01, 0.6, 0, 3})
	b := mat.NewDense(2, 1, []float64{2, 2})
	c := mat.NewDense(1, 2, []float64{1, 1})
	d := mat.NewDense(1, 1, []float64{0.5})
	desc, err := NewDescriptor(a, b, c, d, mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(desc, 0)
	requireOverflow(t, "descriptor Step", resp, err)
	resp, err = Impulse(desc, 0)
	requireOverflow(t, "descriptor Impulse", resp, err)
	resp, err = Step(desc, 7.0/1.5)
	requireFiniteOrNoResponse(t, "descriptor Step tFinal 7/1.5", resp, err)

	var ea mat.Dense
	ea.Scale(0.5, a)
	var eb mat.Dense
	eb.Scale(0.5, b)
	explicit, err := New(&ea, &eb, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err = Step(explicit, 0)
	requireAutoHorizon(t, "explicit Step", resp, err, 141, 7.0/1.5, nil)
}

// Census row exidel/110 (NVRLPD, literal from arm64): IsStable decides the
// delay model stable, while Poles (the zero-delay approximation) has the
// growing pair 0.037±1.378i. A model with internal delays keeps the
// slowest-pole horizon, 7/1.379 + τ = 6.418 s, rather than 7/0.037 s.
func TestStepAutoHorizonInternalDelayUnchanged(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0.62693460362223286, 2.6302545316929882, -1.0872940460014888, 0.65697572371037261}),
		mat.NewDense(2, 1, []float64{-0.24301215824403471, 1.0092594083583706}),
		mat.NewDense(1, 2, []float64{-0.19462373663045185, 0.71225909826146716}),
		mat.NewDense(1, 1, []float64{-1.251220421741881}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1.3398131751811928},
		mat.NewDense(2, 1, []float64{-0.045738458508430599, -0.26900079654528319}),
		mat.NewDense(1, 2, []float64{-0.8044494332962443, -0.025966637135286283}),
		mat.NewDense(1, 1, []float64{-0.05027136723782355}),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	if stable, err := sys.IsStable(); err != nil || !stable {
		t.Fatalf("IsStable = %v, %v; want true", stable, err)
	}
	resp, err := Step(sys, 0)
	requireAutoHorizon(t, "Step", resp, err, 178, 6.4183022211791858, nil)
	resp, err = Impulse(sys, 0)
	requireAutoHorizon(t, "Impulse", resp, err, 178, 6.4183022211791858, nil)
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{1, -1}), 0)
	requireAutoHorizon(t, "Initial", resp, err, 178, 6.4183022211791858, nil)
}

// ModelArray.Step on the automatic horizon returns each model's own Step,
// the unstable one finite; StepInfoForSystem still stops an unstable model
// at its stability gate.
func TestStepAutoHorizonUnstableCallers(t *testing.T) {
	unstable, err := New(
		mat.NewDense(2, 2, []float64{-0.005, 0.3, 0, 3}),
		mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 1}),
		mat.NewDense(1, 1, []float64{0.5}), 0)
	if err != nil {
		t.Fatal(err)
	}
	stable, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	arr, err := NewModelArray([]int{2}, []*System{stable, unstable})
	if err != nil {
		t.Fatal(err)
	}
	out, err := arr.Step(0)
	if err != nil {
		t.Fatalf("ModelArray.Step: %v", err)
	}
	for i, sys := range []*System{stable, unstable} {
		want, err := Step(sys, 0)
		if err != nil {
			t.Fatal(err)
		}
		got := out.responses[i]
		if !bitsEqualDense(mat.NewDense(1, len(got.T), got.T), mat.NewDense(1, len(want.T), want.T)) || !bitsEqualDense(got.Y, want.Y) {
			t.Errorf("model %d: ModelArray.Step differs from Step", i)
		}
	}
	requireAutoHorizon(t, "ModelArray.Step unstable", out.responses[1], nil, 141, 7.0/3, []autoHorizonSample{{140, 404.2595743464729}})
	if info, err := StepInfoForSystem(unstable, 0, nil); !errors.Is(err, ErrUnstable) || info != nil {
		t.Errorf("StepInfoForSystem = %v, %v; want nil, ErrUnstable", info, err)
	}
}
