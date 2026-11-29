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
	requireAutoHorizon(t, "Step with input delay 1", resp, err, 201, 7.0/3+1, []autoHorizonSample{{200, 404.2595743464729}})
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

// Census row desc/201 (5EKNHC): the reduced model's unstable poles are
// 0.0054 and 2.58 rad/s; the horizon is 7/2.58 s, no longer 7/0.0054.
func TestStepAutoHorizonUnstableDescriptor(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(4, 4, []float64{0.30531923614101975, 0.5893103783680249, -0.7237386800118472, 0.4980908890943772, -0.6666832788317991, 0.8831214977180099, -0.7484070048945094, 1.8277980199835273, -0.5473678931105155, -0.1387701688126084, -1.401576730159471, -1.7330186849089708, 0.10366324071425707, -0.14813287506702427, 0.5302419639512178, 0.18315084124582867}),
		mat.NewDense(4, 1, []float64{-0.9743926569825044, 1.911406753652208, -0.283478613863633, 1.0041763300948245}),
		mat.NewDense(1, 4, []float64{1.7283752819217106, 0.11424472155635353, 1.6403029671956275, 0.051240803064873434}),
		mat.NewDense(1, 1, []float64{0.35644397692457397}),
		mat.NewDense(4, 4, []float64{0.06989853715238017, -0.05216100459747966, -0.11320073375696321, 0.2883878414371537, 0.43624312034277163, -0.8869516647809851, -0.43524462087751126, 0.6148241628269207, 0.03762325120255357, -0.6876229063779306, -0.0267931057749995, -0.5453316614406385, 0.4010035667638762, 0.4684066560743674, 0.36398363113570514, -0.09008158842834013}),
		0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(sys, 0)
	requireAutoHorizon(t, "Step", resp, err, 141, 2.7116291507153831, nil)
	resp, err = Impulse(sys, 0)
	requireAutoHorizon(t, "Impulse", resp, err, 141, 2.7116291507153831, nil)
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

// Census row stfr/534 (NVRLPD, literal from arm64; Poles and IsStable miss
// the in-floor unstable mode, FWIAFU): Step simulates a zero-state form that
// keeps an unstable mode near 8.5e14 rad/s, so the automatic horizon is
// about 8e-15 s. Step stays finite; StepInfoForSystem returns ErrUnstable
// and no metrics rather than metrics of a window that never settles.
func TestStepInfoForSystemSimulatedUnstableMode(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-0.23807633981043536, 0.6111109106280006, -0.35356680200412194, 0.34810203756683056, -0.052194082807742209, 0.90382314976362177, 0.19810897889938228, 0.22023658459697826, -0.27937543633478357}),
		mat.NewDense(3, 1, []float64{-0.89897013073261733, -0.25945611151363579, 1.5374983685565751}),
		mat.NewDense(1, 3, []float64{0.055291382716266269, -0.022495341803304009, 0.066971968481427877}),
		mat.NewDense(1, 1, []float64{1.6857835435434758}),
		mat.NewDense(3, 3, []float64{0.31098149480713394, -0.58539446537592199, 0.13682504839950976, -0.22804128927463865, 0.5754557540712838, -0.3440523420146922, -0.39885023664757169, 0.26526998601180435, 0.63396721938300404}),
		0)
	if err != nil {
		t.Fatal(err)
	}
	if stable, err := sys.IsStable(); err != nil || !stable {
		t.Skipf("IsStable = %v, %v: this arch sees the unstable mode", stable, err)
	}
	resp, err := Step(sys, 0)
	requireFiniteOrNoResponse(t, "Step", resp, err)
	if resp != nil && resp.T[len(resp.T)-1] > 1e-12 {
		t.Errorf("Step horizon %g, want that of the simulated unstable mode (about 8e-15)", resp.T[len(resp.T)-1])
	}
	if info, err := StepInfoForSystem(sys, 0, nil); !errors.Is(err, ErrUnstable) || info != nil {
		t.Errorf("StepInfoForSystem = %v, %v; want nil, ErrUnstable", info, err)
	}
	if _, err := StepInfoForSystem(sys, 1, nil); errors.Is(err, ErrUnstable) {
		t.Errorf("StepInfoForSystem(tFinal 1) = %v; the gate applies to the automatic horizon only", err)
	}
}
