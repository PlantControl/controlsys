package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorStepGridMissesTransient(t *testing.T) {
	const a = 0x1p34
	sys := zpkDescriptorCase(t, 3, 1, 1,
		[]float64{-2 * a, 0, 2, 0, -8 * a, 4, 0, 0, -8},
		[]float64{2, 0, 0, 0, 4, 0, 0, 0, 8},
		[]float64{2 * a, 8 * a, 0}, []float64{1, -1, 1}, []float64{0}, 0)
	// y(t) = exp(-2at) - exp(-at). The unforced third state sets the horizon.
	resp, err := Step(sys, 0)
	if resp == nil || len(resp.T) != autoMaxSamples || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("capped grid: response %t, err %v", resp != nil, err)
	}
	if last := resp.T[len(resp.T)-1]; math.Abs(last-7) > 1e-8 {
		t.Fatalf("changed slow horizon to %g", last)
	}
	fine, err := Step(sys, 8/a)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range fine.Y.RawRowView(0) {
		x := math.Exp(-a * fine.T[i])
		if !(math.Abs(v-(x*x-x)) < 1e-9) {
			t.Fatalf("sample %d: got %g, want %g", i, v, x*x-x)
		}
	}
	sys.D.Set(0, 0, 1)
	if _, err := Step(sys, 0); err != nil {
		t.Fatalf("visible response: %v", err)
	}
}

func TestDescriptorReducedResponseAccuracy(t *testing.T) {
	// Eliminate the algebraic state, then evaluate the three dynamic states
	// at 156 decimal digits by a matrix series (CT) or direct iteration (DT).
	cases := []struct {
		name                     string
		sys                      *System
		end, step, impulse, peak float64
	}{
		{"continuous", zpkDescriptorCase(t, 4, 1, 1,
			[]float64{
				1.088634973404825, 0.11940693986435562, 1.223852205424751, 0,
				0.8736493770701877, -0.4214164282029301, 0.6280588522233534, 0,
				-0.14774038711183365, 0.924306196417435, 2.8124360676605558, 0,
				0, 0, 0, -1,
			},
			[]float64{
				1, 0, 0, 0,
				0, 1, 0, 0,
				0, 0, 1, 0,
				0, 0, 0, 0,
			},
			[]float64{
				-0.0015669314796592272, -0.011258776525705177, 0.0030973854266080326, 0.125,
			},
			[]float64{
				-2.6174321776836647, 0.6172469068371582, -1.5210916069427665, -1,
			},
			[]float64{
				0,
			},
			0), 15, 82.3640190355688, 250.49230006745938, 250.5},
		{"discrete", zpkDescriptorCase(t, 4, 1, 1,
			[]float64{
				-1.0826370503581335, -2.3006955655798484, -0.0000320009055385416, 2.185350783127008e-7,
				-0.09495180626659087, 0.6231050191362265, -0.00003351727471576977, 0,
				-4756.209295137483, -165483.13136269533, 1.1086184766506186, 0,
				1.125, 0, 0, -1,
			},
			[]float64{
				1, 0, 0, 0,
				0, 1, 0, 0,
				0, 0, 1, 0,
				0, 0, 0, 0,
			},
			[]float64{
				8.339778580083207, -0.8196981879724597, -54680.07484456274, -1.375,
			},
			[]float64{
				111233.08955244222, -1715971.6549643087, -17.54155785577612, -1.75,
			},
			[]float64{
				0,
			},
			0.1), 1.6, 2004827.9981592423, -3303.5198372371906, 3293398},
	}
	for _, tc := range cases {
		for i, run := range []func(*System, float64) (*TimeResponse, error){Step, Impulse} {
			resp, err := run(tc.sys, tc.end)
			if resp == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || !allFiniteDense(resp.Y) {
				t.Fatalf("%s response %d: %v", tc.name, i, err)
			}
			want := []float64{tc.step, tc.impulse}[i]
			if got := resp.Y.RawRowView(0)[len(resp.T)-1]; err == nil && math.Abs(got-want) > 1e-7*tc.peak {
				t.Errorf("%s response %d: got %g, want %g or accuracy warning", tc.name, i, got, want)
			}
		}
	}
}

func TestDescriptorResponseOutsideRankFloor(t *testing.T) {
	sys := zpkDescriptorCase(t, 3, 1, 1,
		[]float64{
			-1.313140699541095, 0.1110855762298356, 0.4298436775241777,
			-1.023072677689042, -0.05114356638427832, -1.5359103508465153,
			-0.9497547382153722, 0.24485515306782132, -0.6093091625153476,
		},
		[]float64{
			0.3155167447432126, 0.5201526643861102, -0.054551169497136856,
			0.027005272476122135, 0.4847943979449652, -0.01047651894562642,
			0.5121300764176241, -0.05803905584067539, -0.07664244632669341,
		},
		[]float64{
			1.3255155945573147, -1.0814672174607347, 0.2070940108809521,
		},
		[]float64{
			-0.8075207475324484, -0.30879189568188087, -1.681296489022787,
		},
		[]float64{
			0.4023583978605384,
		},
		0.1)
	if !exactMATLABFullRank(t, sys.E) {
		t.Fatal("expected E above the rank floor")
	}
	for i, run := range []func(*System, float64) (*TimeResponse, error){Step, Impulse} {
		resp, err := run(sys, 0)
		if resp == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || !allFiniteDense(resp.Y) {
			t.Fatalf("response %d: %v", i, err)
		}
		if got := resp.Y.At(0, 0); err == nil && math.Abs(got-sys.D.At(0, 0)) > 1e-7 {
			t.Errorf("response %d: algebraic feedthrough %g outside rank floor", i, got)
		}
	}
}

func TestDescriptorResponseReplayCancellation(t *testing.T) {
	for _, dt := range []float64{0, 1} {
		// G(s) = 2 + 3/(s+0.5), with a cancelled unstable pole.
		sys := zpkDescriptorCase(t, 3, 1, 1,
			[]float64{-0.5, 0, 1, 2, 3, 0, 0, 0, -1},
			[]float64{1, 0, 0, 0, 1, 0, 0, 0, 0},
			[]float64{0, 1, 1}, []float64{3, 0, 1}, []float64{1}, dt)
		n := 201
		if dt == 0 {
			n = 151
		}
		for _, kind := range []standardInputResponse{stepResponse, impulseResponse} {
			y := make([]float64, n)
			for k := range y {
				x := math.Exp(-0.5 * float64(k))
				if dt == 0 {
					y[k] = 3 * x
					if kind == stepResponse {
						y[k] = 2 + 6*(1-x)
					}
				} else if kind == stepResponse {
					y[k] = 2 + 2*(1-math.Pow(-0.5, float64(k)))
				} else if k == 0 {
					y[k] = 2
				} else {
					y[k] = 3 * math.Pow(-0.5, float64(k-1))
				}
			}
			resp := &TimeResponse{T: makeTimeVector(n, 1), Y: mat.NewDense(1, n, y)}
			if descriptorReductionMismatch(sys, resp, kind) {
				t.Errorf("dt %g kind %d: accurate response rejected", dt, kind)
			}
			y[n-1] += 1e-4
			if !descriptorReductionMismatch(sys, resp, kind) {
				t.Errorf("dt %g kind %d: perturbed response accepted", dt, kind)
			}
		}
	}
}
