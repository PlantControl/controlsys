package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDescriptorDiscreteHiddenGrowth(t *testing.T) {
	// E⁻¹B = (1,3)ᵀ is a 3/4 eigenvector. The other mode doubles each step.
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-5.25, 3.25, 4.5, -.5}),
		mat.NewDense(2, 1, []float64{6, 4}),
		mat.NewDense(1, 2, []float64{1, 0}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{0, 2, 4, 0}), 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		run  func(*System, float64) (*TimeResponse, error)
		want func(int) float64
	}{
		{"Step", Step, func(k int) float64 { return 4 * (1 - math.Pow(.75, float64(k))) }},
		{"Impulse", Impulse, func(k int) float64 {
			if k == 0 {
				return 0
			}
			return math.Pow(.75, float64(k-1))
		}},
	} {
		for _, end := range []int{10, 99} {
			r, err := tc.run(s, float64(end))
			if r == nil || len(r.T) != end+1 || !allFiniteDense(r.Y) || err != nil && (end == 10 || !errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatalf("%s at %d: response %t, err %v", tc.name, end, r != nil, err)
			}
			if err != nil {
				continue
			}
			peak := 0.
			for k, v := range r.Y.RawRowView(0) {
				want := tc.want(k)
				peak = math.Max(peak, math.Abs(want))
				if math.Abs(v-want) > 1e-7*peak {
					t.Errorf("%s at %d: sample %d = %g, want %g or accuracy warning", tc.name, end, k, v, want)
					break
				}
			}
		}
	}
}

func TestDescriptorReplayResolvesEarlySamples(t *testing.T) {
	// The 256 mode hides an earlier loss in the first row. The direct
	// second output dominates both rows if they share a peak.
	s, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-5.25, 3.25, 0, 4.5, -.5, 0, 0, 0, 2048}),
		mat.NewDense(3, 1, []float64{6, 4, 0x1p-697}),
		mat.NewDense(2, 3, []float64{1, 0, 1, 0, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 1e32}),
		mat.NewDense(3, 3, []float64{0, 2, 0, 4, 0, 0, 0, 0, 8}), 1)
	if err != nil {
		t.Fatal(err)
	}
	r, err := Step(s, 99)
	if r == nil || len(r.T) != 100 || !allFiniteDense(r.Y) || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("response %t, err %v", r != nil, err)
	}
	if err == nil {
		for k, v := range r.Y.RawRowView(0) {
			want := 4*(1-math.Pow(.75, float64(k))) + math.Ldexp(math.Pow(256, float64(k))-1, -700)/255
			if math.Abs(v-want) > 1e-7*want {
				t.Fatalf("sample %d = %g, want %g or accuracy warning", k, v, want)
			}
		}
	}
}

func TestDescriptorStepCancellingDC(t *testing.T) {
	// The step tends to x = (1,0)ᵀ. Its second component is a difference
	// of exponentials, so the zero DC gain cannot certify the transient.
	for _, k := range []float64{8, 1 << 44} {
		s, err := NewDescriptor(
			mat.NewDense(2, 2, []float64{4 * k, -4*k - 2, -4*k - 4, 4 * k}),
			mat.NewDense(2, 1, []float64{-4 * k, 4*k + 4}),
			mat.NewDense(1, 2, []float64{0, 1}),
			mat.NewDense(1, 1, nil),
			mat.NewDense(2, 2, []float64{0, 2, 4, 0}), 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, end := range []float64{0, 7} {
			r, err := Step(s, end)
			if r == nil || len(r.T) < 2 || !allFiniteDense(r.Y) || err != nil && (k == 8 || !errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatalf("k=%g end=%g: response %t, err %v", k, end, r != nil, err)
			}
			if err != nil {
				continue
			}
			worst, peak := 0., 0.
			for i, x := range r.T {
				want := 2.0 / 3 * (math.Exp(-(1+3*k)*x) - math.Exp(-x))
				peak = math.Max(peak, math.Abs(want))
				worst = math.Max(worst, math.Abs(r.Y.At(0, i)-want))
			}
			if worst > 1e-7*peak {
				t.Errorf("k=%g end=%g: error %g at peak %g without accuracy warning", k, end, worst, peak)
			}
		}
	}
}
