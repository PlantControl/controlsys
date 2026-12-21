package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func minimalStaticLFT(t *testing.T, dt float64, tau, d12, d21, d22 []float64, keep int) (*System, *System) {
	t.Helper()
	q := len(tau)
	m := len(d21) / q
	sys, err := NewGain(mat.NewDense(1, m, nil), dt)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay(tau, nil, nil, mat.NewDense(1, q, d12),
		mat.NewDense(q, m, d21), mat.NewDense(q, q, d22)); err != nil {
		t.Fatal(err)
	}
	got, err := sys.MinimalLFT()
	if err != nil {
		t.Fatal(err)
	}
	if err := got.Validate(); err != nil {
		t.Fatal(err)
	}
	if n := got.internalDelayCount(); n != keep {
		t.Fatalf("got %d delays, want %d", n, keep)
	}
	return sys, got
}

func TestMinimalLFTDelayEquivalence(t *testing.T) {
	const h, l = 0x1p50, 0x1p-50
	pair, triple := []float64{1, 1}, []float64{1, 1, 2}
	for _, tc := range []struct {
		name               string
		tau, d12, d21, d22 []float64
		keep, input        int
		amp                float64
		want               []float64
	}{
		{"unequal feedback", pair, []float64{1, -1}, []float64{1, 1}, []float64{0, 0, 0, .5}, 2, 0, 1, []float64{0, 0, -.5}},
		{"equal feedback", pair, []float64{1, 2}, []float64{1, 2}, []float64{.5, 0, 0, .5}, 1, 0, 1, []float64{0, 5, 2.5}},
		{"weak input", pair, []float64{h, -h}, []float64{1, 0, 1, l}, nil, 2, 1, 1, []float64{0, -1, 0}},
		{"weak channel", []float64{1}, []float64{l}, []float64{l}, nil, 1, 0, h * h, []float64{0, 1}},
		{"weak feedback", pair, []float64{h, -h}, []float64{1, 1}, []float64{0, l, 0, 0}, 2, 0, 1, []float64{0, 0, 1}},
		{"outgoing", triple, []float64{0, 0, 1}, []float64{1, 2, 0}, []float64{0, 0, 0, 0, 0, 0, 1, 1, 0}, 2, 0, 1, []float64{0, 0, 0, 3}},
		{"incoming", triple, []float64{1, -1, 0}, []float64{1, 1, 1}, []float64{0, 0, 0, 0, 0, 1, 0, 0, 0}, 3, 0, 1, []float64{0, 0, 0, -1}},
		{"overflow", pair, []float64{math.MaxFloat64, math.MaxFloat64}, []float64{1, 1}, nil, 2, 0, .25, []float64{0, math.MaxFloat64 / 2}},
		{"rational ratio", pair, []float64{1, 3}, []float64{3, 9, 1, 3}, nil, 1, 1, 1, []float64{0, 18}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, reduced := minimalStaticLFT(t, 1, tc.tau, tc.d12, tc.d21, tc.d22, tc.keep)
			_, m, _ := sys.Dims()
			u := mat.NewDense(m, len(tc.want), nil)
			u.Set(tc.input, 0, tc.amp)
			want := mat.NewDense(1, len(tc.want), tc.want)
			for _, s := range []*System{sys, reduced} {
				r, err := s.Simulate(u, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				if !mat.Equal(r.Y, want) {
					t.Errorf("got %v, want %v", mat.Formatted(r.Y), tc.want)
				}
			}
		})
	}
}

func TestMinimalLFTRounding(t *testing.T) {
	const e = 0x1p-52
	pair := []float64{1, 1}
	minimalStaticLFT(t, 0, []float64{1, 1 + e}, []float64{1, -1}, []float64{1, 1}, nil, 2)
	minimalStaticLFT(t, 0, pair, []float64{1, -1}, []float64{1 + e, 1 + 2*e, 1, 1 + e}, nil, 2)
	minimalStaticLFT(t, 0, pair, []float64{0, math.SmallestNonzeroFloat64}, []float64{1, .5}, nil, 2)
	minimalStaticLFT(t, 0, []float64{1, 1, 2}, []float64{0, 0, 1}, []float64{1, 1, 0}, []float64{0, 0, 0, 0, 0, 0, 1, e / 2, 0}, 3)

	_, got := minimalStaticLFT(t, 0, []float64{1, 1, 1}, []float64{0x1p100, 1, -0x1p100}, []float64{1, 1, 1}, nil, 1)
	if v := got.LFT.D12.At(0, 0); v != 1 {
		t.Errorf("merged D12 = %g, want 1", v)
	}
}

func TestMinimalLFTWeakStateDrive(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{0}, []float64{0}, []float64{0}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1, 1}, mat.NewDense(1, 2, nil), mat.NewDense(2, 1, []float64{0, 0x1p-50}),
		mat.NewDense(1, 2, []float64{0x1p50, -0x1p50}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	got, err := sys.MinimalLFT()
	if err != nil {
		t.Fatal(err)
	}
	r, err := got.Simulate(mat.NewDense(1, 2, nil), mat.NewVecDense(1, []float64{1}), nil)
	if err != nil {
		t.Fatal(err)
	}
	if y := r.Y.At(0, 1); y != -1 {
		t.Errorf("y[1] = %g, want -1", y)
	}
}
