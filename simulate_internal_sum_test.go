package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func delaySumSystem(t *testing.T, a, b, c, d, b2, c2, d12, d21, d22 float64) *System {
	t.Helper()
	block := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	s, err := New(block(a), block(b), block(c), block(d), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetInternalDelay([]float64{1}, block(b2), block(c2), block(d12), block(d21), block(d22)); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestSimulateInternalDelayOutputSum(t *testing.T) {
	const h = 0x1p80
	u := mat.NewDense(1, 2, []float64{1, 1})
	ref := delaySumSystem(t, 0, 0, 1, 1, 0, 0, 0, 1, 0)
	want, err := ref.Simulate(u, nil, nil)
	if err != nil || want == nil || !mat.Equal(want.Y, u) {
		t.Fatalf("reference: %v, %v", want, err)
	}
	for _, gain := range []float64{h, -h} {
		s := delaySumSystem(t, 0, gain, 1, 1, 0, 0, -gain, 1, 0)
		r, err := s.Simulate(u, nil, nil)
		if err != nil || r == nil || !mat.Equal(r.Y, want.Y) {
			t.Fatalf("gain=%g: %v, %v", gain, r, err)
		}
	}
}

func TestSimulateInternalDelaySignalSum(t *testing.T) {
	// z[1] = 2^80 + 1 - 2^80 reaches the output one sample later.
	const h = 0x1p80
	s := delaySumSystem(t, 0, h, 0, 0, 0, 1, 1, 1, -h)
	u := mat.NewDense(1, 3, []float64{1, 1, 0})
	r, err := s.Simulate(u, nil, nil)
	if err != nil || r == nil || !mat.Equal(r.Y, mat.NewDense(1, 3, []float64{0, 1, 1})) {
		t.Fatalf("delay signal: %v, %v", r, err)
	}
}

func TestSimulateInternalDelayStateSum(t *testing.T) {
	// x[1] = 1, x[2] = 2^80 + 1 - 2^80.
	const h = 0x1p80
	s := delaySumSystem(t, h, 1, 1, 0, -h, 0, 0, 1, 0)
	u := mat.NewDense(1, 3, []float64{1, 1, 1})
	r, err := s.Simulate(u, nil, &SimulateOpts{FinalState: true})
	if err != nil || r == nil || !mat.Equal(r.Y, mat.NewDense(1, 3, []float64{0, 1, 1})) ||
		r.XFinal == nil || r.XFinal.AtVec(0) != 1 {
		t.Fatalf("delayed state: %v, %v", r, err)
	}
}

func TestSimulateInternalDelayMixedRows(t *testing.T) {
	const h = 0x1p80
	s, err := New(
		mat.NewDense(2, 2, []float64{0, 1, 0, 0}),
		mat.NewDense(2, 2, []float64{h, 0, 0, 0}),
		mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		mat.NewDense(2, 2, []float64{0, 3, 0, 2}), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetInternalDelay([]float64{1, 2}, mat.NewDense(2, 2, nil), mat.NewDense(2, 2, nil),
		mat.NewDense(2, 2, []float64{-h, 0, 0, 1}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(2, 4, []float64{1, 1, 0, 0, 2, 3, 4, 0}).Slice(0, 2, 0, 3).(*mat.Dense)
	r, err := s.Simulate(u, nil, nil)
	want := mat.NewDense(2, 3, []float64{6, 9, 12, 4, 6, 10})
	if err != nil || r == nil || !mat.Equal(r.Y, want) {
		t.Fatalf("mixed rows: %v, %v", r, err)
	}
}

func TestSimulateInternalDelayProductResidual(t *testing.T) {
	// The cancelling products also have opposite rounding errors ±2^96.
	const q, h = 1 + 0x1p-52, 0x1p200
	s := delaySumSystem(t, 0, h*q, q, 1, 0, 0, -h*q, q, 0)
	u := simulateOnes(1, 2)
	r, err := s.Simulate(u, nil, nil)
	if err != nil || r == nil || !mat.Equal(r.Y, u) {
		t.Fatalf("product residuals: %v, %v", r, err)
	}
}

func TestSimulateInternalDelayIntermediateOverflow(t *testing.T) {
	const h = 0x1p1023
	s := delaySumSystem(t, 0, h, 1, h, 0, 0, -h, 1, 0)
	u := simulateOnes(1, 2)
	r, err := s.Simulate(u, nil, nil)
	if err != nil || r == nil || !mat.Equal(r.Y, mat.NewDense(1, 2, []float64{h, h})) {
		t.Fatalf("intermediate overflow: %v, %v", r, err)
	}
	s.LFT.D12.Set(0, 0, 0)
	r, err = s.Simulate(u, nil, nil)
	requireSimulateOverflow(t, "uncancelled 2^1024", r, err)
}
