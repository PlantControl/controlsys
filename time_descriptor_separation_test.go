package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestTimeFoldAlignedOutput(t *testing.T) {
	const dt = .1
	const rate = 0x1p52
	s, err := New(mat.NewDense(1, 1, []float64{-rate}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	x := mat.NewVecDense(1, []float64{1})
	ts := make([]float64, 6)
	for i := range ts {
		ts[i] = float64(i) * dt
	}
	u := mat.NewDense(len(ts), 1, nil)
	for _, tc := range []struct{ tau, arrival float64 }{{.3, 1}, {math.Nextafter(.3, 0), 1}, {.3 - 1e-6, 0}} {
		tau := tc.tau
		s.OutputDelay = []float64{tau}
		r, err := Lsim(s, u, ts, x)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range r.Y.RawRowView(0) {
			want := 0.
			if i == 3 {
				want = tc.arrival
			}
			if v != want {
				t.Errorf("tau=%g k=%d: got %g, want %g", tau, i, v, want)
			}
		}
	}
}

// A = E·F and B = -A·e₁ with F = [-1-k,k; 2k,-1-2k]. The slow
// input is bounded even though both entries of B grow with k.
func TestTimeFoldSmallDrive(t *testing.T) {
	const k = 0x1p20
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-k - 3, k - 1, 5*k - 1, -5*k - 3}),
		mat.NewDense(2, 1, []float64{k + 3, 1 - 5*k}),
		mat.NewDense(1, 2, []float64{0, 1}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{3, 1, 1, 3}), 0)
	if err != nil {
		t.Fatal(err)
	}
	ts := []float64{0, .125, .25, .375, .5}
	u := mat.NewDense(len(ts), 1, []float64{1, 1, 1, 1, 1})
	r, err := Lsim(s, u, ts, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range ts {
		want := 2. / 3 * (math.Exp(-(1+3*k)*x) - math.Exp(-x))
		if v := r.Y.At(0, i); !(math.Abs(v-want) <= 1e-10) {
			t.Errorf("sample %d = %g, want %g", i, v, want)
		}
	}
}
