package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func checkFeedbackPoles(t *testing.T, res *RootLocusResult, k int, want []complex128) {
	t.Helper()
	checkFeedbackPolesTol(t, res, k, want, 1e-12)
}

func checkFeedbackPolesTol(t *testing.T, res *RootLocusResult, k int, want []complex128, tol float64) {
	t.Helper()
	if len(res.Branches) != len(want) {
		t.Fatalf("got %d branches, want %d", len(res.Branches), len(want))
	}
	used := make([]bool, len(want))
	for _, w := range want {
		match := -1
		for i, b := range res.Branches {
			if !used[i] && cmplx.Abs(b[k]-w) <= tol*cmplx.Abs(w) {
				match = i
				break
			}
		}
		if match < 0 {
			t.Fatalf("K=%g: missing pole %v in %v", res.Gains[k], w, res.Branches)
		}
		used[match] = true
	}
}

func TestRootLocusRepeatedFeedback(t *testing.T) {
	sys, err := New(mat.NewDense(5, 5, []float64{
		-1, 1, 0, 0, 0,
		0, -3, 0, 0, 0,
		0, 0, -4, 1, 0,
		0, 0, 0, -4, 0,
		0, 0, 0, 0, 0,
	}), mat.NewDense(5, 1, []float64{1, 1, 0, 0, 0}), mat.NewDense(1, 5, []float64{1, 1, 0, 0, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{0x1p40})
	if err != nil {
		t.Fatal(err)
	}
	checkFeedbackPolesTol(t, got, 0, []complex128{-0x1p41, -2.5, -4, -4, 0}, 1e-6)
}

func TestRootLocusComplexFeedback(t *testing.T) {
	sys, err := New(mat.NewDense(3, 3, []float64{-1, 1, 0, 0, -2, 3, 0, -3, -2}), mat.NewDense(3, 1, []float64{1, 0, 0}), mat.NewDense(1, 3, []float64{1, 0, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{0x1p40})
	if err != nil {
		t.Fatal(err)
	}
	checkFeedbackPolesTol(t, got, 0, []complex128{-0x1p40, -2 + 3i, -2 - 3i}, 1e-6)
}

func TestRootLocusLimitFeedback(t *testing.T) {
	n := marginCountMaxOrder + 1
	a := mat.NewDense(n, n, nil)
	for i := range n {
		a.Set(i, i, -float64(i+1))
	}
	b, c := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range 2 {
		b.Set(i, 0, 1)
		c.Set(0, i, 1)
	}
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{0, 0x1p75})
	if got == nil || len(got.Branches) != n || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("order %d: got locus %v, error %v", n, got != nil, err)
	}
}
func TestRootLocusNearAlgebraicFeedback(t *testing.T) {
	sys, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{-0.1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{math.Nextafter(10, 0), 10, math.Nextafter(10, 11)})
	if err != nil {
		t.Fatal(err)
	}
	// Exact -1 - K/(1+K·D) for the stored D, which differs from -1/10.
	for i, w := range []complex128{-8.188362958855445e16, 1.8014398509481984e17, 4.289142502257616e16} {
		checkFeedbackPoles(t, got, i, []complex128{w})
	}
}

func TestRootLocusOffDiagonalFeedback(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-1, 0, 0, 0,
		0, -2, 0, 0,
		1, 0, -3, 0,
		0, 1, 0, -4,
	})
	b := mat.NewDense(4, 1, []float64{1, 1, 0, 0})
	c := mat.NewDense(1, 4, []float64{0, 0, 1, 1})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := RootLocus(sys, []float64{0x1p23, 0x1p40})
	if err != nil {
		t.Fatal(err)
	}
	// In x = s+5/2 the polynomial is (x²−9/4)(x²−1/4) + K(2x²−3/2).
	for i, k := range res.Gains {
		u := 2*k - 2.5
		v := 1.5*k - 9.0/16
		large := (u + math.Sqrt(u*u+4*v)) / 2
		finite := math.Sqrt(v / large)
		checkFeedbackPolesTol(t, res, i, []complex128{
			complex(-2.5+finite, 0), complex(-2.5-finite, 0),
			complex(-2.5, math.Sqrt(large)), complex(-2.5, -math.Sqrt(large)),
		}, 1e-6)
	}
}
func TestRootLocusCloseFeedback(t *testing.T) {
	sys, err := NewFromSlices(3, 1, 1, []float64{
		-2, 0, 0,
		0, -1, 1,
		0, 0x1p-120, -1,
	}, []float64{1, 0, 0}, []float64{1, 0, 0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{0x1p24})
	if err != nil {
		t.Fatal(err)
	}
	// The hidden poles −1 ± 2⁻⁶⁰ round to the same value.
	checkFeedbackPoles(t, got, 0, []complex128{-2 - 0x1p24, -1, -1})
}

func TestRootLocusWideFeedback(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := RootLocus(sys, []float64{-0x1p1023, 0x1p1023})
	if err != nil {
		t.Fatal(err)
	}
	if b := res.Branches[0]; b[0] != 0x1p1023 || b[1] != -0x1p1023 {
		t.Fatalf("got %v", b)
	}
}

func TestRootLocusSlowFeedback(t *testing.T) {
	const v = 32768.
	const delta = 1. / 256.
	sys, err := NewFromSlices(2, 1, 1,
		[]float64{-1, .125, 0, -2},
		[]float64{1, 1}, []float64{-v, 2.125*v - 2 + delta}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{1})
	if err != nil {
		t.Fatal(err)
	}
	// The closed-loop determinant is delta. Recover the slow pole from
	// the product to avoid losing it in the quadratic formula.
	const a = 1 + 1.125*v + delta
	fast := -.5 * (a + math.Sqrt(a*a-4*delta))
	checkFeedbackPolesTol(t, got, 0, []complex128{complex(delta/fast, 0), complex(fast, 0)}, 1e-3)
}
