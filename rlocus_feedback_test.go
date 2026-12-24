package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestRootLocusLargeFeedback(t *testing.T) {
	for _, dt := range []float64{0, 0.125} {
		for _, d := range []float64{0, 0.25} {
			sys, err := New(mat.NewDense(2, 2, []float64{-1, 1, 0, -3}), mat.NewDense(2, 1, []float64{0x1p48, 0x1p48}), mat.NewDense(1, 2, []float64{0x1p52, 0x1p52}), mat.NewDense(1, 1, []float64{d}), dt)
			if err != nil {
				t.Fatal(err)
			}
			res, err := RootLocus(sys, []float64{10, 0, 0.1, -1, 1, 1, 0x1.5p-78})
			if err != nil {
				t.Fatal(err)
			}
			for k, g := range res.Gains {
				if g == 0 {
					checkFeedbackPoles(t, res, k, []complex128{-1, -3})
					continue
				}
				f := g / (1 + g*d) * 0x1p100
				// The characteristic polynomial is s² + (4+2f)s + 3+5f.
				large := -2 - f - math.Copysign(math.Sqrt(f*f-f+1), f)
				checkFeedbackPoles(t, res, k, []complex128{complex(large, 0), complex((3+5*f)/large, 0)})
			}
		}
	}
}

func TestRootLocusGradedFeedback(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-1.308206755660756, 2.4494927972032966e+153, 6.946038786310344e+137, 1.236546125884834e+61,
		-1.6738783385989387e-155, -1.1979911843779352, -1.785912868739941e-16, -1.2494641008462985e-93,
		1.655197940494054e-140, -5894702612035481, -0.8713851625889134, -8.688498399936407e-78,
		-9.405259374818967e-63, -2.566562369699927e+92, -5.334529183840426e+75, -2.0343313604849964})
	b := mat.NewDense(4, 1, []float64{1.384088621058651e-27, 2.7579783204728935e-181, 1.5949139727118958e-167, -1.004550926126928e-88})
	c := mat.NewDense(1, 4, []float64{1.5404192505671567e+56, 2.0275562718152164e+210, -1.093112565806239e+195, 7.552984479278345e+117})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := RootLocus(sys, []float64{0, 0.1, 1, 10})
	if err != nil {
		t.Fatal(err)
	}
	for i, g := range res.Gains {
		// High-precision solve after undoing the diagonal state scaling, exponents (-136,-647,-595,-340).
		if g == 0 {
			checkFeedbackPoles(t, res, i, []complex128{-1.9732195318233183e-18, -1.397224704827009, -1.4682534350552004, -2.5464363232303915})
			continue
		}
		checkFeedbackPoles(t, res, i, []complex128{-1.66369594182711, -2.546436323230392, 235.20073902715563, complex(g*3.766660660159857e27, 0)})
	}
}

func checkFeedbackPoles(t *testing.T, res *RootLocusResult, k int, want []complex128) {
	t.Helper()
	if len(res.Branches) != len(want) {
		t.Fatalf("got %d branches, want %d", len(res.Branches), len(want))
	}
	used := make([]bool, len(want))
	for _, w := range want {
		match := -1
		for i, b := range res.Branches {
			if !used[i] && cmplx.Abs(b[k]-w) <= 1e-12*cmplx.Abs(w) {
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
	got, err := RootLocus(sys, []float64{0x1p90})
	if err != nil {
		t.Fatal(err)
	}
	checkFeedbackPoles(t, got, 0, []complex128{-0x1p91, -2.5, -4, -4, 0})
}

func TestRootLocusComplexFeedback(t *testing.T) {
	sys, err := New(mat.NewDense(3, 3, []float64{-1, 1, 0, 0, -2, 3, 0, -3, -2}), mat.NewDense(3, 1, []float64{1, 0, 0}), mat.NewDense(1, 3, []float64{1, 0, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{0x1p90})
	if err != nil {
		t.Fatal(err)
	}
	checkFeedbackPoles(t, got, 0, []complex128{-0x1p90, -2 + 3i, -2 - 3i})
}

func TestRootLocusScaledFeedback(t *testing.T) {
	for _, e := range []int{570, -570, -536} {
		b := math.Ldexp(1, e)
		if e == -536 {
			b *= 1.25
		}
		a := mat.NewDense(2, 2, []float64{-1, 1, 0, -3})
		scale := 1.0
		if e < 0 {
			scale = 0x1p-200
			a.Scale(scale, a)
		}
		sys, err := New(a, mat.NewDense(2, 1, []float64{b, b}), mat.NewDense(1, 2, []float64{b, b}), mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		shift := 1000
		if e > 0 {
			shift = -1000
		}
		if e == -536 {
			shift = 932
		}
		k := math.Ldexp(1, shift)
		got, err := RootLocus(sys, []float64{0, k})
		if valueErr(err) != nil {
			t.Fatal(err)
		}
		checkFeedbackPoles(t, got, 0, []complex128{complex(-scale, 0), complex(-3*scale, 0)})
		if e > 0 {
			checkFeedbackPoles(t, got, 1, []complex128{-2.5, -0x1p141})
		} else {
			fast := -0x1p-139
			if e == -536 {
				fast *= 1.5625
			}
			checkFeedbackPoles(t, got, 1, []complex128{-2.5 * 0x1p-200, complex(fast, 0)})
		}
	}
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
	res, err := RootLocus(sys, []float64{0x1p23, 0x1p160})
	if err != nil {
		t.Fatal(err)
	}
	// In x = s+5/2 the polynomial is (x²−9/4)(x²−1/4) + K(2x²−3/2).
	for i, k := range res.Gains {
		u := 2*k - 2.5
		v := 1.5*k - 9.0/16
		large := (u + math.Sqrt(u*u+4*v)) / 2
		finite := math.Sqrt(v / large)
		checkFeedbackPoles(t, res, i, []complex128{
			complex(-2.5+finite, 0), complex(-2.5-finite, 0),
			complex(-2.5, math.Sqrt(large)), complex(-2.5, -math.Sqrt(large)),
		})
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

func TestRootLocusStiffFeedback(t *testing.T) {
	sys, err := NewFromSlices(2, 1, 1,
		[]float64{0.01656842602381674, 1.1552469943464234e179, 0, 3826722531642289},
		[]float64{101717199.07345898, -2.2412776396136275e-158},
		[]float64{-1.0727484781337071e-8, 7.539323076546219e171},
		[]float64{0.328838924956709}, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RootLocus(sys, []float64{.1, 1, 10})
	if err != nil {
		t.Fatal(err)
	}
	// The slow pole of the stored pencil is smaller than one ulp of the fast pole.
	checkFeedbackPoles(t, got, 0, []complex128{0.12246146850939019, 3843082275803327})
	checkFeedbackPoles(t, got, 1, []complex128{0.8165911892635684, 3953884040173780.5})
	checkFeedbackPoles(t, got, 2, []complex128{2.338845864216171, 4220756637361397.5})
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
	checkFeedbackPoles(t, got, 0, []complex128{complex(delta/fast, 0), complex(fast, 0)})
}
