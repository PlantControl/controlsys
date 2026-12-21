package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestBandwidthSubnormalDC(t *testing.T) {
	pole := math.Sqrt(math.Pow(10, 0.3) - 1)
	level := 4 * math.Pow(10, -0.3)
	for _, tc := range []struct{ a, b, c, d, dt, want float64 }{
		{-1, 0x1p-1026, 1, 0, 0, pole},
		{-1, 1, 0x1p-1026, 0, 0, pole},
		{-1, 0x1p-537, 0x1p-537, 0, 0, pole},
		{-3, 0x1p-1073, 1, 0, 0, 3 * pole},
		{-1, 0x1p-1072, 1, 0x1p-1072, 0, math.Sqrt((4 - level) / (level - 1))},
		{.5, 1, 0x1p-1074, 0, .25, 4 * math.Acos(1.25-.25*math.Pow(10, .3))},
	} {
		sys, err := NewFromSlices(1, 1, 1, []float64{tc.a}, []float64{tc.b}, []float64{tc.c}, []float64{tc.d}, tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		w, err := Bandwidth(sys, 0)
		if err != nil || !(math.Abs(w/tc.want-1) < 1e-9) {
			t.Errorf("%+v: bandwidth %v, %v", tc, w, err)
		}
		if sys.B.At(0, 0) != tc.b || sys.C.At(0, 0) != tc.c || sys.D.At(0, 0) != tc.d {
			t.Fatal("Bandwidth changed the input system")
		}
	}
}

func TestBandwidthScanExtremeFrequencies(t *testing.T) {
	for _, p := range []float64{0x1p-600, 0x1p600} {
		sys, err := NewFromSlices(1, 1, 1, []float64{-p}, []float64{p}, []float64{1}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		r, err := newRationalLoop(sys)
		if err != nil {
			t.Fatal(err)
		}
		w := r.gainDropScan(1/math.Sqrt2, 1, p/4, 4*p)
		if !(math.Abs(w/p-1) < 1e-10) {
			t.Errorf("scan returned %g, want %g", w, p)
		}
	}
}

// An unverified DC gain fixes the reference level at the returned value.
func TestBandwidthSubnormalReference(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-3}, []float64{0x1p-1072}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	w, err := bandwidth(sys, 0x1p-1074, -3, false)
	want := math.Sqrt(16*math.Pow(10, .3) - 9)
	if err != nil || !(math.Abs(w/want-1) < 1e-9) {
		t.Fatalf("bandwidth %v, %v, want %g", w, err, want)
	}
}

func TestBandwidthSubnormalInternalDelay(t *testing.T) {
	const s = 0x1p-1038
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	for _, input := range []bool{false, true} {
		b, c, b2, c2, d12, d21 := 1., 0., 0., 1., float64(s), 0.
		if input {
			b, c, b2, c2, d12, d21 = c, b, c2, b2, d21, d12
		}
		sys, err := New(scalar(-1), scalar(b), scalar(c), scalar(0), 0)
		if err != nil {
			t.Fatal(err)
		}
		err = sys.SetInternalDelay([]float64{0.125}, scalar(b2), scalar(c2), scalar(d12), scalar(d21), scalar(0))
		if err != nil {
			t.Fatal(err)
		}
		// Delaying either port changes phase only.
		w, err := Bandwidth(sys, 0)
		want := math.Sqrt(math.Pow(10, .3) - 1)
		if err != nil || !(math.Abs(w/want-1) < 1e-8) {
			t.Errorf("input=%v: bandwidth %g, %v, want %g", input, w, err, want)
		}
		if sys.LFT.D12.At(0, 0) != d12 || sys.LFT.D21.At(0, 0) != d21 {
			t.Fatal("Bandwidth changed the delay channels")
		}
	}
}

func TestBandwidthSubnormalHeadroom(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{math.MaxFloat64}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bandwidth(sys, math.SmallestNonzeroFloat64, -3, false); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("unrepresentable rescaling returned %v", err)
	}
}

func TestBandwidthScanZeroStart(t *testing.T) {
	// G(z) = 2⁻¹⁰⁷⁴ (z + 1/2)/(z − 1/2) has DC gain 3·2⁻¹⁰⁷⁴.
	sys, err := NewFromSlices(1, 1, 1, []float64{.5}, []float64{0x1p-537}, []float64{0x1p-537}, []float64{0x1p-1074}, .25)
	if err != nil {
		t.Fatal(err)
	}
	level := 9 * math.Pow(10, -.3)
	want := 4 * math.Acos(1.25*(level-1)/(level+1))
	w, err := Bandwidth(sys, 0)
	if err != nil || !(math.Abs(w/want-1) < 1e-9) {
		t.Fatalf("bandwidth %g, %v, want %g", w, err, want)
	}

	sys, err = NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := newRationalLoop(sys)
	if err != nil {
		t.Fatal(err)
	}
	w = r.gainDropScan(.5, 1, 0, 0x1p-1070)
	if !math.IsInf(w, 1) || r.eval.ddSolves == 0 || r.eval.ddSolves > 16 {
		t.Fatalf("scan to 16 subnormal steps returned %g in %d solves", w, r.eval.ddSolves)
	}
}

func TestBandwidthLargeUnits(t *testing.T) {
	const gain = 0x1p1000
	want := math.Sqrt(math.Pow(10, .3) - 1)
	for _, b := range []float64{1, 0x1p500, gain} {
		sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{b}, []float64{gain / b}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		w, err := Bandwidth(sys, 0)
		if err != nil || !(math.Abs(w/want-1) < 1e-9) {
			t.Errorf("B=%g bandwidth %g, %v, want %g", b, w, err, want)
		}
		if sys.B.At(0, 0) != b || sys.C.At(0, 0) != gain/b {
			t.Fatal("Bandwidth changed the input system")
		}
		sys.D.Set(0, 0, math.SmallestNonzeroFloat64)
		s, dc, err := bandwidthUnits(sys, gain, true)
		if err != nil || s != sys || dc != gain {
			t.Errorf("discarded a subnormal direct term for B=%g", b)
		}
	}
}
