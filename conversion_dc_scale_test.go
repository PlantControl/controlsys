package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestC2DSlowTustinWeight(t *testing.T) {
	tf := &TransferFunc{Num: [][][]float64{{{0.1}}}, Den: [][]float64{{1, 0.001}}}
	x, err := tf.StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	opts := C2DOptions{Method: C2DMethodTustin}
	d, err := x.Sys.C2D(0.1, opts)
	if err != nil {
		t.Fatal(err)
	}
	dm, g, err := x.Sys.C2DMap(0.1, opts)
	if err != nil || g == nil {
		t.Fatalf("C2DMap: map %v, error %v", g, err)
	}
	for _, y := range []*System{d, dm} {
		if pole := y.A.At(0, 0); pole != 19999.0/20001 {
			t.Errorf("Tustin pole %.17g, want 19999/20001", pole)
		}
		gain, err := y.DCGain()
		if err != nil || !(math.Abs(gain.At(0, 0)-100) <= 1e-10) {
			t.Errorf("DC gain %v, error %v", gain, err)
		}
	}
}

func TestC2DUnresolvedDCAtLargeTimeScale(t *testing.T) {
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	for _, exp := range []int{-600, 0, 600} {
		k := math.Ldexp(17, exp-4)
		s := mustNew(t, scalar(-k), scalar(k), scalar(1), scalar(0), 0)
		b := newDCBar(s)
		if b.reason != "" || b.lu == nil {
			t.Fatalf("2^%d: no DC tolerance: %q", exp, b.reason)
		}
		const want = 48 * 0x1p-52
		if m := b.fullBar(0); !(math.Abs(m-want) <= 1e-14*want) || b.within(0, 1.0/16, 0) {
			t.Errorf("2^%d: DC tolerance %g, want %g", exp, m, want)
		}
		dt := math.Ldexp(1, -50-exp)
		o := C2DOptions{Method: C2DMethodTustin}
		d, err := s.C2D(dt, o)
		if d == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("2^%d: model %v, error %v", exp, d, err)
		}
		if err == nil {
			gain, e := d.DCGain()
			if e != nil || !(math.Abs(gain.At(0, 0)-1) <= want) {
				t.Errorf("2^%d: verified DC gain %v, error %v", exp, gain, e)
			}
		}
		m, g, mapErr := s.C2DMap(dt, o)
		if m == nil || g == nil || !mat.Equal(d.A, m.A) || errors.Is(err, ErrAccuracyUnverified) != errors.Is(mapErr, ErrAccuracyUnverified) || mapErr != nil && !errors.Is(mapErr, ErrAccuracyUnverified) {
			t.Errorf("2^%d: C2DMap gives %v with map %v, want C2D verdict %v", exp, mapErr, g, err)
		}
	}
}

func TestDCBarVectorNormRange(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	for _, tc := range []struct{ left, right, bar float64 }{
		{0x1p1023, 2 * eta, 12 * 0x1p-51},
		{0x1p-1020, 1.5 * 0x1p1023, 72},
	} {
		for _, swap := range []bool{false, true} {
			b, c := []float64{tc.left, 0}, []float64{tc.right, tc.right}
			if swap {
				b, c = c, b
			}
			s := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, b), mat.NewDense(1, 2, c), mat.NewDense(1, 1, nil), 0)
			q := newDCBar(s)
			if q.reason != "" || q.lu == nil {
				t.Fatalf("inputs %g %g, swap=%t: %q", tc.left, tc.right, swap, q.reason)
			}
			want := q.u * tc.bar
			if got := q.fullBar(0); !(math.Abs(got-want) <= want*1e-14) || q.within(0, want*25/24, 0) || !q.within(0, want*23/24, 0) {
				t.Errorf("inputs %g %g, swap=%t: bar %g, want %g", tc.left, tc.right, swap, got, want)
			}
		}
	}
}

func TestLFTDCBarReciprocalChannels(t *testing.T) {
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	for _, k := range []int{-600, 0, 600} {
		s := mustNew(t, scalar(-2), scalar(1), scalar(1), scalar(0), 0)
		if err := s.SetInternalDelay([]float64{1}, scalar(math.Ldexp(1, k)), scalar(math.Ldexp(1, -k)), scalar(0), scalar(0), scalar(0)); err != nil {
			t.Fatal(err)
		}
		g := newHoldGate(s)
		if g.err != nil || g.bar.reason != "" || len(g.bar.bar) != 1 {
			t.Fatalf("2^%d: %v, %q", k, g.err, g.bar.reason)
		}
		if got, want := g.bar.bar[0], 5*g.bar.u; got != want {
			t.Errorf("2^%d: bar %g want %g", k, got, want)
		}
	}
}

func TestZOHInputAboveTaylorCutoff(t *testing.T) {
	for _, k := range []int{0, 100, 900} {
		a := mat.NewDense(2, 2, []float64{0, 0, 0, -17})
		b := mat.NewDense(2, 1, []float64{1, math.Ldexp(1, k)})
		phi, g := zohAugmented(a, b, 1)
		v := g.At(0, 0) + math.Ldexp(g.At(1, 0), -k)
		if want := 1 - math.Expm1(-17)/17; !(math.Abs(v-want) < 1e-13) || !(math.Abs(phi.At(1, 1)-math.Exp(-17)) < 1e-19) {
			t.Errorf("2^%d: first sample %g, want %g, pole %g", k, v, want, phi.At(1, 1))
		}
	}
}

func TestDCBarSubnormalRHS(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	s := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0, -.75, -0x1p-600}), mat.NewDense(2, 1, []float64{eta, -eta}), mat.NewDense(1, 2, []float64{0, 1}), mat.NewDense(1, 1, nil), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	// The second solve entry rounds −1.75η to −2η before division.
	need := 3 * b.u * 0x1p126
	if v := b.fullBar(0); !(v < need) || b.within(0, need, 0) || b.matched(0).barLow > need {
		t.Errorf("accepted %g with low %g and full %g", need, b.barLow[0], v)
	}
}

func TestLFTDCBarSubnormalInverse(t *testing.T) {
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	const k = 1.5 * 0x1p64
	for _, e := range []int{0, 1010, 1012} {
		s := mustNew(t, scalar(-k), scalar(k), scalar(0), scalar(0), 0)
		if err := s.SetInternalDelay([]float64{1}, scalar(0), scalar(math.Ldexp(1, -e)), scalar(math.Ldexp(1, e)), scalar(0), scalar(0)); err != nil {
			t.Fatal(err)
		}
		pencil, bar, n := lftClosedAtDC(s)
		b := channelBar(pencil, bar, n, newDCBar(bar), nil, nil)
		if b.reason != "" || len(b.bar) != 1 {
			t.Fatalf("2^%d: no DC bar: %q", e, b.reason)
		}
		if got, want := b.bar[0], 3*b.u; !(math.Abs(got-want) < want*1e-14) || b.within(0, 3.5*b.u, 0) {
			t.Errorf("2^%d: got bar %g, want %g", e, got, want)
		}
	}
}

func TestZOHUnrepresentableTransition(t *testing.T) {
	const x = 0x1p-550
	const eta = math.SmallestNonzeroFloat64
	for _, tc := range []struct {
		name  string
		a, b  []float64
		c, dt float64
	}{
		{"subnormal", []float64{5, 2 * eta, 0, 0}, []float64{0, 0x1p60}, 0x1p1014, .25},
		{"two-hop", []float64{0, x, 0, 0, 0, x, 0, 0, 0}, []float64{0, 0, 0x1p1000}, 0x1p100, 1},
		// The first two step samples agree. The third is 6/5 instead of 36/5 when Φ₀₂ vanishes.
		{"masked", []float64{0, x, 0, 0, 0, 0, 0, x, -x, 2.5 * x, 0, 0, 0, 3, -6, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0}, []float64{0, 0, 0, 0, 0x1p1000}, 0x1p100, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.b)
			c := mat.NewDense(1, n, nil)
			c.Set(0, 0, tc.c)
			s := mustNew(t, mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b), c, mat.NewDense(1, 1, nil), 0)
			out, err := s.C2D(tc.dt, C2DOptions{})
			if out == nil || !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("model %v, error %v", out, err)
			}
			mapped, g, err := s.C2DMap(tc.dt, C2DOptions{})
			if !errors.Is(err, ErrAccuracyUnverified) || mapped == nil || g == nil || !mat.Equal(out.A, mapped.A) || !mat.Equal(out.B, mapped.B) {
				t.Errorf("C2DMap model %v, G %v, error %v", mapped, g, err)
			}
		})
	}
}

func TestZOHTransitionEmptyIO(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 0x1p-1000, 0, 0})
	for _, s := range []*System{
		{A: a, C: mat.NewDense(1, 2, []float64{1, 0})},
		{A: a, B: mat.NewDense(2, 1, []float64{0, 1})},
	} {
		_, m, p := s.Dims()
		d, err := s.C2D(1, C2DOptions{})
		if d == nil || err != nil {
			t.Fatalf("%dx%d: %v", p, m, err)
		}
		if got := d.A.At(0, 1); got != 0x1p-1000 {
			t.Errorf("%dx%d: coupling %g", p, m, got)
		}
	}
}

func TestDCBarNearSingularScale(t *testing.T) {
	const k = 0x1p600
	d := math.Nextafter(1.0/3, 0)
	s := mustNew(t, mat.NewDense(2, 2, []float64{-3 * k, -k, -k, -d * k}), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0, k}), mat.NewDense(1, 1, nil), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	// det(-A/k) is -4·2^-54. Division before the last LU update rounds it to -3·2^-54.
	want := b.u * 0x1p108 * (1000. / 432)
	if got := b.fullBar(0); !(math.Abs(got-want) < 1e-14*want) || b.within(0, 3*b.u*0x1p108, 0) {
		t.Errorf("DC bar %g, want %g", got, want)
	}
}

func TestLFTDCBarUnroundedPencil(t *testing.T) {
	const d = 0x1p-53
	for _, k := range []float64{1, 0x1p400, 0x1p-400, 0x1p600} {
		scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
		s := mustNew(t, scalar(-1), scalar(1), scalar(1), scalar(0), 0)
		if err := s.SetInternalDelay([]float64{1}, scalar(k), scalar((1-d)/k), scalar(0), scalar(0), scalar(-d)); err != nil {
			t.Fatal(err)
		}
		pencil, bar, n := lftClosedAtDC(s)
		b := channelBar(pencil, bar, n, newDCBar(bar), nil, nil)
		if b.reason != "" || len(b.bar) != 1 {
			t.Fatalf("no DC bar: %q", b.reason)
		}
		// Subtracting D22 from one before the solve halves the determinant.
		want := b.u * (3 + 5*d) / (4 * d * d)
		if got := b.bar[0]; !(math.Abs(got-want) < 1e-14*want) || b.within(0, b.u*0x1p106, 0) {
			t.Errorf("DC bar %g, want %g", got, want)
		}
	}
}

func TestZOHLongChain(t *testing.T) {
	for _, e := range []int{-300, -8, 0, 10, 70, 900} {
		a, b, c := mat.NewDense(7, 7, nil), mat.NewDense(7, 1, nil), mat.NewDense(1, 7, nil)
		for i := range 6 {
			a.Set(i, i+1, 0x1p-8)
		}
		b.Set(6, 0, math.Ldexp(1, e))
		c.Set(0, 0, math.Ldexp(1, 48-e))
		s := mustNew(t, a, b, c, mat.NewDense(1, 1, nil), 0)
		out, err := s.C2D(1, C2DOptions{})
		if err != nil || out == nil {
			t.Fatalf("2^%d: %v", e, err)
		}
		if y := out.B.At(0, 0) * c.At(0, 0); !(math.Abs(y*5040-1) < 1e-13) {
			t.Errorf("2^%d: C·Γ=%g, want 1/5040", e, y)
		}
	}
}

func TestZOHWideRangeCancellation(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{0, 1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
	b := mat.NewDense(4, 1, []float64{0x1p-500, 0x1p500, 1, 0x1p500})
	s := mustNew(t, a, b, mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 0)
	out, err := s.C2D(1, C2DOptions{})
	if err != nil || out == nil {
		t.Fatal(err)
	}
	if got := out.B.At(0, 0); got != .5 {
		t.Errorf("Γ[0] = %g, want 0.5", got)
	}
}

func TestZOHGradedColumnAboveTaylorCutoff(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{0, 0, 0, 0, -17, 0, 0, 0, -1})
	b := mat.NewDense(3, 1, []float64{1, 0x1p100, 0x1p-1000})
	s := mustNew(t, a, b, mat.NewDense(1, 3, []float64{1, 0x1p-100, 0}), mat.NewDense(1, 1, nil), 0)
	out, err := s.C2D(1, C2DOptions{})
	if err != nil || out == nil {
		t.Fatal(err)
	}
	for i, w := range []float64{1, -math.Expm1(-17) / 17, -math.Expm1(-1)} {
		got := out.B.At(i, 0) / b.At(i, 0)
		if !(math.Abs(got/w-1) < 1e-13) {
			t.Errorf("Γ[%d]/B[%d] = %g, want %g", i, i, got, w)
		}
	}
}

func TestZOHDescriptorLostTransition(t *testing.T) {
	const x = 0x1p-549
	s := descriptorFromSlices(t, 3, 1, 1, []float64{0, x, 0, 0, 0, x, 0, 0, 0}, []float64{0, 0, 0x1p1001}, []float64{0x1p100, 0, 0}, []float64{0}, []float64{2, 0, 0, 0, 2, 0, 0, 0, 2}, 0)
	d, err := s.C2D(1, C2DOptions{})
	if !errors.Is(err, ErrAccuracyUnverified) || d == nil {
		t.Fatalf("C2D: %v, %v", d, err)
	}
	dm, g, err := s.C2DMap(1, C2DOptions{})
	if !errors.Is(err, ErrAccuracyUnverified) || dm == nil || g == nil || !mat.Equal(d.A, dm.A) || !mat.Equal(d.B, dm.B) {
		t.Errorf("C2DMap: %v, %v, %v", dm, g, err)
	}
}

func TestDCBarRange(t *testing.T) {
	const u = 24 * 0x1p-52
	const eta = math.SmallestNonzeroFloat64
	scalar := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	for _, tc := range []struct {
		name                        string
		a, b, c, gain, bar, outside float64
	}{
		{"CM-subnormal", -0x1p600, 0x1p970, 0x1.4p-475, 0x1.4p-105, u * 0x1.4p-104, u * 0x1.8p-104},
		{"X-subnormal", -0x1p600, 0x1.4p-475, 0x1p970, 0x1.4p-105, u * 0x1.4p-104, u * 0x1.8p-104},
		{"CM-overflow", -0x1p-600, 0x1p-970, 0x1p600, 0x1p230, u * 0x1p231, u * 0x1.8p231},
		{"sum-subnormal", -1, 0x1.8p-1028, 1, 0x1.8p-1028, eta, 2 * eta},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := mustNew(t, scalar(tc.a), scalar(tc.b), scalar(tc.c), scalar(0), 0)
			b := newDCBar(s)
			if b.reason != "" || b.lu == nil {
				t.Fatalf("no DC bar %q", b.reason)
			}
			if got := b.fullBar(0); got != tc.bar {
				t.Errorf("full bar %x, want %x", got, tc.bar)
			}
			if b.within(0, tc.outside, 0) {
				t.Errorf("accepted %x with low %x, full %x", tc.outside, b.barLow[0], b.fullBar(0))
			}
			r := b.matched(tc.gain)
			if r.dcAgrees(mddFloat(tc.gain+tc.outside), true) {
				t.Errorf("matched gain accepted %x error", tc.outside)
			}
			if !b.within(0, tc.bar, 0) {
				t.Errorf("rejected %x", tc.bar)
			}
		})
	}
}

func TestLFTDCBarRange(t *testing.T) {
	f := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s := mustNew(t, f(-0x1p-600), f(0x1p-600), f(1), f(0), 0)
	s.LFT = &LFTDelay{Tau: []float64{1}, B2: f(0), C2: f(1), D12: f(0), D21: f(0), D22: f(0)}
	pencil, ref, N := lftClosedAtDC(s)
	b := channelBar(pencil, ref, N, newDCBar(ref), nil, nil)
	if b.reason != "" || b.bar[0] != 2*b.u {
		t.Errorf("bar %v reason %q, want %g", b.bar, b.reason, 2*b.u)
	}
}

func TestDCBarSubnormalPivots(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	s := mustNew(t, mat.NewDense(2, 2, []float64{-4 * eta, -3 * eta, -eta, -2 * eta}), mat.NewDense(2, 1, []float64{0, 0x1p-1022}), mat.NewDense(1, 2, []float64{0, 0x1p-52}), mat.NewDense(1, 1, nil), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	// The second pivot is 1.25η. Rounding it to η overstates even the lower bound.
	want := 1.4 * math.Sqrt(30) * b.u
	if b.within(0, 9*b.u, 0) || !(math.Abs(b.fullBar(0)/want-1) < 1e-14) {
		t.Errorf("DC bar %g, want %g", b.fullBar(0), want)
	}
}

func TestDCBarReciprocalAboveMax(t *testing.T) {
	const k = 0x1p-1024
	f := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s := mustNew(t, f(-k), f(k), f(1), f(0), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	if !b.within(0, b.u, 0) || b.fullBar(0) != 2*b.u {
		t.Errorf("DC bar %g, want %g", b.fullBar(0), 2*b.u)
	}
	d, err := s.C2D(0x1p1023, C2DOptions{Method: C2DMethodTustin})
	if err != nil || d == nil {
		t.Fatalf("Tustin: %v %v", d, err)
	}
	g, err := d.DCGain()
	if err != nil || !(math.Abs(g.At(0, 0)-1) <= 2*b.u) {
		t.Fatalf("DC gain: %v %v", g, err)
	}
}

func TestLFTDCBarTinyPath(t *testing.T) {
	const k = 0x1p600
	const w = 1 / k
	f := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s := mustNew(t, f(-1), f(k), f(0), f(0), 0)
	if err := s.SetInternalDelay([]float64{1, 1}, mat.NewDense(1, 2, nil), mat.NewDense(2, 1, []float64{w, 0}), mat.NewDense(1, 2, []float64{0, k}), mat.NewDense(2, 1, nil), mat.NewDense(2, 2, []float64{0, 0, w, 0})); err != nil {
		t.Fatal(err)
	}
	pencil, bar, n := lftClosedAtDC(s)
	b := channelBar(pencil, bar, n, newDCBar(bar), nil, nil)
	if b.reason != "" || len(b.bar) != 1 {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	if got, want := b.bar[0], 4*b.u; got != want {
		t.Errorf("DC bar %g, want %g", got, want)
	}
}

func TestZOHNilpotentAboveTaylorCutoff(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{0, 32, 32, -32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
	b := mat.NewDense(4, 1, []float64{0x1p-1000, 0x1p100, 1, 0x1p100})
	s := mustNew(t, a, b, mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 0)
	out, err := s.C2D(1, C2DOptions{})
	if err != nil || out == nil {
		t.Fatal(err)
	}
	if got := out.B.At(0, 0); got != 16 {
		t.Errorf("Γ[0] = %g, want 16", got)
	}
}

func TestDCBarInfiniteInverseBound(t *testing.T) {
	s := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0, 0, -0x1p-600}), mat.NewDense(2, 1, []float64{1, 0}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil || !math.IsInf(b.fullBar(0), 1) {
		t.Fatal("expected an overflowing full DC bound")
	}
	if b.within(0, 1, 0) {
		t.Error("accepted a unit error with a nonfinite bound")
	}
}

func TestDCBarSubnormalRoundedSolve(t *testing.T) {
	const h, eta = 0x1p-600, math.SmallestNonzeroFloat64
	s := mustNew(t, mat.NewDense(2, 2, []float64{-h, 0, -.75 * h, -h / 16}), mat.NewDense(2, 1, []float64{eta, -eta}), mat.NewDense(1, 2, []float64{0, 1}), mat.NewDense(1, 1, nil), 0)
	b := newDCBar(s)
	if b.reason != "" || b.lu == nil {
		t.Fatalf("no DC bar: %q", b.reason)
	}
	// The second RHS rounds from −1.75η to −2η. Using the rounded
	// solution norm would put the lower bound above the full bound.
	need := 830 * b.u * (eta / h)
	if b.within(0, need, 0) || !(b.fullBar(0) < need) {
		t.Errorf("error %g, lower bound %g, full bound %g", need, b.barLow[0], b.fullBar(0))
	}
}

func TestWideDCInverse(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	for _, tc := range []struct {
		name string
		dt   float64
		a, e []float64
	}{
		{"pivot", 0, []float64{0, 3, -1, 2}, nil},
		{"stride", 1, []float64{1, 2, 3, -1}, []float64{1, -2, 1, 1}},
		{"identity", 1, []float64{0.5, 3, 0, -1}, nil},
		{"continuous", 0, []float64{1, -2, 0, 3}, []float64{5, 2, 0, 0}},
		{"cancellation", 1, []float64{1, -1, 1, -0x1p-53}, []float64{0, 0, 0, 1}},
		{"graded", 0, []float64{eta, 0x1p-800, 0, -0x1p900}, nil},
		{"wide", 1, []float64{math.MaxFloat64, -3, 1, 7}, []float64{-math.MaxFloat64, eta, 0, 0}},
		{"singular", 0, []float64{2, 3, 4, 6}, nil},
		{"integrator", 1, []float64{1, 2, 0, 1}, nil},
		{"zero", 1, []float64{0, 0, 0, 0}, []float64{0, 0, 0, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			padded := func(x []float64) *mat.Dense {
				if x == nil {
					return nil
				}
				a := mat.NewDense(2, 3, []float64{x[0], x[1], math.NaN(), x[2], x[3], math.NaN()})
				return a.Slice(0, 2, 0, 2).(*mat.Dense)
			}
			checkWideDCInverse(t, &System{A: padded(tc.a), E: padded(tc.e), Dt: tc.dt})
		})
	}
	for _, r := range explicitDCGateRows {
		checkWideDCInverse(t, &System{A: r.A})
	}
	for _, r := range internalDelayDCGateRows {
		sys, err := NewDescriptor(r.A, r.B, r.C, r.D, r.E, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInternalDelay(r.tau, r.B2, r.C2, r.D12, r.D21, r.D22); err != nil {
			t.Fatal(err)
		}
		pencil, bar, _ := lftClosedAtDC(sys)
		checkWideDCInverse(t, pencil)
		checkWideDCInverse(t, bar)
	}
	for _, n := range []int{1, 5, exactDetMaxOrder, exactDetMaxOrder + 1} {
		a := mat.NewDense(n, n, nil)
		for i := range n {
			a.Set(i, (i+1)%n, 1+float64(i))
		}
		checkWideDCInverse(t, &System{A: a})
	}
}

func checkWideDCInverse(t *testing.T, s *System) {
	t.Helper()
	n := s.n()
	got := wideDCInverse(s)
	if n > exactDetMaxOrder {
		if got != nil {
			t.Fatalf("unexpected inverse at order %d", n)
		}
		return
	}
	p := *s
	p.B = newDense(n, n)
	setBlockOrIdentity(p.B, 0, nil, n)
	if p.E == nil {
		p.E = p.B
	}
	var z complex128
	if p.IsDiscrete() {
		z = 1
	}
	r, _ := exactPencilAt(&p, z)
	if r == nil {
		if got != nil {
			t.Fatal("singular inverse")
		}
		return
	}
	if len(got) != n*n {
		t.Fatalf("got %d entries at order %d", len(got), n)
	}
	var v, f big.Float
	v.SetPrec(64)
	for i, row := range r {
		for j, x := range row {
			e := v.SetRat(x).MantExp(&f)
			m, _ := f.Float64()
			want := dcMagnitude{math.Abs(m), e}
			if got[i*n+j] != want {
				t.Fatalf("entry %d,%d: got %v, want %v", i, j, got[i*n+j], want)
			}
		}
	}
}
func TestZOHColumnScaleStorage(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 1, 0, 0})
	pairs := [][2]float64{{0x1p600, 0x1p-700}, {0, 0}, {-3, 2}, {0x1p-700, 0x1p-700}, {0, -0x1p200}}
	for _, m := range []int{1, 2, 8, 9, 16, 17} {
		b := mat.NewDense(2, m, nil)
		for j := range m {
			col := pairs[j%len(pairs)]
			b.Set(0, j, col[0])
			b.Set(1, j, col[1])
		}
		phi, gamma := zohAugmentedExp(a, b, 1, true)
		if !mat.EqualApprox(phi, mat.NewDense(2, 2, []float64{1, 1, 0, 1}), 2e-14) {
			t.Fatalf("%d inputs: transition %v", m, mat.Formatted(phi))
		}
		for j := range m {
			col := pairs[j%len(pairs)]
			for i, want := range []float64{col[0] + col[1]/2, col[1]} {
				got := gamma.At(i, j)
				if !(math.Abs(got-want) <= 2e-14*math.Abs(want)) {
					t.Fatalf("%d inputs: integral %d,%d = %g, want %g", m, i, j, got, want)
				}
			}
		}
	}
}
