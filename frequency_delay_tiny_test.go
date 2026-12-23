package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestEvalFrDescriptorLift(t *testing.T) {
	const c = 0x1p-1064
	sys, err := NewDescriptor(mat.NewDense(1, 1, []float64{-2}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{c}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = sys.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	// The delay-free entry -2⁻¹⁰⁶⁴/1198 is about -0.85 subnormal spacings.
	got, err := sys.EvalFr(-600)
	want := complex(c, 0) * cmplx.Exp(600) / (-1198)
	if err != nil || got == nil || !(cmplx.Abs(got[0][0]-want) <= termsU(1)*cmplx.Abs(want)) {
		t.Errorf("delayed %v, %v, want %v", got, err, want)
	}
	if err = sys.SetInputDelay([]float64{0}); err != nil {
		t.Fatal(err)
	}
	got, err = sys.EvalFr(-600)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil {
		t.Errorf("unscaled %v, %v", got, err)
	}
}

func TestEvalFrDelayLiftMixed(t *testing.T) {
	const k = 0x1p-1000
	for _, d := range []float64{0, 1} {
		sys, err := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}),
			mat.NewDense(2, 2, []float64{1, 1, 1, 0}), mat.NewDense(1, 2, []float64{k, -k * (1 + 0x1p-52)}),
			mat.NewDense(1, 2, []float64{0, 1}), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{1, d}); err != nil {
			t.Fatal(err)
		}
		g, err := sys.EvalFr(-50)
		want := complex(0x1p-1052, 0) * cmplx.Exp(50) / 49
		other := cmplx.Exp(complex(50*d, 0))
		if err != nil || g == nil || !(cmplx.Abs(g[0][0]-want) <= termsU(2)*cmplx.Abs(want)) || !(cmplx.Abs(g[0][1]-other) <= termsU(2)*cmplx.Abs(other)) {
			t.Errorf("delay=%v: %v %v, want [%v,%v]", d, g, err, want, other)
		}
	}
}

func TestEvalFrClosedDelayCharge(t *testing.T) {
	v := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	const d = 0x1p200
	for _, b := range []float64{0, 1} {
		sys, err := NewDescriptor(v(-2), v(b), v(d), v(d), v(2), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{1}); err != nil {
			t.Fatal(err)
		}
		if _, err = sys.EvalFr(600); err != nil {
			t.Errorf("normal factor B=%g: %v", b, err)
		}
		for _, s := range []complex128{740 + 1i, 745} {
			g, err := sys.EvalFr(s)
			if !errors.Is(err, ErrAccuracyUnverified) || g == nil || s == 740+1i && (subnormalModulus(g[0][0]) || !finiteComplex(g[0][0])) {
				t.Errorf("subnormal factor s=%v B=%g: %v %v", s, b, g, err)
			}
		}
		z, err := NewDescriptor(v(-2), v(b), v(d), v(d), v(2), 1)
		if err != nil {
			t.Fatal(err)
		}
		if err = z.SetInputDelay([]float64{0x1p52}); err != nil {
			t.Fatal(err)
		}
		r, err := z.FreqResponse([]float64{3})
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil {
			t.Errorf("2^52 samples B=%g: %v %v", b, r, err)
		}
	}
	loop := closedTestLoop(t, false)
	loop.D.Set(0, 0, d)
	if err := loop.SetInputDelay([]float64{1, 0}); err != nil {
		t.Fatal(err)
	}
	g, err := loop.EvalFr(740 + 1i)
	if !errors.Is(err, ErrAccuracyUnverified) || g == nil || subnormalModulus(g[0][0]) {
		t.Errorf("internal and I/O delays: %v %v", g, err)
	}
}

func TestEvalFrDelayProductOverflow(t *testing.T) {
	v := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	for _, e := range []float64{1, 2} {
		for _, dt := range []float64{0, 1} {
			s, tau := complex(-700, .5), 1.
			if dt == 1 {
				s, tau = .5, 1018
			}
			var E *mat.Dense
			if e != 1 {
				E = v(e)
			}
			sys, err := NewDescriptor(v(-e), v(1), v(0x1p201), v(0), E, dt)
			if err != nil {
				t.Fatal(err)
			}
			if err = sys.SetInputDelay([]float64{tau}); err != nil {
				t.Fatal(err)
			}
			g, err := sys.EvalFr(s)
			if g == nil || finiteComplex(g[0][0]) || !errors.Is(err, ErrAccuracyUnverified) {
				t.Errorf("s=%v E=%g: %v, %v", s, e, g, err)
			}
		}
	}
}

func TestEvalFrDelayTinyFactor(t *testing.T) {
	v := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	// Rounded from 340-bit evaluations of 2^200 exp(-s)/(1+s) and
	// 2^200 z^(-1080)/(1+z).
	for _, tc := range []struct {
		dt, delay   float64
		point, want complex128
	}{
		{0, 1, 740 + 1i, complex(0x1.f959be94b080cp-879, -0x1.8ab0607696099p-878)},
		{0, 1, 745, 0x1.9179577a17d37p-885},
		{1, 1080, 2, 0x1p-880 / 3},
	} {
		for _, e := range []float64{1, 2} {
			var E *mat.Dense
			if e != 1 {
				E = v(e)
			}
			sys, err := NewDescriptor(v(-e), v(1), v(e*0x1p200), v(0), E, tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			if err = sys.SetInputDelay([]float64{tc.delay}); err != nil {
				t.Fatal(err)
			}
			g, err := sys.EvalFr(tc.point)
			if !errors.Is(err, ErrAccuracyUnverified) || g == nil || !(cmplx.Abs(g[0][0]-tc.want) <= termsU(1)*cmplx.Abs(tc.want)) {
				t.Errorf("point=%v E=%g: got %v %v, want %v and unverified", tc.point, e, g, err, tc.want)
			}
		}
	}
}

func TestFreqResponseDelayProductRange(t *testing.T) {
	v := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	// H(i)=x+ix has finite components. A rotation by -π/4 overflows
	// the real part. The next frequency is still representable.
	const x = 0x1.8p1023
	for _, e := range []float64{1, 2} {
		var E *mat.Dense
		if e != 1 {
			E = v(e)
		}
		sys, err := NewDescriptor(v(0), v(e), v(-x), v(x), E, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{math.Pi / 4}); err != nil {
			t.Fatal(err)
		}
		for _, sweep := range []func([]float64) (*FreqResponseMatrix, error){sys.FreqResponse, sys.FreqResponsePointwise} {
			g, err := sweep([]float64{1, 2})
			if g == nil || !errors.Is(err, ErrAccuracyUnverified) || !cmplx.IsInf(g.Data[0]) || !finiteComplex(g.Data[1]) {
				t.Errorf("E=%g: %v %v", e, g, err)
			}
		}
		g, err := sys.EvalFr(1i)
		if g == nil || !cmplx.IsInf(g[0][0]) || !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("EvalFr E=%g: %v %v", e, g, err)
		}
	}
}

func TestEvalFrDelayProductClosed(t *testing.T) {
	sys := closedTestLoop(t, false)
	sys.D.Set(0, 0, 0x1p1022)
	if err := sys.SetInputDelay([]float64{1, 0}); err != nil {
		t.Fatal(err)
	}
	g, err := sys.EvalFr(-5)
	if g == nil || !cmplx.IsInf(g[0][0]) || !finiteComplex(g[1][1]) || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("overflow: %v %v", g, err)
	}
	if g, err = sys.EvalFr(-800); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("overflowing factor: %v %v", g, err)
	}
}

func TestEvalFrDelayTinyFactorRotation(t *testing.T) {
	// Nearest components of (c/(1+s) + d) exp(-s), in multiples of
	// the smallest subnormal, evaluated with 420-bit precision.
	const u = math.SmallestNonzeroFloat64
	v := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	for _, tc := range []struct {
		c, d        float64
		point, want complex128
	}{
		{4096, 0, 740 + 1i, complex(253*u, -395*u)},
		{0, 0x1p1023, 1430 + 1i, complex(8941875252*u, -13926145590*u)},
	} {
		sys, err := New(v(-1), v(1), v(tc.c), v(tc.d), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{1}); err != nil {
			t.Fatal(err)
		}
		g, err := sys.EvalFr(tc.point)
		if !errors.Is(err, ErrAccuracyUnverified) || g == nil || g[0][0] != tc.want {
			t.Errorf("s=%v: got %v %v, want %v and unverified", tc.point, g, err, tc.want)
		}
	}
}
