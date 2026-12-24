package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// matchedDC320 returns the DC gain of the delay-free SISO sys at x0 (0 or 1)
// and the descriptor bar u·(‖C‖‖M‖·(‖A‖ + x0‖E‖)·‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + |D|),
// M = (x0·E − A)⁻¹, u = 4(n+5)ε, by 320-bit solves of the stored entries.
func matchedDC320(t *testing.T, sys *System, x0 float64) (g, bar float64) {
	t.Helper()
	n, _, _ := sys.Dims()
	if n == 0 {
		return sys.D.At(0, 0), 4 * 5 * 0x1p-52 * math.Abs(sys.D.At(0, 0))
	}
	e := mat.NewDense(n, n, nil)
	normE := math.Sqrt(float64(n))
	if sys.E != nil {
		e.Copy(sys.E)
		normE = mat.Norm(sys.E, 2)
	} else {
		for i := range n {
			e.Set(i, i, 1)
		}
	}
	k := newHbMat(n, n)
	a, eh := hbFrom(sys.A), hbFrom(e)
	for i := range k.d {
		v := new(big.Float).SetPrec(hbPrec).Mul(eh.d[i], new(big.Float).SetFloat64(x0))
		k.d[i].Sub(v, a.d[i])
	}
	rhs := newHbMat(n, n+1)
	for i := range n {
		rhs.at(i, i).SetInt64(1)
		rhs.at(i, n).SetFloat64(sys.B.At(i, 0))
	}
	x := hbSolve(k, rhs)
	gb := new(big.Float).SetPrec(hbPrec).SetFloat64(sys.D.At(0, 0))
	normM := 0.0
	for i := range n {
		p := new(big.Float).SetPrec(hbPrec).Mul(new(big.Float).SetFloat64(sys.C.At(0, i)), x.at(i, n))
		gb.Add(gb, p)
		for j := range n {
			v, _ := x.at(i, j).Float64()
			normM += v * v
		}
	}
	normM = math.Sqrt(normM)
	g, _ = gb.Float64()
	cm := mat.Norm(sys.C, 2) * normM
	u := 4 * float64(n+5) * 0x1p-52
	bar = u * (cm*(mat.Norm(sys.A, 2)+x0*normE)*normM*mat.Norm(sys.B, 2) + cm*mat.Norm(sys.B, 2) + math.Abs(sys.D.At(0, 0)))
	return g, bar
}

func matchedFixture(t *testing.T, name string) *System {
	t.Helper()
	f, ok := matchedDCFixtures[name]
	if !ok {
		t.Fatalf("no fixture %q", name)
	}
	sys, err := f.system()
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// matchedDCInBars is |DC(d) − DC(sys)| in descriptor bars of sys, d the
// discrete result of matched C2D, both exact for their stored entries.
func matchedDCInBars(t *testing.T, sys, d *System) float64 {
	t.Helper()
	g0, bar := matchedDC320(t, sys, 0)
	free := *d
	free.InputDelay, free.OutputDelay, free.Delay = nil, nil, nil
	free.Dt = 1
	h, _ := matchedDC320(t, &free, 1)
	return math.Abs(h-g0) / bar
}

func requireMatchedUnverifiedModel(t *testing.T, d *System, err error) {
	t.Helper()
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("err %v, want ErrAccuracyUnverified", err)
	}
	if d == nil {
		t.Fatal("ErrAccuracyUnverified without the model")
	}
	if ferr := finiteSystemMatrices("result", d, ErrOverflow); ferr != nil {
		t.Fatal(ferr)
	}
	if d.D.At(0, 0) == 0 && mat.Norm(d.B, 2) == 0 {
		t.Fatal("unverified model has zero gain")
	}
}

// SWKJW4: at dt = 1e-4 the cascade's DC cancels near z = 1, and the gain
// rounded into C lost it (21 bars); the gain now sits on B and D.
func TestC2DMatchedSmallSampleTimeDCGain(t *testing.T) {
	for _, name := range []string{"small sample time 1", "small sample time 2"} {
		sys := matchedFixture(t, name)
		d, err := sys.C2D(1e-4, C2DOptions{Method: C2DMethodMatched})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if bars := matchedDCInBars(t, sys, d); !(bars <= 1) {
			t.Errorf("%s: DC off by %.3g descriptor bars", name, bars)
		}
	}
}

// SWKJW4: on the standard-form route the transfer function of these
// models can drop modes (order 1 of 6 on arm64), and its roots' DC product
// then misses DCGain by 1 and 85 relative; the root gate refutes them. A
// nil result keeps every finite pole of the model.
func TestC2DMatchedStandardFormSourceRefuted(t *testing.T) {
	for _, name := range []string{"standard form 1", "standard form 2"} {
		sys := matchedFixture(t, name)
		d, err := sys.C2D(0.01, C2DOptions{Method: C2DMethodMatched})
		if err != nil {
			requireMatchedUnverifiedModel(t, d, err)
			continue
		}
		poles, perr := sys.Poles()
		if perr != nil {
			t.Fatal(perr)
		}
		if n, _, _ := d.Dims(); n != len(poles) {
			t.Errorf("%s: nil result of order %d, model has %d finite poles", name, n, len(poles))
		}
		if bars := matchedDCInBars(t, sys, d); !(bars <= 1) {
			t.Errorf("%s: nil with DC off by %.3g descriptor bars", name, bars)
		}
	}
}

// SWKJW4: D2C matched took its gain from the discrete roots' DC product,
// 265, 333 and 535 descriptor bars (at z = 1) off on these ZOH models; it now
// matches DCGain of the discrete model. The repeated-root model's roots
// can fail the root gate (amd64), and then come with ErrAccuracyUnverified.
func TestD2CMatchedDCGain(t *testing.T) {
	for _, name := range []string{"zoh of an explicit model", "zoh of a repeated-root model", "zoh of a stiff descriptor"} {
		sys := matchedFixture(t, name)
		c, err := sys.D2C(D2COptions{Method: C2DMethodMatched})
		if err != nil && name == "zoh of a repeated-root model" {
			requireMatchedUnverifiedModel(t, c, err)
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		g1, bar := matchedDC320(t, sys, 1)
		free := *c
		free.InputDelay, free.OutputDelay, free.Delay = nil, nil, nil
		h, _ := matchedDC320(t, &free, 0)
		if bars := math.Abs(h-g1) / bar; !(bars <= 1) {
			t.Errorf("%s: DC off by %.3g descriptor bars", name, bars)
		}
	}
}

// D2D resamples by ZOH or Tustin only, as MATLAB d2d does; matched C2D's
// unverified model has no D2D route.
func TestD2DRejectsMatched(t *testing.T) {
	sys := conversionSISO(t, []float64{0.1}, []float64{1, -0.9}, 0.1)
	if _, err := sys.D2D(0.2, D2DOptions{Method: C2DMethodMatched}); !errors.Is(err, ErrInvalidConversionOptions) {
		t.Fatalf("err %v, want ErrInvalidConversionOptions", err)
	}
}

// An exactly zero transfer function has no root set to refute: matched
// returns the zero model with a nil error (SWKJW4 ruling, 2026-11-25).
func TestC2DMatchedExactZeroModel(t *testing.T) {
	zeroGain, err := NewGain(mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	noOutput, err := New(mat.NewDense(2, 2, []float64{-1, 0.5, 0.2, -2}), mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{0, 0}), mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	unreachable, err := New(mat.NewDense(2, 2, []float64{-1, 0, 0.5, -2}), mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	for name, sys := range map[string]*System{"static zero": zeroGain, "C = 0": noOutput, "CAᵏB = 0": unreachable} {
		d, err := sys.C2D(0.1, C2DOptions{Method: C2DMethodMatched})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if g, _ := matchedDC320(t, &System{A: d.A, B: d.B, C: d.C, D: d.D, Dt: 1}, 1); g != 0 || !zeroDense(d.D) {
			t.Errorf("%s: discrete model not zero: DC %g, D %v", name, g, d.D.At(0, 0))
		}
	}
	dz, err := NewGain(mat.NewDense(1, 1, []float64{0}), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	c, err := dz.D2C(D2COptions{Method: C2DMethodMatched})
	if err != nil {
		t.Fatalf("D2C: %v", err)
	}
	if !zeroDense(c.D) {
		t.Errorf("D2C: D = %v, want 0", c.D.At(0, 0))
	}
}
