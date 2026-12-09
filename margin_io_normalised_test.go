package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// cubeLoop is L = 2^(eb+ec)/(s+1)³ realized with B = [0 0 2^eb]ᵀ and
// C = [2^ec 0 0], on the upper bidiagonal A = −I + N or, dense, on its
// similarity T·A·T⁻¹ by the unimodular T = [1 0 0; 1 1 0; 1 1 1], whose
// integer entries keep the stored model exactly L.
func cubeLoop(t *testing.T, eb, ec int, dense bool) *System {
	t.Helper()
	a := []float64{-1, 1, 0, 0, -1, 1, 0, 0, -1}
	if dense {
		a = []float64{-2, 1, 0, -1, -1, 1, -1, 0, 0}
	}
	sys, err := New(mat.NewDense(3, 3, a), mat.NewDense(3, 1, []float64{0, 0, math.Ldexp(1, eb)}), mat.NewDense(1, 3, []float64{math.Ldexp(1, ec), 0, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestAllMarginContinuousExtremeIOScaleCrossing: L = 2^k/(s+1)³ crosses
// −180° at √3, where L = −2^(k−3), and has |L| = 1 at ω = √(2^(2k/3) − 1).
// With B or C ≥ 2^150 above A, balancing [A B; C 0] distorted Â by up to
// 1e75: the solve at √3 read singular and polish dropped the crossing, and
// the pencil of L − L~ lost it, a nil without it (UZHTIE F1, F2).
func TestAllMarginContinuousExtremeIOScaleCrossing(t *testing.T) {
	for _, c := range []struct {
		eb, ec int
		dense  bool
	}{
		{150, 150, false}, {500, 500, false}, {1000, 0, false}, {0, 1000, false}, {511, 511, false},
		{150, 150, true}, {500, 500, true},
	} {
		sys := cubeLoop(t, c.eb, c.ec, c.dense)
		k := c.eb + c.ec
		gm := -20 * float64(k-3) * math.Log10(2)
		res, err := AllMargin(sys)
		if err != nil {
			t.Fatalf("2^%d,2^%d dense=%v: AllMargin: %v", c.eb, c.ec, c.dense, err)
		}
		if len(res.PhaseCrossFreqs) != 1 || math.Abs(res.PhaseCrossFreqs[0]-math.Sqrt(3)) > 1e-12 || math.Abs(res.GainMargins[0]-gm) > 1e-9 {
			t.Errorf("2^%d,2^%d dense=%v: phase crossings %v GM %v, want [√3] GM %v", c.eb, c.ec, c.dense, res.PhaseCrossFreqs, res.GainMargins, gm)
		}
		if !c.dense {
			wc := math.Sqrt(math.Pow(2, 2*float64(k)/3) - 1)
			if len(res.GainCrossFreqs) != 1 || math.Abs(res.GainCrossFreqs[0]-wc) > 1e-9*wc || math.Abs(res.PhaseMargins[0]+90) > 1e-9 {
				t.Errorf("2^%d,2^%d: gain crossings %v PM %v, want [%v] PM −90", c.eb, c.ec, res.GainCrossFreqs, res.PhaseMargins, wc)
			}
		}
		mr, err := Margin(sys)
		if err != nil {
			t.Fatalf("2^%d,2^%d dense=%v: Margin: %v", c.eb, c.ec, c.dense, err)
		}
		if w, ok := mr.PhaseCrossover(); !ok || math.Abs(w-math.Sqrt(3)) > 1e-12 || math.Abs(mr.GainMargin-gm) > 1e-9 {
			t.Errorf("2^%d,2^%d dense=%v: Margin GM %v at %v (%v), want %v at √3", c.eb, c.ec, c.dense, mr.GainMargin, w, ok, gm)
		}
	}
}

// TestSISOEvalIONormalisedSolve: where the double solve of the stored loop
// reads singular at a regular ω (B·C = 2^300 over A ~ 1), sisoEval takes
// 2^k times the solve of its I/O normalisation: L(j√3) = −2^(k−3).
func TestSISOEvalIONormalisedSolve(t *testing.T) {
	for _, dense := range []bool{false, true} {
		sys := cubeLoop(t, 150, 150, dense)
		if err := newFrequencyEvaluator(sys).pointSolver(1).evalInto(newTimeDomain(0).frequencyPoint(math.Sqrt(3)), []complex128{0}); err == nil {
			t.Fatalf("dense=%v: stored-scale solve resolved √3; the test needs the failing solve", dense)
		}
		e, err := newSISOEval(sys)
		if err != nil {
			t.Fatal(err)
		}
		h := e.at(math.Sqrt(3))
		want := -math.Ldexp(1, 297)
		if e.err != nil || cmplx.Abs(h-complex(want, 0)) > 1e-14*-want {
			t.Errorf("dense=%v: L(j√3) = %v (%v), want %v", dense, h, e.err, want)
		}
	}
}

// TestIONormalised: B and C above A by more than ioNormalBits binary
// orders scale down to A's order, D by 2^−k with them; a model in scale,
// B within ioNormalBits of E = I over a tiny A, or a scaled D that would
// round, gets none.
func TestIONormalised(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 3, -0.5, -2})
	mk := func(b0, c0, d float64) *System {
		sys, err := New(a, mat.NewDense(2, 1, []float64{b0, 1}), mat.NewDense(1, 2, []float64{2, c0}), mat.NewDense(1, 1, []float64{d}), 0)
		if err != nil {
			t.Fatal(err)
		}
		return sys
	}
	if io := ioNormalised(mk(math.Ldexp(1, 27), 1, 0)); io != nil {
		t.Errorf("B 2^26 above A: k = %d, want none", io.k)
	}
	io := ioNormalised(mk(math.Ldexp(3, 400), math.Ldexp(1, 200), 0x1p300))
	if io == nil {
		t.Fatal("B 2^401, C 2^200: no normalisation")
	}
	if io.k != 400+199 || io.sys.B.At(0, 0) != 3 || io.sys.B.At(1, 0) != 0x1p-400 || io.sys.C.At(0, 1) != 2 || io.sys.C.At(0, 0) != 0x1p-198 || io.sys.D.At(0, 0) != 0x1p-299 {
		t.Errorf("k = %d, B %v, C %v, D %v", io.k, mat.Col(nil, 0, io.sys.B), mat.Row(nil, 0, io.sys.C), io.sys.D.At(0, 0))
	}
	if io := ioNormalised(mk(math.Ldexp(1, 900), math.Ldexp(1, 200), 0x1p-100)); io != nil {
		t.Errorf("D 2^-100 under 2^-1098: k = %d, want none", io.k)
	}
	tiny, err := New(mat.NewDense(2, 2, []float64{-0x1p-600, 0x1p-599, 0, -0x1p-601}), mat.NewDense(2, 1, []float64{0x1p20, 1}), mat.NewDense(1, 2, []float64{1, 0x1p-3}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if io := ioNormalised(tiny); io != nil {
		t.Errorf("A ~ 2^-600, B 2^20 within 2^26 of E = I: k = %d, want none", io.k)
	}
	if h, ok := io.scaleUp(complex(0x1p500, -1)); ok || h != 0 {
		t.Errorf("scaleUp(2^500) by 2^%d = %v, %v; want out of range", io.k, h, ok)
	}
}

// TestAllMarginExtremeIOScaleRealPencil: with B ~ 2^432 and C ~ 2^581 the
// L − L~ pencil of the balanced stored realization is swamped by B·C and
// QZ lost every boundary root, the crossing at 2.3089 and the pair beside
// Nyquist (AERIZF, UZHTIE F2; census row axis-hid/0-unc, edge and ovf).
// Exact crossings and margins of the stored data (integer polynomial).
func TestAllMarginExtremeIOScaleRealPencil(t *testing.T) {
	m := axisHidUnc
	wantW := []float64{2.308902025702042, 31.415926485378577, math.Pi / m.dt}
	for _, c := range []struct {
		name   string
		eb, ec int
		gm     []float64
	}{
		{"edge 2^1013", 432, 581, []float64{-6116.126294209853, -6114.732359532081, -6131.784354721234}},
		{"ovf 2^947", 336, 611, []float64{-5718.766699933399, -5717.372765255627, -5734.424760444779}},
	} {
		sys := ioScaledLoop(t, m.a, m.b, m.c, m.dt, c.eb, c.ec)
		res, err := AllMargin(sys)
		if err != nil {
			t.Fatalf("%s: AllMargin: %v", c.name, err)
		}
		if len(res.PhaseCrossFreqs) != len(wantW) {
			t.Fatalf("%s: phase crossings %v, want %v", c.name, res.PhaseCrossFreqs, wantW)
		}
		for i, w := range res.PhaseCrossFreqs {
			if math.Abs(w-wantW[i]) > 1e-10*wantW[i] {
				t.Errorf("%s: phase crossing %d at %v, want %v", c.name, i, w, wantW[i])
			}
			if math.Abs(res.GainMargins[i]-c.gm[i]) > 1e-6 {
				t.Errorf("%s: gain margin %d %v dB, want %v", c.name, i, res.GainMargins[i], c.gm[i])
			}
		}
	}
}

// axisHidUnc is the census row axis-hid/0-unc: a discrete order-6 loop,
// Δt = 0.1.
var axisHidUnc = struct {
	a, b, c []float64
	dt      float64
}{
	a:  []float64{0x1.3dac3a2914139p-01, -0x1.782a962adbeedp-02, 0x1.1f42938fc9835p-02, 0x1.eec50d9cd5652p-02, 0x1.7ee47d33a055cp-02, -0x1.baf72c47e05b6p-02, 0x1.b02f89436eap-03, -0x1.9fc5643a42fb7p-01, 0x1.8449cbbf2401bp-01, 0x1.676f602cc9f15p+00, -0x1.eee018a6d435ap-04, -0x1.74212b3388f9bp-02, -0x1.04a840de52b9ap-03, 0x1.cf86e3724ea86p-02, 0x1.1233e7c9e7547p-01, 0x1.af5570045347p-03, -0x1.398f57eb711b6p-01, 0x1.6a40226be9375p-01, -0x1.cf55b42616ed7p-03, 0x1.299881877940bp-01, -0x1.7e4b1810b76bdp-04, 0x1.a442b2f1c68e5p-03, -0x1.130194a128c32p-01, 0x1.f5ed822201921p-02, 0x1.03d5b66521db4p-04, -0x1.27cc0e40dfefep-02, 0x1.de872e6e67ae9p-03, -0x1.88934eb39ffbep-03, -0x1.7a2ab7ad9b369p-02, 0x1.527597f20bbdep-02, -0x1.4c7d2184700e7p-06, 0x1.34fae4817ac45p-03, -0x1.1e6e781fcbb81p-03, 0x1.0942325a285e6p-07, 0x1.3ad48ea2972adp-02, 0x1.266392b8f8ddep-01},
	b:  []float64{-0x1.eadc8e15220bap-02, 0x1.30e7861c407d5p-01, -0x1.45ae6111f43e9p+00, 0x1.8bb0952cf3c64p-02, 0x1.9c45292d40b6bp-02, 0x1.86ac42a6c531dp-05},
	c:  []float64{0x1.144501fc47783p+01, 0x1.b254d743ef839p-04, 0x1.db17c60075f89p-02, -0x1.1276754c3dc89p-03, 0x1.23023808b7b36p+00, 0x1.2441c0d442781p-01},
	dt: 0x1.999999999999ap-04,
}

// TestAllMarginNyquistOverflowCrossing: L = 2^k/(z + 0.5) crosses −180°
// at Nyquist only, where L(−1) = −2^(k+1). Past 2^1023 that is beyond
// float64 range, and the float solve did not tell the crossing from a pole
// at z = −1: the result was [] with nil (UZHTIE F5), then unverified. The
// exact L(−1) of the stored polynomials decides it, with GM
// −20·(k+1)·log10 2 (7YCCJ2). −2^1023/(z + 0.5), positive beyond range at
// Nyquist, has no crossing there.
func TestAllMarginNyquistOverflowCrossing(t *testing.T) {
	loop := func(eb, ec int) *System {
		sys, err := New(mat.NewDense(1, 1, []float64{-0.5}), mat.NewDense(1, 1, []float64{math.Ldexp(1, eb)}), mat.NewDense(1, 1, []float64{math.Ldexp(1, ec)}), mat.NewDense(1, 1, nil), 1)
		if err != nil {
			t.Fatal(err)
		}
		return sys
	}
	for _, e := range [][2]int{{512, 511}, {512, 512}, {1000, 23}} {
		gm := -20 * float64(e[0]+e[1]+1) * math.Log10(2)
		res, err := AllMargin(loop(e[0], e[1]))
		if err != nil || len(res.PhaseCrossFreqs) != 1 || res.PhaseCrossFreqs[0] != math.Pi || len(res.GainCrossFreqs) != 0 || math.Abs(res.GainMargins[0]-gm) > 1e-9 {
			t.Errorf("2^%d: AllMargin = %+v, %v; want [π] GM %v", e[0]+e[1], res, err, gm)
		}
		if m, err := Margin(loop(e[0], e[1])); err != nil || math.Abs(m.GainMargin-gm) > 1e-9 {
			t.Errorf("2^%d: Margin = %+v, %v; want GM %v", e[0]+e[1], m, err, gm)
		}
	}
	pos, err := New(mat.NewDense(1, 1, []float64{-0.5}), mat.NewDense(1, 1, []float64{0x1p512}), mat.NewDense(1, 1, []float64{-0x1p511}), mat.NewDense(1, 1, nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := AllMargin(pos); err != nil || len(res.PhaseCrossFreqs)+len(res.GainCrossFreqs) != 0 {
		t.Errorf("−2^1023/(z + 0.5), L(−1) = +2^1024: AllMargin = %+v, %v; want no crossings, nil", res, err)
	}
	res, err := AllMargin(loop(500, 500))
	if gm := -20 * 1001 * math.Log10(2); err != nil || len(res.PhaseCrossFreqs) != 1 || res.PhaseCrossFreqs[0] != math.Pi || math.Abs(res.GainMargins[0]-gm) > 1e-9 {
		t.Errorf("2^1000: AllMargin = %+v, %v; want [π] GM %v", res, err, gm)
	}
}

// TestAllMarginDiscreteResonanceIOScaleCrossing: L = 2^k·s/((z−p)(z−p̄)),
// p = c + js stored, is real where cos ω = c, with L = 2^k·s/(c²+s²−1) < 0:
// one phase crossing, at acos(c). At 2^1000 to 2^1016 the stored-scale
// solve failed there and the result was [] with nil (UZHTIE); past 2^1016
// |L| at the crossing is beyond float64 range, its GM in dB is not, and
// comes from the exact polynomials (7YCCJ2).
func TestAllMarginDiscreteResonanceIOScaleCrossing(t *testing.T) {
	c, s := 0.999*math.Cos(2.8), 0.999*math.Sin(2.8)
	loop := func(k int) *System {
		sys, err := New(mat.NewDense(2, 2, []float64{c, -s, s, c}), mat.NewDense(2, 1, []float64{0, math.Ldexp(1, k/2)}), mat.NewDense(1, 2, []float64{-math.Ldexp(1, k-k/2), 0}), mat.NewDense(1, 1, nil), 1)
		if err != nil {
			t.Fatal(err)
		}
		return sys
	}
	bc, bs := new(big.Float).SetPrec(256).SetFloat64(c), new(big.Float).SetPrec(256).SetFloat64(s)
	den := new(big.Float).SetPrec(256).SetFloat64(1)
	den.Sub(den, new(big.Float).Mul(bc, bc)).Sub(den, new(big.Float).Mul(bs, bs))
	ratio, _ := new(big.Float).Quo(bs, den).Float64()
	for _, k := range []int{1000, 1016, 1017, 1020} {
		gm := -20 * (float64(k)*math.Log10(2) + math.Log10(ratio))
		res, err := AllMargin(loop(k))
		if err != nil || len(res.PhaseCrossFreqs) != 1 || math.Abs(res.PhaseCrossFreqs[0]-math.Acos(c)) > 1e-12 || math.Abs(res.GainMargins[0]-gm) > 1e-9 {
			t.Errorf("2^%d: AllMargin = %+v, %v; want [%v] GM %v", k, res, err, math.Acos(c), gm)
		}
	}
}

// TestRefineCrossingExtremeFrequency: the bisection midpoint √(lo·hi)
// underflowed to 0 below about 1e-154 and overflowed above 1e154, so a
// crossing at 1.5e-250 refined to 0 and polish dropped it (UZHTIE census,
// time-scaled rows).
func TestRefineCrossingExtremeFrequency(t *testing.T) {
	for _, c := range []float64{1.5e-250, 1.5e250} {
		got := refineCrossing(c/1.5, c*4/3, func(w float64) float64 { return w/c - 1 })
		if math.Abs(got-c) > 1e-14*c {
			t.Errorf("crossing at %g refined to %g", c, got)
		}
	}
}

// ioScaledLoopD is (a, b·2^eb, c·2^ec, d·2^(eb+ec)) with dt, every entry
// scaled exactly.
func ioScaledLoopD(t *testing.T, a, b, c []float64, d, dt float64, eb, ec int) *System {
	t.Helper()
	n := len(b)
	bs, okB := ldexpExact(b, eb)
	cs, okC := ldexpExact(c, ec)
	ds, okD := ldexpExact([]float64{d}, eb+ec)
	if !okB || !okC || !okD {
		t.Fatalf("scaling 2^%d, 2^%d not exact", eb, ec)
	}
	sys, err := New(mat.NewDense(n, n, append([]float64(nil), a...)), mat.NewDense(n, 1, bs), mat.NewDense(1, n, cs), mat.NewDense(1, 1, ds), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestAllMarginBiproperIOScaleFlatPhaseCrossing: the biproper loop of
// census row nse-rot/56 under B·2^541, C·2^469 has one phase crossing, at
// 2.2008657596e8 (exact, integer polynomial), where its phase is flat to
// within the polish tolerance over about 1%. The pencil of L − L~ on the
// I/O normalisation placed its root 1.3% off and polish accepted it there
// (UZHTIE), so biproper loops keep the stored realization's pencil; within
// the exact scope the crossing comes from the exact phase polynomial and
// neither pencil is used (7YCCJ2).
func TestAllMarginBiproperIOScaleFlatPhaseCrossing(t *testing.T) {
	sys := ioScaledLoopD(t, []float64{-0x1.80bcc0240106bp+49, -0x1.928b438b81e82p+50, -0x1.928b438b81e77p+50, -0x1.a52cc1f0e34c7p+51},
		[]float64{-0x1.29d14689e8f1ep+47, -0x1.3799ee0a90759p+48}, []float64{0x1.0394280d8dd02p+00, -0x1.22c527dd8b10bp+01}, -0x1.7cc309355da7ap-01, 0, 541, 469)
	res, err := AllMargin(sys)
	const w, gm = 220086575.96080953, -6076.500149126846
	if err != nil || len(res.PhaseCrossFreqs) != 1 || math.Abs(res.PhaseCrossFreqs[0]-w) > 1e-9*w || math.Abs(res.GainMargins[0]-gm) > 1e-6 {
		t.Errorf("AllMargin = %+v, %v; want [%v] GM %v", res, err, w, gm)
	}
}

// TestMarginPicksPastOverflowCrossing: census row matched-hid/5-unc-false
// under B·2^560, C·2^467 crosses −180° at 0.92651, where |L| is beyond
// float64 range (exact GM −6167.76 dB), and at 33.95276 (GM −6000.61 dB).
// Margin's pick, the GM closest to 0 dB, is the second (UZHTIE); AllMargin
// takes both GMs from the exact polynomials, the first in dB within range
// though |L| is not (7YCCJ2; independent Fraction check exactmarg.py).
func TestMarginPicksPastOverflowCrossing(t *testing.T) {
	sys := ioScaledLoopD(t, []float64{0x1.f6fe5b7dc543ep-01, 0x1.00834b6426005p-07, 0, 0, 0, 0, -0x1.7ae1d1c57a16bp-01, -0x1.00834b6426005p-07, 0x1.f6fe5b7dc543ep-01, 0x1.8197c15b85c44p+08, 0x1p+00, 0, 0, 0x1.5dfe3c9f0d497p-02, 0, 0, 0x1.fc3c74e0c3aa1p-01, 0x1.52ac86e5d847cp-08, 0, 0, -0x1.2e73dd8e424cbp+00, 0, 0, -0x1.52ac86e5d847cp-08, 0x1.fc3c74e0c3aa1p-01, 0x1.3bfd055769e8dp+08, 0x1.fef3da7fd7982p+01, 0x1.0d371215bf6p-04, 0, 0, 0, 0, 0x1.fde7b4ffaf303p-01, 0x1.9d1690f6b327fp-07, -0x1.22b55bd4ed7c5p+00, 0, 0, 0, 0, -0x1.9d1690f6b327fp-07, 0x1.fde7b4ffaf303p-01, 0x1.4f2a42cc80ae6p+01, 0, 0, 0, 0, 0, 0, 0x1.fdd1d80f1a271p-01},
		[]float64{0, 0, 0, 0x1.469b14e4aea91p-45, 0, 0x1.469b14e4aea91p-45, 0}, []float64{0x1.f60504b944b6cp+08, 0x1.fb7f2dbee2a1fp+01, 0x1.8197c15b85c44p+08, 0x1p+00, 0, 0, -0x1.0ecef0c876e38p+01}, 0, 0x1.47ae147ae147bp-07, 560, 467)
	res, err := AllMargin(sys)
	if err != nil || len(res.PhaseCrossFreqs) != 2 || math.Abs(res.GainMargins[0]+6167.763860619196) > 1e-6 || math.Abs(res.GainMargins[1]+6000.607116700302) > 1e-6 {
		t.Errorf("AllMargin = %+v, %v; want GM [−6167.763860619196 −6000.607116700302]", res, err)
	}
	m, err := Margin(sys)
	const w, gm = 33.95275772149026, -6000.607116700302
	if err != nil {
		t.Fatalf("Margin: %v", err)
	}
	if got, ok := m.PhaseCrossover(); !ok || math.Abs(got-w) > 1e-9*w || math.Abs(m.GainMargin-gm) > 1e-6 {
		t.Errorf("Margin GM %v at %v (%v), want %v at %v", m.GainMargin, got, ok, gm, w)
	}
}
