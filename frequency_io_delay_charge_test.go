package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The explicit FreqResponse/EvalFr certificate charges each I/O delay
// factor it multiplies a certified entry by (ZTL3UH: T5, T6 of the PPXVDS
// charges ruling), so a nil holds for the delayed entry at any ωτ.

// ioChargeModel is a non-symmetric 2-state SISO model with I/O delays
// delay (Delay), in (InputDelay) and out (OutputDelay); 0 leaves one unset.
func ioChargeModel(t *testing.T, dt, delay, in, out float64) *System {
	t.Helper()
	sys, err := New(
		mat.NewDense(2, 2, []float64{-1, 2, -0.5, -3}),
		mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, -2}),
		mat.NewDense(1, 1, []float64{0.25}), dt)
	if err != nil {
		t.Fatal(err)
	}
	setIOChargeDelays(t, sys, delay, in, out)
	return sys
}

func setIOChargeDelays(t *testing.T, sys *System, delay, in, out float64) {
	t.Helper()
	if delay != 0 {
		if err := sys.SetDelay(mat.NewDense(1, 1, []float64{delay})); err != nil {
			t.Fatal(err)
		}
	}
	if in != 0 {
		if err := sys.SetInputDelay([]float64{in}); err != nil {
			t.Fatal(err)
		}
	}
	if out != 0 {
		if err := sys.SetOutputDelay([]float64{out}); err != nil {
			t.Fatal(err)
		}
	}
}

func wantUnverifiedFR(t *testing.T, name string, resp *FreqResponseMatrix, err error) {
	t.Helper()
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil {
		t.Errorf("%s: got %v (value %v), want a value with ErrAccuracyUnverified", name, err, resp != nil)
	}
}

func wantUnverifiedEval(t *testing.T, name string, g [][]complex128, err error) {
	t.Helper()
	if !errors.Is(err, ErrAccuracyUnverified) || g == nil {
		t.Errorf("%s: got %v (value %v), want a value with ErrAccuracyUnverified", name, err, g != nil)
	}
}

// TestIODelayFactorErrThreeDelaySum holds delayFactorSum of a delay
// summed from three stored delays, whose low part ioDelaySum rounds, to
// ioDelayFactorErr. The frozen sum has lo = 2u·hi, the largest, and its
// phase error is 1.14 times ε²·ωτ, the charge before ZTL3UH.
func TestIODelayFactorErrThreeDelaySum(t *testing.T) {
	check := func(d, a, b, w float64) {
		t.Helper()
		const p = 2400
		tau := dd{d, 0}.addExact(a).addExact(b)
		s := complex(0, w)
		f := delayFactorSum(s, tau)
		ex := boundBF(p).Add(boundF(p, d), boundF(p, a))
		ex.Add(ex, boundF(p, b))
		c, sn := boundCis(boundBF(p).Mul(ex, boundF(p, w)))
		dr := boundBF(384).Sub(boundF(384, real(f)), c)
		di := boundBF(384).Add(boundF(384, imag(f)), sn)
		e := math.Hypot(boundF64(dr), boundF64(di)) + complexProductErr
		if !(e <= ioDelayFactorErr(s, tau)) {
			t.Errorf("τ = %x + %x + %x, ω = %x: %.4g over the I/O charge %.4g", math.Float64bits(d), math.Float64bits(a), math.Float64bits(b), math.Float64bits(w), e, ioDelayFactorErr(s, tau))
		}
	}
	check(math.Float64frombits(0x3ff0000000000002), 0x1p-53, math.Float64frombits(0x3c9fffc75e94ce65), math.Float64frombits(0x44faefe04f8155fd))
	rng := rand.New(rand.NewPCG(5, 11))
	for range 200 {
		d := 1 + rng.Float64()
		a := math.Ldexp(1+rng.Float64(), -rng.IntN(30))
		b := math.Ldexp(1+rng.Float64(), -rng.IntN(60))
		check(d, a, b, math.Ldexp(1+rng.Float64(), 58+rng.IntN(30)))
	}
}

// TestFreqResponseIODelaySumLargePhase: a summed delay at ωτ = 2⁷⁰ is
// formed to about ε²·ωτ = 2⁻³⁴ of phase, far outside δ, so the point is
// unverified on every tier (double, double-double, exact); at ω = 10 the
// charge fits and the delayed value is the delay-free one times the
// factor, as before the charge.
func TestFreqResponseIODelaySumLargePhase(t *testing.T) {
	sys := ioChargeModel(t, 0, 0.1, 0.2, 0.3)
	free := ioChargeModel(t, 0, 0, 0, 0)
	resp, err := sys.FreqResponse([]float64{10})
	if err != nil {
		t.Fatalf("ω = 10: %v", err)
	}
	h, err := free.FreqResponse([]float64{10})
	if err != nil {
		t.Fatal(err)
	}
	want := delayedEntry(h.Data[0], delayFactorSum(complex(0, 10), ioDelaySum(sys, 0, 0)))
	if resp.Data[0] != want {
		t.Errorf("ω = 10: got %v, want %v", resp.Data[0], want)
	}
	w := 0x1p70 / 0.6
	resp, err = sys.FreqResponse([]float64{w})
	wantUnverifiedFR(t, "FreqResponse ωτ = 2^70", resp, err)
	g, err := sys.EvalFr(complex(0, w))
	wantUnverifiedEval(t, "EvalFr ωτ = 2^70", g, err)
	g, err = sys.EvalFr(complex(1e-3, w))
	wantUnverifiedEval(t, "EvalFr off the axis, ωτ = 2^70", g, err)
}

// TestFreqResponseIODelayHessenbergSweep runs the charge through the
// Hessenberg sweep's certificate: a 20-state single-input model over a
// grid with one point at ωτ = 2⁷⁰.
func TestFreqResponseIODelayHessenbergSweep(t *testing.T) {
	const n = 20
	a := make([]float64, n*n)
	for i := range n {
		for j := range n {
			a[i*n+j] = float64((i*7+j*3)%11-5) / 16
		}
		a[i*n+i] -= 8
	}
	b := make([]float64, n)
	c := make([]float64, n)
	for i := range n {
		b[i] = float64(i%3+1) / 4
		c[i] = float64((i*5)%7-3) / 8
	}
	sys, err := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, b), mat.NewDense(1, n, c), mat.NewDense(1, 1, []float64{0.5}), 0)
	if err != nil {
		t.Fatal(err)
	}
	setIOChargeDelays(t, sys, 0.1, 0.2, 0.3)
	omega := make([]float64, 60)
	for k := range omega {
		omega[k] = math.Pow(10, -2+4*float64(k)/float64(len(omega)-1))
	}
	if _, ok := newFrequencyEvaluator(sys).pointSolver(len(omega)).(*hessenbergSweep); !ok {
		t.Fatal("grid does not take the Hessenberg sweep")
	}
	if _, err := sys.FreqResponse(omega); err != nil {
		t.Fatalf("in-range sweep: %v", err)
	}
	omega[len(omega)/2] = 0x1p70 / 0.6
	resp, err := sys.FreqResponse(omega)
	wantUnverifiedFR(t, "sweep with ωτ = 2^70", resp, err)
}

// TestFreqResponseIODelayStaticGain: a model without states is its D,
// charged as a rounding of it: nil at ω = 1, unverified at ωτ = 2⁷⁰, and
// unverified where D is subnormal, as the delayed product's underflow
// exceeds δ = u|D|.
func TestFreqResponseIODelayStaticGain(t *testing.T) {
	static := func(d float64) *System {
		sys, err := New(nil, nil, nil, mat.NewDense(1, 1, []float64{d}), 0)
		if err != nil {
			t.Fatal(err)
		}
		setIOChargeDelays(t, sys, 0.1, 0.2, 0.3)
		return sys
	}
	sys := static(1.5)
	if _, err := sys.FreqResponse([]float64{1}); err != nil {
		t.Errorf("ω = 1: %v", err)
	}
	resp, err := sys.FreqResponse([]float64{0x1p70 / 0.6})
	wantUnverifiedFR(t, "ωτ = 2^70", resp, err)
	if _, err := static(0x1p-1000).FreqResponse([]float64{1.7}); err != nil {
		t.Errorf("D = 2^-1000: %v", err)
	}
	resp, err = static(0x1p-1030).FreqResponse([]float64{1.7})
	wantUnverifiedFR(t, "D = 2^-1030", resp, err)
	zero, err := New(nil, nil, nil, mat.NewDense(1, 2, []float64{0, 1.5}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := zero.SetInputDelay([]float64{0.3, 0.3}); err != nil {
		t.Fatal(err)
	}
	if _, err := zero.FreqResponse([]float64{1}); err != nil {
		t.Errorf("D = [0, 1.5]: %v", err)
	}
}

// TestEvalFrIODelaySubnormalFactor: off the axis e^{−Re(s)τ} below the
// normal range has no relative accuracy, so the point is unverified, also
// just below it (Re(s)τ = 709.5, |f| = 2^-1023.6) where the product's
// underflow alone would fit δ of a large gain; at Re(s)τ = 600 it is
// normal and charged.
func TestEvalFrIODelaySubnormalFactor(t *testing.T) {
	sys := ioChargeModel(t, 0, 0.1, 0.2, 0.3)
	if _, err := sys.EvalFr(complex(1000, 1)); err != nil {
		t.Errorf("Re(s)τ = 600: %v", err)
	}
	g, err := sys.EvalFr(complex(745/0.6, 1))
	wantUnverifiedEval(t, "Re(s)τ = 745", g, err)
	gain, err := New(nil, nil, nil, mat.NewDense(1, 1, []float64{1000}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := gain.SetInputDelay([]float64{0.6}); err != nil {
		t.Fatal(err)
	}
	g, err = gain.EvalFr(complex(709.5/0.6, 1))
	wantUnverifiedEval(t, "gain, Re(s)τ = 709.5", g, err)
}

// TestFreqResponseIODelayDiscreteCharge: z^{−k} is formed to ε below 2⁵²
// samples and charged; from 2⁵² it is the rounded-argument factor and the
// point is refused. Off the circle |z^{−k}| below the normal range is
// refused too.
func TestFreqResponseIODelayDiscreteCharge(t *testing.T) {
	if _, err := ioChargeModel(t, 0.1, 0x1p40, 0, 0).FreqResponse([]float64{3}); err != nil {
		t.Errorf("k = 2^40: %v", err)
	}
	resp, err := ioChargeModel(t, 0.1, 0x1p52, 0, 0).FreqResponse([]float64{3})
	wantUnverifiedFR(t, "k = 2^52", resp, err)
	sys := ioChargeModel(t, 0.1, 1000, 0, 0)
	if _, err := sys.EvalFr(1.5); err != nil {
		t.Errorf("z = 1.5, k = 1000: %v", err)
	}
	sys = ioChargeModel(t, 0.1, 2000, 0, 0)
	g, err := sys.EvalFr(1.5)
	wantUnverifiedEval(t, "z = 1.5, k = 2000", g, err)
}

// TestIODelayChargeExactFactor: where the factor is exactly 1 (s = 0,
// z = 1), and at z = 0, whose delayed entry is the exact pole Inf, nothing
// is charged; elsewhere a continuous channel is charged ioDelayFactorErr
// of its exact delay sum, and a discrete one 8ε plus the z^{−k} charge.
func TestIODelayChargeExactFactor(t *testing.T) {
	c := ioChargeModel(t, 0, 0.1, 0.2, 0.3)
	d := ioChargeModel(t, 0.1, 3, 2, 1)
	for _, tc := range []struct {
		name string
		sys  *System
		pt   frequencyPoint
		rel  float64
	}{
		{"s = 0", c, pointAt(0), 0},
		{"no delay", ioChargeModel(t, 0, 0, 0, 0), pointAt(2i), 0},
		{"z = 1", d, pointAt(1), 0},
		{"z = 0", d, pointAt(0), 0},
		{"s = 2j", c, pointAt(2i), ioDelayFactorErr(2i, ioDelaySum(c, 0, 0))},
		{"z on the circle", d, newTimeDomain(0.1).frequencyPoint(3), 8*termsEps + sampleDelayFactorDDErr(6)},
	} {
		rel, abs := ioDelayCharge(tc.sys, tc.pt, 0, 0)
		if rel != tc.rel || (rel == 0) != (abs == 0) {
			t.Errorf("%s: charge (%g, %g), want rel %g", tc.name, rel, abs, tc.rel)
		}
	}
	if got := cmplx.Abs(complex(ioDelayFactorErr(2i, dd{0.6, 0}), 0)); got != 8*termsEps {
		t.Errorf("single stored delay on the axis: %g, want 8ε", got)
	}
}

// TestFreqResponseIODelayPoleLimit: at an exact pole (ω = 1 of an
// undamped pair) the pole limit's finite entry is charged as a rounding
// too: nil at ωτ ≈ 3, unverified at ωτ ≈ 2⁶⁹ with a summed delay; the
// pole entry stays Inf.
func TestFreqResponseIODelayPoleLimit(t *testing.T) {
	model := func(delay float64) *System {
		sys, err := New(
			mat.NewDense(3, 3, []float64{0, 1, 0, -1, 0, 0, 0, 0, -2}),
			mat.NewDense(3, 1, []float64{0, 1, 1}),
			mat.NewDense(2, 3, []float64{1, 0, 0, 0, 0, 3}),
			mat.NewDense(2, 1, []float64{0, 0.5}), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetDelay(mat.NewDense(2, 1, []float64{delay, delay})); err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{0.1}); err != nil {
			t.Fatal(err)
		}
		if err := sys.SetOutputDelay([]float64{0.3, 0.3}); err != nil {
			t.Fatal(err)
		}
		return sys
	}
	resp, err := model(2.5).FreqResponse([]float64{1})
	if err != nil {
		t.Fatalf("ωτ ≈ 3: %v", err)
	}
	if !cmplx.IsInf(resp.Data[0]) {
		t.Errorf("ωτ ≈ 3: pole entry %v, want Inf", resp.Data[0])
	}
	resp, err = model(0x1p69).FreqResponse([]float64{1})
	wantUnverifiedFR(t, "ωτ ≈ 2^69", resp, err)
}
