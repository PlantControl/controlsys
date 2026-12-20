package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Frozen references below are e^{−sτ}, z^{−k} and delayed responses
// rounded from 448+ bits (plus the bits of ωτ), equal to a 704+-bit run
// (census/nafkue/gen, NAFKUE).

func entryErrWithin(t *testing.T, name string, got, want complex128, tol float64) {
	t.Helper()
	if d := cmplx.Abs(got - want); !(d <= tol*cmplx.Abs(want)) {
		t.Errorf("%s: got %v, want %v: %.3g ε relative, tolerance %g ε", name, got, want, d/cmplx.Abs(want)/termsEps, tol/termsEps)
	}
}

func TestDelayFactorExact(t *testing.T) {
	const tol = 4 * termsEps
	for _, c := range []struct {
		name       string
		sr, w, tau float64
		want       complex128
	}{
		{"ωτ=10", 0, 100, 0.1, complex(-0.8390715290764521, 0.5440211108893703)},
		{"ωτ=1e3", 0, 1e4, 0.1, complex(0.5623790762906571, -0.8268795405320338)},
		{"ωτ=1e5", 0, 1e6, 0.1, complex(-0.9993608074384109, -0.035748797966468945)},
		{"ωτ=1e11", 0, 1e12, 0.1, complex(0.3708426368735738, -0.9286957191010706)},
		{"ωτ=1e15", 0, 1e16, 0.1, complex(-0.5600224863303108, -0.8284774075401313)},
		{"below 2^29", 0, 5.3e8, 1, complex(0.5289365521456134, 0.8486613716932748)},
		{"above 2^29", 0, 5.4e8, 1, complex(-0.1229858028989194, -0.9924084301764612)},
		{"ωτ=3e19", 0, 1e20, 0.3, complex(-0.680094334998019, -0.7331246111702991)},
		{"Re sτ=600", 6000, 3, 0.1, complex(2.5320205377376622e-261, -7.832457370783099e-262)},
		{"Re sτ=-600", -6000, 3, 0.1, complex(3.604503967690166e+260, -1.1150037390682826e+260)},
		{"off axis", 0.5, 1e4, 0.1, complex(0.5349515250912049, -0.7865521494717013)},
		{"off axis left", -0.7, 1e9, 0.37, complex(1.2162588927306883, 0.4465212896007594)},
	} {
		entryErrWithin(t, c.name, delayFactor(complex(c.sr, c.w), c.tau), c.want, tol)
	}
	if got := delayFactor(0, 0.1); got != 1 {
		t.Errorf("delayFactor(0) = %v, want 1", got)
	}
}

func TestDelayFactorSumExact(t *testing.T) {
	got := delayFactorSum(complex(0, 1e4), dd{0.1, 0}.addExact(0.2))
	entryErrWithin(t, "τ=0.1+0.2", got, complex(-0.975682199885787, -0.21918997428265558), 4*termsEps)
	if r := delayFactor(complex(0, 1e4), 0.1+0.2); cmplx.Abs(r-got) < 100*termsEps {
		t.Errorf("rounded τ sum agrees with exact: %v", r)
	}
}

func TestSampleDelayFactorExact(t *testing.T) {
	const tol = 4 * termsEps
	p := complex(0.955336489125606, 0.29552020666133955)
	pt := frequencyPoint{p: p, q: -cmplx.Conj(p)}
	for _, c := range []struct {
		k    float64
		want complex128
	}{
		{1, complex(0.8253356149096783, -0.5646424733950354)},
		{7, complex(-0.49026082134069976, 0.871575772413588)},
		{1e6, complex(0.977074749941783, 0.21289653126860036)},
		{1 << 40, complex(-0.9687602371752289, 0.24799919932974457)},
	} {
		entryErrWithin(t, "circle", pt.sampleDelayFactor(c.k), c.want, tol)
	}
	p1 := complex(0.43502975901051444, 0.900416075364747)
	entryErrWithin(t, "circle k=1", frequencyPoint{p: p1, q: -cmplx.Conj(p1)}.sampleDelayFactor(1), complex(-0.6214982175505075, -0.7834155765502382), termsEps)
	entryErrWithin(t, "plain 1.1+0.3i k=50", pointAt(complex(1.1, 0.3)).sampleDelayFactor(50), complex(0.0010405463803334664, -0.0009620710920014088), tol)
	entryErrWithin(t, "plain 0.9-0.2i k=1000", pointAt(complex(0.9, -0.2)).sampleDelayFactor(1000), complex(6.293943394241835e+34, -1.8480186322344058e+35), tol)
	if got := pointAt(1e-200).sampleDelayFactor(2); !cmplx.IsInf(got) {
		t.Errorf("1e-200^-2 = %v, want Inf", got)
	}
	if got := pointAt(1e200).sampleDelayFactor(2); got != 0 {
		t.Errorf("1e200^-2 = %v, want 0", got)
	}
	if got := pointAt(0).sampleDelayFactor(3); !cmplx.IsInf(got) {
		t.Errorf("0^-3 = %v, want Inf", got)
	}
	if got := pt.sampleDelayFactor(-3); got != pt.delayFactor(-3) {
		t.Errorf("k = -3: %v, want base %v", got, pt.delayFactor(-3))
	}
	if got := pt.sampleDelayFactor(0x1p53); got != pt.delayFactor(0x1p53) {
		t.Errorf("k = 2^53: %v, want base %v", got, pt.delayFactor(0x1p53))
	}
}

func firstOrderLag(t *testing.T, dt float64) *System {
	t.Helper()
	a := -1.0
	if dt > 0 {
		a = 0.5
	}
	sys, err := New(mat.NewDense(1, 1, []float64{a}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// freqResponseWithinBar checks FreqResponse and EvalFr of sys at w against
// want: nil, and within tol relative.
func freqResponseWithinBar(t *testing.T, name string, sys *System, w float64, want []complex128, tol float64) {
	t.Helper()
	resp, err := sys.FreqResponse([]float64{w})
	if err != nil {
		t.Fatalf("%s: FreqResponse: %v", name, err)
	}
	g, err := sys.EvalFr(complex(0, w))
	if err != nil {
		t.Fatalf("%s: EvalFr: %v", name, err)
	}
	_, m, _ := sys.Dims()
	for k, v := range want {
		entryErrWithin(t, name, resp.At(0, k/m, k%m), v, tol)
		if g[k/m][k%m] != resp.At(0, k/m, k%m) {
			t.Errorf("%s: EvalFr %v differs from FreqResponse %v", name, g[k/m][k%m], resp.At(0, k/m, k%m))
		}
	}
}

func TestFreqResponseInputDelayExactPhase(t *testing.T) {
	sys := firstOrderLag(t, 0)
	sys.InputDelay = []float64{0.1}
	for _, c := range []struct {
		w    float64
		want complex128
	}{
		{100, complex(0.005355768379148143, 0.008444272974556003)},
		{1e4, complex(-8.268232943561718e-05, -5.624617586200927e-05)},
		{1e6, complex(-3.574979732724063e-08, 9.993607716886137e-07)},
		{1e12, complex(-9.286957191006998e-13, -3.7084263687450254e-13)},
		{1e16, complex(-8.284774075401314e-17, 5.600224863303107e-17)},
	} {
		freqResponseWithinBar(t, "InputDelay 0.1", sys, c.w, []complex128{c.want}, 6*termsEps)
	}
}

func TestFreqResponseIODelaySumExactPhase(t *testing.T) {
	sys := firstOrderLag(t, 0)
	sys.InputDelay = []float64{0.1}
	sys.OutputDelay = []float64{0.2}
	freqResponseWithinBar(t, "InputDelay 0.1 OutputDelay 0.2", sys, 1e4, []complex128{complex(-2.1928754030976876e-05, 9.75660271131756e-05)}, 6*termsEps)
}

func TestEvalFrIODelayOffAxisExact(t *testing.T) {
	sys := firstOrderLag(t, 0)
	sys.InputDelay = []float64{0.1}
	g, err := sys.EvalFr(complex(0.5, 1e4))
	if err != nil {
		t.Fatal(err)
	}
	entryErrWithin(t, "s=0.5+1e4j", g[0][0], complex(-7.864718890473201e-05, -5.35069495874562e-05), 6*termsEps)
}

func TestFreqResponseIODelayMatrixExactPhase(t *testing.T) {
	sys, err := New(mat.NewDense(2, 2, []float64{-1, 2, -0.5, -3}), mat.NewDense(2, 2, []float64{1, 0, 0.5, 2}),
		mat.NewDense(2, 2, []float64{1, 0.25, 0, 1}), mat.NewDense(2, 2, []float64{0, 0.1, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.Delay = mat.NewDense(2, 2, []float64{0.1, 0.25, 0, 1.3})
	sys.InputDelay = []float64{0.05, 0}
	sys.OutputDelay = []float64{0.7, 0.01}
	freqResponseWithinBar(t, "2×2 I/O delays", sys, 3e5, []complex128{
		complex(2.469435073222573e-07, 3.7418603534761543e-06),
		complex(0.05422628866008447, -0.08402088797064346),
		complex(1.6169448800323142e-06, -4.0406315405905216e-07),
		complex(4.163917952592307e-06, -5.206364540163044e-06),
	}, 8*termsEps)
}

// bigDiscreteDelayedLag is h(z)·z^{−k} for h = 1/(z − 0.5) at z = p/conj(p)
// of production's p, at 512 bits: z and z^{−k} are rational in p.
func bigDiscreteDelayedLag(p complex128, k int64) complex128 {
	const prec = 512
	nf := func(x float64) *big.Float { return new(big.Float).SetPrec(prec).SetFloat64(x) }
	z := func() *big.Float { return new(big.Float).SetPrec(prec) }
	type bc struct{ re, im *big.Float }
	mul := func(x, y bc) bc {
		return bc{z().Sub(z().Mul(x.re, y.re), z().Mul(x.im, y.im)), z().Add(z().Mul(x.re, y.im), z().Mul(x.im, y.re))}
	}
	inv := func(x bc) bc {
		n := z().Add(z().Mul(x.re, x.re), z().Mul(x.im, x.im))
		return bc{z().Quo(x.re, n), z().Quo(z().Neg(x.im), n)}
	}
	pc := bc{nf(real(p)), nf(imag(p))}
	pb := bc{nf(real(p)), nf(-imag(p))}
	zz := mul(pc, inv(pb))
	h := inv(bc{z().Sub(zz.re, nf(0.5)), zz.im})
	r, b := bc{nf(1), nf(0)}, inv(zz)
	for e := k; e > 0; e >>= 1 {
		if e&1 == 1 {
			r = mul(r, b)
		}
		b = mul(b, b)
	}
	g := mul(h, r)
	re, _ := g.re.Float64()
	im, _ := g.im.Float64()
	return complex(re, im)
}

// The reference is formed from this arch's p, since z^{−k} moves by 2kε
// under a 1-ulp change of p.
func TestFreqResponseDiscreteInputDelayExact(t *testing.T) {
	sys := firstOrderLag(t, 0.1)
	for _, k := range []float64{3, 1e6, 1 << 40} {
		sys.InputDelay = []float64{k}
		for _, w := range []float64{0.7, 29} {
			resp, err := sys.FreqResponse([]float64{w})
			if err != nil {
				t.Fatalf("k=%g ω=%g: %v", k, w, err)
			}
			pt := newTimeDomain(sys.Dt).frequencyPoint(w)
			entryErrWithin(t, "discrete InputDelay", resp.At(0, 0, 0), bigDiscreteDelayedLag(pt.p, int64(k)), 8*termsEps)
		}
	}
}

func TestHugeSampleDelayFactor(t *testing.T) {
	const h = math.Sqrt2 / 2
	for _, p := range []complex128{1, -1, 1i, -1i, complex(h, h), complex(h, -h)} {
		pt := frequencyPoint{p: p, q: -cmplx.Conj(p)}
		if f := pt.delayFactor(math.MaxFloat64); f != 1 {
			t.Errorf("z=%v: got %v, want 1", p/cmplx.Conj(p), f)
		}
	}
	for _, z := range []complex128{-1, 1i, -1i} {
		if f := pointAt(z).sampleDelayFactor(math.MaxFloat64); f != 1 {
			t.Errorf("plain z=%v: got %v, want 1", z, f)
		}
	}
	for _, w := range []float64{0x1p-1023, -0x1p-960} {
		f := newTimeDomain(1).frequencyPoint(w).sampleDelayFactor(1e308)
		entryErrWithin(t, "huge delay", f, cmplx.Rect(1, -1e308*w), 8*termsEps)
	}
	p := complex(0x1p-1024, 1)
	pt := frequencyPoint{p: p, q: -cmplx.Conj(p)}
	entryErrWithin(t, "near z=-1", pt.delayFactor(0x1p1023), cmplx.Rect(1, 1), 8*termsEps)
}

func TestHugeSampleDelayResponse(t *testing.T) {
	sys, err := NewGain(mat.NewDense(1, 1, []float64{.5}), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{0x1p1023}); err != nil {
		t.Fatal(err)
	}
	// kω = 1 at the first point. At the second even kω overflows.
	omega := []float64{0x1p-1023, 2.5}
	for _, s := range nyquistDelayForms(t, sys) {
		fr, err := s.FreqResponse(omega)
		if !errors.Is(err, ErrAccuracyUnverified) || fr == nil {
			t.Fatalf("FreqResponse internal=%v: got %+v, %v", s.HasInternalDelay(), fr, err)
		}
		entryErrWithin(t, "FreqResponse", fr.At(0, 0, 0), cmplx.Rect(.5, -1), 8*termsEps)
		if v := fr.At(1, 0, 0); !(math.Abs(cmplx.Abs(v)-.5) <= 8*termsEps) {
			t.Errorf("internal=%v: H(2.5)=%v, want modulus .5", s.HasInternalDelay(), v)
		}
		r, err := s.Nyquist(omega, 0)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.RHPPoles != 0 || r.Encirclements != 0 || r.RHPZerosCL != 0 {
			t.Fatalf("Nyquist internal=%v: got %+v, %v", s.HasInternalDelay(), r, err)
		}
		entryErrWithin(t, "Nyquist", r.Contour[0], cmplx.Rect(.5, -1), 8*termsEps)
	}
	sys.D.RawMatrix().Data[0] = 2
	for _, s := range nyquistDelayForms(t, sys) {
		if _, err := s.Nyquist(omega, 0); !errors.Is(err, ErrDelayUnsupported) {
			t.Fatalf("unresolved winding internal=%v: got %v, want ErrDelayUnsupported", s.HasInternalDelay(), err)
		}
	}
}

func TestFreqResponseDiscreteIODelayMatrixExact(t *testing.T) {
	sys, err := New(mat.NewDense(1, 1, []float64{0.5}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputDelay = []float64{3, 3}
	sys.OutputDelay = []float64{0, 4}
	sys.Delay = mat.NewDense(2, 2, []float64{0, 0, 0, 1000})
	const w = 7.3
	resp, err := sys.FreqResponse([]float64{w})
	if err != nil {
		t.Fatal(err)
	}
	p := newTimeDomain(sys.Dt).frequencyPoint(w).p
	for k, d := range []int64{3, 3, 7, 1007} {
		entryErrWithin(t, "discrete I/O delay matrix", resp.At(0, k/2, k%2), bigDiscreteDelayedLag(p, d), 8*termsEps)
	}
}

// z = 0 is an exact pole of z^{−k}: delayed entries are Inf with nil, an
// undelayed one keeps its value.
func TestEvalFrDiscreteIODelayPoleAtZero(t *testing.T) {
	sys, err := New(mat.NewDense(1, 1, []float64{0.5}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 2, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputDelay = []float64{3, 0}
	g, err := sys.EvalFr(0)
	if err != nil {
		t.Fatal(err)
	}
	if v := g[0][0]; real(v) != math.Inf(1) || imag(v) != math.Inf(1) {
		t.Errorf("delayed entry at z = 0: %v, want cmplx.Inf()", v)
	}
	if v := g[0][1]; v != -2 {
		t.Errorf("undelayed entry at z = 0: %v, want -2", v)
	}
}

func TestFreqResponseIODelayOverflow(t *testing.T) {
	sys := firstOrderLag(t, 0)
	sys.InputDelay = []float64{10}
	if resp, err := sys.FreqResponse([]float64{1, 1e308}); resp != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("FreqResponse at ωτ = 1e309: %v, %v; want nil, ErrOverflow", resp, err)
	}
	if g, err := sys.EvalFr(complex(0, 1e308)); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("EvalFr at ωτ = 1e309: %v, %v; want nil, ErrOverflow", g, err)
	}
	if resp, err := sys.FreqResponse([]float64{1, math.Inf(1)}); resp != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("FreqResponse at ω = +Inf: %v, %v; want nil, ErrOverflow", resp, err)
	}
	if g, err := sys.EvalFr(complex(0, math.Inf(1))); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("EvalFr at s = j·Inf: %v, %v; want nil, ErrOverflow", g, err)
	}
	if g, err := sys.EvalFr(complex(-1e4, 1)); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("EvalFr at e^{1e5}: %v, %v; want nil, ErrOverflow", g, err)
	}
	if _, err := sys.FreqResponse([]float64{1e300}); err != nil {
		t.Errorf("FreqResponse at ωτ = 1e301: %v", err)
	}
	d := firstOrderLag(t, 0.1)
	d.InputDelay = []float64{40}
	if g, err := d.EvalFr(1e-10); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("discrete EvalFr at z = 1e-10, k = 40: %v, %v; want nil, ErrOverflow", g, err)
	}
}

func TestIODelayErrPropagatesOverflow(t *testing.T) {
	const w = 1e308
	lag := func() *System {
		sys := firstOrderLag(t, 0)
		sys.InputDelay = []float64{10}
		return sys
	}
	desc, err := NewDescriptor(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	desc.InputDelay = []float64{10}
	h, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 2, []float64{1, 0.5}), mat.NewDense(2, 1, []float64{1, 0.3}), mat.NewDense(2, 2, []float64{0, 0, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	lft, err := SetDelayModel(h, []float64{0.3})
	if err != nil {
		t.Fatal(err)
	}
	lft.InputDelay = []float64{10}
	for name, sys := range map[string]*System{"descriptor": desc, "internal delay": lft} {
		if resp, err := sys.FreqResponse([]float64{w}); resp != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("%s FreqResponse: %v, %v; want ErrOverflow", name, resp, err)
		}
		if g, err := sys.EvalFr(complex(0, w)); g != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("%s EvalFr: %v, %v; want ErrOverflow", name, g, err)
		}
	}

	e, err := newSISOEval(lag())
	if err != nil {
		t.Fatal(err)
	}
	if v := e.at(w); !cmplx.IsNaN(v) || !errors.Is(e.err, ErrOverflow) {
		t.Errorf("sisoEval.at: %v, %v; want NaN, ErrOverflow", v, e.err)
	}
	if v, ok := e.atComplex(complex(-1e4, 1), false); ok {
		t.Errorf("sisoEval.atComplex at e^{1e5}: %v, ok", v)
	}

	sys := lag()
	path := &nyquistPath{sys: sys, eval: newFrequencyEvaluator(sys).pointEval(), buf: make([]complex128, 1), ioDelay: effectiveIODelayMatrix(sys, 1, 1, true)}
	if _, err := path.at(complex(0, w)); !errors.Is(err, ErrOverflow) {
		t.Errorf("nyquistPath.at: %v; want ErrOverflow", err)
	}
	if _, err := newSigmaEvaluator(sys, 1, 1, 1).sigma(w, false); !errors.Is(err, ErrOverflow) {
		t.Errorf("sigmaEvaluator.sigma: %v; want ErrOverflow", err)
	}
	dl, err := newDelayLFT(lft)
	if err != nil {
		t.Fatal(err)
	}
	if v := dl.sigma(w); !math.IsNaN(v) || !errors.Is(dl.err, ErrOverflow) {
		t.Errorf("delayLFT.sigma: %v, %v; want NaN, ErrOverflow", v, dl.err)
	}
	var pp pidtunePlantPoint
	for _, x := range []float64{1, 1, w} {
		h, err := pp.at(sys, x)
		if x == w && (h != 0 || !errors.Is(err, ErrOverflow)) {
			t.Errorf("pidtunePlantPoint.at: %v, %v; want 0, ErrOverflow", h, err)
		}
	}
}

func ioDelayBenchSystem(b *testing.B, dt float64, delays []float64) *System {
	a := []float64{-1, 2, 0, 0.3, -0.5, -3, 0.2, 0, 0, 0.1, -2, 1, 0.4, 0, -1, -4}
	if dt > 0 {
		for i := range a {
			a[i] /= 10
		}
	}
	sys, err := New(mat.NewDense(4, 4, a), mat.NewDense(4, 2, []float64{1, 0, 0.5, 2, 0, 1, 1, 0.3}),
		mat.NewDense(2, 4, []float64{1, 0.25, 0, 1, 0, 1, 0.5, 0}), mat.NewDense(2, 2, []float64{0, 0.1, 0, 0}), dt)
	if err != nil {
		b.Fatal(err)
	}
	sys.Delay = mat.NewDense(2, 2, []float64{delays[0], delays[1], 0, delays[2]})
	sys.InputDelay = []float64{delays[3], 0}
	sys.OutputDelay = []float64{delays[4], delays[5]}
	return sys
}

func BenchmarkFreqResponse_IODelayMIMO(b *testing.B) {
	sys := ioDelayBenchSystem(b, 0, []float64{0.1, 0.25, 1.3, 0.05, 0.7, 0.01})
	omega := logspace(-1, 4, 200)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.FreqResponse(omega); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFreqResponse_IODelayDiscrete(b *testing.B) {
	sys := ioDelayBenchSystem(b, 0.1, []float64{1, 3, 20, 2, 7, 1})
	omega := logspace(-2, math.Log10(31), 200)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.FreqResponse(omega); err != nil {
			b.Fatal(err)
		}
	}
}

// Where ωτ is exact the factor is the rounded-argument one, and the delayed
// response keeps its bits from before the exact factor (NAFKUE), with the
// arm64 compiler's fused product.
func TestFreqResponseIODelayExactProductBitwise(t *testing.T) {
	sys := firstOrderLag(t, 0)
	sys.InputDelay = []float64{0.1875}
	want := map[float64]complex128{
		0.375: complex(0.8514486596633207, -0.3895478259786054),
		1.25:  complex(0.26628908487044817, -0.5650964746995717),
		1.75:  complex(0.09419770033910815, -0.4871146060268259),
	}
	if hasFMA {
		want = map[float64]complex128{
			0.375: complex(0.8514486596633207, -0.3895478259786053),
			1.25:  complex(0.26628908487044817, -0.5650964746995716),
			1.75:  complex(0.09419770033910814, -0.4871146060268258),
		}
	}
	for w, v := range want {
		resp, err := sys.FreqResponse([]float64{w})
		if err != nil {
			t.Fatal(err)
		}
		if got := resp.At(0, 0, 0); got != v {
			t.Errorf("ω = %g: %v, want %v bitwise", w, got, v)
		}
	}
}
