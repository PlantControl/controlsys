package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The delay-factor charges (delayFactorErr, ioDelayFactorErr,
// sampleDelayFactorDDErr) are derived from the named primitive bounds
// sincosPairErr*, expRelErr and complexProductErr. These tests pin the
// primitives and the composed factors against big.Float references at the
// argument's exponent + 320 bits, by argument regime, on the worst
// arguments found (PPXVDS charges ruling), arguments beside k·π/4 and the
// doubles closest to multiples of π/2. They assert the modulus error of
// the pair, never ulps of one result. A failure means the toolchain
// changed a primitive: derive the charges again; do not loosen these.

func boundBF(prec uint) *big.Float { return new(big.Float).SetPrec(prec) }

func boundF(prec uint, v float64) *big.Float { return boundBF(prec).SetFloat64(v) }

var boundPiCache = map[uint]*big.Float{}

func boundAtanInv(x int64, prec uint) *big.Float {
	sum := boundBF(prec)
	term := boundBF(prec).Quo(boundF(prec, 1), boundBF(prec).SetInt64(x))
	x2 := boundBF(prec).SetInt64(x * x)
	eps := boundBF(prec).SetMantExp(boundF(prec, 1), -int(prec)-8)
	for k := int64(0); ; k++ {
		t := boundBF(prec).Quo(term, boundBF(prec).SetInt64(2*k+1))
		if k%2 == 0 {
			sum.Add(sum, t)
		} else {
			sum.Sub(sum, t)
		}
		if t.Cmp(eps) < 0 {
			return sum
		}
		term.Quo(term, x2)
	}
}

func boundPi(prec uint) *big.Float {
	if v, ok := boundPiCache[prec]; ok {
		return v
	}
	a := boundBF(prec).Mul(boundBF(prec).SetInt64(16), boundAtanInv(5, prec))
	a.Sub(a, boundBF(prec).Mul(boundBF(prec).SetInt64(4), boundAtanInv(239, prec)))
	boundPiCache[prec] = a
	return a
}

// boundCis returns cos θ and sin θ of the exact θ: reduced modulo 2π at
// θ's exponent + 320 bits, then a Taylor series at 2⁻¹⁶ of the remainder
// and sixteen angle doublings at 384 bits.
func boundCis(theta *big.Float) (*big.Float, *big.Float) {
	e := 0
	if theta.Sign() != 0 {
		e = theta.MantExp(nil)
	}
	prec := uint(320)
	if e > 0 {
		prec += uint(e)
	}
	prec = (prec + 63) / 64 * 64
	th := boundBF(prec).Set(theta)
	twoPi := boundBF(prec).Mul(boundPi(prec), boundBF(prec).SetInt64(2))
	k := boundBF(prec).Quo(th, twoPi)
	if k.Sign() >= 0 {
		k.Add(k, boundF(prec, 0.5))
	} else {
		k.Sub(k, boundF(prec, 0.5))
	}
	ki, _ := k.Int(nil)
	r := boundBF(prec).Sub(th, boundBF(prec).Mul(boundBF(prec).SetInt(ki), twoPi))
	const wp = 384
	r.SetPrec(wp)
	const halve = 16
	r.SetMantExp(r, -halve)
	c, s := boundF(wp, 1), boundBF(wp).Set(r)
	term, cterm := boundBF(wp).Set(r), boundF(wp, 1)
	r2 := boundBF(wp).Mul(r, r)
	eps := boundBF(wp).SetMantExp(boundF(wp, 1), -wp-16)
	for i := int64(1); ; i++ {
		cterm.Mul(cterm, r2)
		cterm.Quo(cterm, boundBF(wp).SetInt64((2*i-1)*(2*i)))
		cterm.Neg(cterm)
		c.Add(c, cterm)
		term.Mul(term, r2)
		term.Quo(term, boundBF(wp).SetInt64((2*i)*(2*i+1)))
		term.Neg(term)
		s.Add(s, term)
		if boundBF(wp).Abs(cterm).Cmp(eps) < 0 && boundBF(wp).Abs(term).Cmp(eps) < 0 {
			break
		}
	}
	for range halve {
		s2 := boundBF(wp).Mul(s, c)
		s2.SetMantExp(s2, 1)
		c2 := boundBF(wp).Mul(c, c)
		c2.SetMantExp(c2, 1)
		c2.Sub(c2, boundF(wp, 1))
		c, s = c2, s2
	}
	return c, s
}

// boundExp is e^x at 384 bits.
func boundExp(x *big.Float) *big.Float {
	const wp = 384
	h := 0
	if x.Sign() != 0 {
		if e := x.MantExp(nil) + 16; e > 0 {
			h = e
		}
	}
	r := boundBF(wp).SetMantExp(boundBF(wp).Set(x), -h)
	sum, term := boundF(wp, 1), boundF(wp, 1)
	eps := boundBF(wp).SetMantExp(boundF(wp, 1), -wp-32)
	for k := int64(1); ; k++ {
		term.Mul(term, r)
		term.Quo(term, boundBF(wp).SetInt64(k))
		sum.Add(sum, term)
		if boundBF(wp).Abs(term).Cmp(eps) < 0 {
			break
		}
	}
	for range h {
		sum.Mul(sum, sum)
	}
	return sum
}

func boundF64(v *big.Float) float64 { f, _ := v.Float64(); return f }

// boundPairErr is the modulus error |(cos, sin) − exact| of math.Sincos(x).
func boundPairErr(x float64) float64 {
	sn, cs := math.Sincos(x)
	c, s := boundCis(boundF(2400, x))
	return math.Hypot(boundF64(boundBF(384).Sub(boundF(384, cs), c)), boundF64(boundBF(384).Sub(boundF(384, sn), s)))
}

// boundDelayErr is |f − e^{−sτ}|/|e^{−sτ}| for τ = t.hi + t.lo exactly.
func boundDelayErr(f, s complex128, t dd) float64 {
	const p = 2400
	tau := boundBF(p).Add(boundF(p, t.hi), boundF(p, t.lo))
	c, sn := boundCis(boundBF(p).Mul(tau, boundF(p, imag(s))))
	mag := boundF(384, 1)
	if real(s) != 0 {
		mag = boundExp(boundBF(384).Neg(boundBF(p).Mul(tau, boundF(p, real(s)))))
	}
	const wp = 384
	dr := boundBF(wp).Sub(boundF(wp, real(f)), boundBF(wp).Mul(c, mag))
	di := boundBF(wp).Add(boundF(wp, imag(f)), boundBF(wp).Mul(sn, mag))
	dr.Quo(dr, mag)
	di.Quo(di, mag)
	return math.Hypot(boundF64(dr), boundF64(di))
}

// boundHardArgs returns doubles of the binade 2^(52+e) unusually close to a
// multiple of π/2: m·2^e with m from the continued fraction of
// (π/2)/2^e, and its largest in-range multiple.
func boundHardArgs(e int) []float64 {
	const p = 2600
	a := boundBF(p).Quo(boundPi(p), boundF(p, 2))
	a.SetMantExp(a, -e)
	two53 := new(big.Int).Lsh(big.NewInt(1), 53)
	ai, _ := a.Int(nil)
	pPrev, pCur := big.NewInt(1), new(big.Int).Set(ai)
	for range 80 {
		frac := boundBF(p).Sub(a, boundBF(p).SetInt(ai))
		if frac.Sign() == 0 {
			break
		}
		a = boundBF(p).Quo(boundF(p, 1), frac)
		ai, _ = a.Int(nil)
		pNext := new(big.Int).Add(new(big.Int).Mul(ai, pCur), pPrev)
		if pNext.Cmp(two53) >= 0 {
			break
		}
		pPrev, pCur = pCur, pNext
	}
	var out []float64
	for _, m := range []*big.Int{pCur, pPrev} {
		if m.Sign() <= 0 {
			continue
		}
		j := new(big.Int).Quo(new(big.Int).Sub(two53, big.NewInt(1)), m)
		for _, mult := range []*big.Int{big.NewInt(1), j} {
			x := math.Ldexp(float64(new(big.Int).Mul(m, mult).Int64()), e)
			if x > 0 && !math.IsInf(x, 0) {
				out = append(out, x)
			}
		}
	}
	return out
}

// boundSincosArgs is the pinned Sincos argument set: the worst found per
// regime on arm64 and amd64, the closest doubles to multiples of π/2, and
// doubles beside k·π/4 on both sides, k to 2⁵⁰.
func boundSincosArgs() []float64 {
	var xs []float64
	for _, h := range []uint64{0x428d54f39ce642f8, 0x42e01f83e99d762f, 0x42da5b6d98eec2a2, 0x498a546049bc1622,
		0x48b113d477f6701d, 0x7718dbc50a232fa0, 0x7e61219aa2ec6b45, 0x4111d5a74eac39f2, 0x482504cac51f1eaf} {
		xs = append(xs, math.Float64frombits(h))
	}
	for e := -52; e < 970; e += 64 {
		xs = append(xs, boundHardArgs(e)...)
	}
	for j := 0; j <= 50; j += 2 {
		for _, k := range []float64{math.Ldexp(1, j), math.Ldexp(1, j) + 1, math.Ldexp(3, j)} {
			x := k * (math.Pi / 4)
			xs = append(xs, x, math.Nextafter(x, 0), math.Nextafter(x, math.Inf(1)))
		}
	}
	return xs
}

func TestDelayFactorPrimitiveBounds(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x50505856, 0x4453))
	check := func(x float64) {
		a := math.Abs(x)
		bound := sincosPairErrLarge
		switch {
		case a <= 0.5:
			bound = sincosPairErrSmall
		case a < 0x1p29:
			bound = sincosPairErr
		}
		if e := boundPairErr(x); !(e <= bound) {
			t.Errorf("Sincos(%x = %g): pair modulus error %.3gε, bound %.3gε", math.Float64bits(x), x, e/termsEps, bound/termsEps)
		}
	}
	for _, x := range boundSincosArgs() {
		check(x)
		check(-x)
	}
	for _, rg := range [][2]float64{{-30, -1}, {-1, 29}, {29, 53}, {53, 82}, {82, 1000}} {
		for range 40 {
			check(math.Exp2(rg[0] + (rg[1]-rg[0])*rng.Float64()))
		}
	}
	var xs []float64
	for _, c := range []float64{708, -708, 700, -700, 1e-300, 1e-20, 1e-9} {
		xs = append(xs, c, math.Nextafter(c, 0), math.Nextafter(c, math.Inf(1)))
	}
	for k := -1000; k <= 1000; k += 37 {
		x := float64(k) * math.Ln2
		xs = append(xs, x, math.Nextafter(x, 0), math.Nextafter(x, math.Inf(1)))
	}
	for range 200 {
		xs = append(xs, (rng.Float64()-0.5)*1400)
	}
	for _, x := range xs {
		got := math.Exp(x)
		want := boundExp(boundF(384, x))
		rel := boundF64(boundBF(384).Quo(boundBF(384).Sub(boundF(384, got), want), want))
		if !(math.Abs(rel) <= expRelErr) {
			t.Errorf("Exp(%x = %g): relative error %.3gε, bound %.3gε", math.Float64bits(x), x, math.Abs(rel)/termsEps, expRelErr/termsEps)
		}
	}
}

// The charges are the derivations of the ruling, rounded up: 4ε, 5ε from
// 2⁵³ and 8ε off the axis; I/O 8ε, 10ε off the axis from 2⁵³; z^{−k}
// (32k+64)·2⁻¹⁰⁴.
func TestDelayFactorChargeValues(t *testing.T) {
	for _, c := range []struct {
		got, want float64
	}{
		{delayFactorErr(complex(0, 1e3), 1), 4 * termsEps},
		{delayFactorErr(complex(0, 0x1p60), 1), 5 * termsEps},
		{delayFactorErr(complex(0.1, 1e3), 1), 8 * termsEps},
		{delayFactorErr(complex(0.1, 0x1p60), 1), 8 * termsEps},
		{ioDelayFactorErr(complex(0, 0x1p60), dd{1, 0}), 8 * termsEps},
		{ioDelayFactorErr(complex(0.1, 1e3), dd{1, 0}), 8 * termsEps},
		{ioDelayFactorErr(complex(0.1, 0x1p60), dd{1, 0}), 10 * termsEps},
		{sampleDelayFactorDDErr(5), (32*5 + 64) * 0x1p-104},
	} {
		if c.got != c.want {
			t.Errorf("charge %.4gε, want %.4gε", c.got/termsEps, c.want/termsEps)
		}
	}
}

// End to end: each composed factor within its charge, per regime.
func TestDelayFactorWithinCharge(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 0x4453))
	for _, rg := range [][2]float64{{-10, 29}, {29, 53}, {53, 82}, {82, 900}} {
		for range 30 {
			w := math.Exp2(rg[0] + (rg[1]-rg[0])*rng.Float64())
			tau := 0.05 + rng.Float64()
			for _, sr := range []float64{0, (rng.Float64() - 0.5) * 1400 / tau} {
				s := complex(sr, w)
				f := delayFactor(s, tau)
				if termsAbs(f) < 0x1p-1022 {
					continue
				}
				if e := boundDelayErr(f, s, dd{tau, 0}); !(e <= delayFactorErr(s, tau)) {
					t.Errorf("delayFactor(%v, %g): %.3gε over its charge %.3gε", s, tau, e/termsEps, delayFactorErr(s, tau)/termsEps)
				}
			}
		}
	}
	for _, x := range boundSincosArgs() {
		s := complex(0, x)
		if e := boundDelayErr(delayFactor(s, 1), s, dd{1, 0}); !(e <= delayFactorErr(s, 1)) {
			t.Errorf("delayFactor(j%x, 1): %.3gε over its charge", math.Float64bits(x), e/termsEps)
		}
	}
	for _, w := range []float64{0x1p58 / 0.3, 0x1p70 / 0.3} {
		for range 20 {
			w *= 1 + rng.Float64()
			tau := dd{0.1, 0}.addExact(0.2)
			s := complex(0, w)
			f := delayFactorSum(s, tau)
			if e := boundDelayErr(f, s, tau) + complexProductErr; !(e <= ioDelayFactorErr(s, tau)) {
				t.Errorf("delayFactorSum(j%g, 0.1+0.2): %.3gε over the I/O charge %.3gε", w, e/termsEps, ioDelayFactorErr(s, tau)/termsEps)
			}
		}
	}
	for _, k := range []float64{1, 7, 1000, 0x1p20, 0x1p40, 0x1p51} {
		for _, plain := range []bool{false, true} {
			if plain && k > 1000 {
				continue
			}
			sn, cs := math.Sincos(0.3 + rng.Float64())
			pt := frequencyPoint{p: complex(cs, sn), q: complex(-cs, sn)}
			z := frBigC(complex(cs, sn)).quo(frBigC(complex(cs, -sn)))
			if plain {
				pt = pointAt(complex(1.01*cs, 1.01*sn))
				z = frBigC(pt.p)
			}
			w, ok := sampleDelayFactorDD(pt, k)
			if !ok {
				t.Fatalf("k=%g: refused", k)
			}
			const prec = 2400
			zr := new(big.Float).SetPrec(prec).Set(z.re)
			zi := new(big.Float).SetPrec(prec).Set(z.im)
			pr, pi := new(big.Float).SetPrec(prec).SetInt64(1), new(big.Float).SetPrec(prec)
			br, bi := zr, zi
			for kk := uint64(k); kk > 0; kk >>= 1 {
				if kk&1 == 1 {
					pr, pi = new(big.Float).SetPrec(prec).Sub(new(big.Float).Mul(pr, br), new(big.Float).Mul(pi, bi)), new(big.Float).SetPrec(prec).Add(new(big.Float).Mul(pr, bi), new(big.Float).Mul(pi, br))
				}
				br, bi = new(big.Float).SetPrec(prec).Sub(new(big.Float).Mul(br, br), new(big.Float).Mul(bi, bi)), new(big.Float).SetPrec(prec).Mul(new(big.Float).Mul(br, bi), big.NewFloat(2))
			}
			// w·zᵏ = 1 exactly.
			gr := new(big.Float).SetPrec(prec).Add(new(big.Float).SetFloat64(w.re.hi), new(big.Float).SetFloat64(w.re.lo))
			gi := new(big.Float).SetPrec(prec).Add(new(big.Float).SetFloat64(w.im.hi), new(big.Float).SetFloat64(w.im.lo))
			er := new(big.Float).SetPrec(prec).Sub(new(big.Float).Mul(gr, pr), new(big.Float).Mul(gi, pi))
			er.Sub(er, big.NewFloat(1))
			ei := new(big.Float).SetPrec(prec).Add(new(big.Float).Mul(gr, pi), new(big.Float).Mul(gi, pr))
			e := math.Hypot(boundF64(er), boundF64(ei))
			if !(e <= sampleDelayFactorDDErr(k)) {
				t.Errorf("sampleDelayFactorDD k=%g plain=%v: %.3g·2⁻¹⁰⁴ over its charge %.3g·2⁻¹⁰⁴", k, plain, e/0x1p-104, sampleDelayFactorDDErr(k)/0x1p-104)
			}
		}
	}
}

// Where e^{−Re(s)τ} is subnormal or zero the computed factor has no
// relative accuracy: the point is never a nil on the relative charge.
func TestEvalFrInternalDelaySubnormalFactorRefused(t *testing.T) {
	sys, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.LFT = &LFTDelay{Tau: []float64{1}, B2: mat.NewDense(1, 1, []float64{0.5}), C2: mat.NewDense(1, 1, []float64{1}),
		D12: mat.NewDense(1, 1, []float64{0.3}), D21: mat.NewDense(1, 1, []float64{0.2}), D22: mat.NewDense(1, 1, []float64{0.1})}
	for _, sr := range []float64{720, 760} {
		g, err := sys.EvalFr(complex(sr, 1))
		if err == nil {
			t.Errorf("EvalFr(%g+1j) = %v with nil; |Δ| = e^{−%g} is subnormal or zero", sr, g, sr)
		}
		if cmplx.Abs(delayFactor(complex(sr, 1), 1)) >= 0x1p-1022 {
			t.Fatalf("e^{−%g} not subnormal", sr)
		}
	}
}
