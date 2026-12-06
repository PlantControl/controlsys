package controlsys

import (
	"math"
	"math/cmplx"
)

// delayFactor returns the continuous delay factor e^{−sτ} for the stored s
// and τ, within a few ε of its exact value. Rounding the product sτ first,
// as cmplx.Exp(−s·τ) does, moves the phase by up to ε·|Im(s)·τ|: 250ε at
// ωτ = 1e3. Here each part of sτ is carried exactly as hi + lo and each
// reduced by math.Sincos, whose argument reduction is exact (Payne–Hanek
// above 2²⁹); the modulus e^{−Re(s)τ} likewise. The bound holds for every
// finite Im(s)·τ; where the product overflows the result is NaN, as
// cmplx.Exp's, and where Re(s)·τ over- or underflows the modulus is Inf or
// 0 as e^x rounded.
func delayFactor(s complex128, tau float64) complex128 {
	return delayFactorSum(s, dd{tau, 0})
}

// delayFactorSum is delayFactor for τ = tau.hi + tau.lo exactly, such as
// the unrounded total of several stored delays.
func delayFactorSum(s complex128, tau dd) complex128 {
	hi, lo := exactProduct(imag(s), tau)
	sh, ch := math.Sincos(hi)
	sl, cl := math.Sincos(lo)
	re := ch*cl - sh*sl
	im := -(sh*cl + ch*sl)
	if sr := real(s); sr != 0 {
		mh, ml := exactProduct(sr, tau)
		mag := math.Exp(-mh) * math.Exp(-ml)
		re *= mag
		im *= mag
	}
	return complex(re, im)
}

// exactProduct returns x·τ as hi + lo, exact to a rounding of the small
// cross term x·τ.lo.
func exactProduct(x float64, tau dd) (hi, lo float64) {
	hi = float64(x * tau.hi)
	lo = twoProductLo(x, tau.hi, hi) + float64(x*tau.lo)
	return hi, lo
}

// sampleDelayFactor returns z^{−d} for a whole-sample delay d at the exact
// point z = −p/q, within a few ε of its exact value for d < 2⁴⁵, where a
// rounded z or arg z loses about dε. Off the plain point z^{−k} =
// conj(p)^{2k}/|p|^{2k}, so conj(p)^{2k} is formed in double-double by
// binary powering and scaled to unit modulus; at a plain point it is 1/zᵏ.
// The powering's relative error grows like 2k·2⁻¹⁰⁴, so beyond 2⁴⁵ it is
// no longer ε. Where z is 0 or not finite, and for d outside [0, 2⁵²), it
// is the rounded-argument pt.delayFactor.
func (pt frequencyPoint) sampleDelayFactor(d float64) complex128 {
	k := math.Round(d)
	if !(k >= 0 && k < 0x1p52) {
		return pt.delayFactor(d)
	}
	if !pt.isPlain() {
		w := ddPowNearOne(cmplx.Conj(pt.p), uint64(2*k))
		re, im := w.re.hi, w.im.hi
		r := math.Hypot(re, im)
		return complex(re/r, im/r)
	}
	z := pt.p
	if z == 0 || cmplx.IsInf(z) || cmplx.IsNaN(z) {
		return pt.delayFactor(d)
	}
	w, e := ddPowInt(z, uint64(k))
	inv := ddComplex{re: dd{1, 0}}.div(w)
	return complex(math.Ldexp(inv.re.hi, -e), math.Ldexp(inv.im.hi, -e))
}

// ddPowInt returns xᵏ = w·2ᵉ in double-double, w kept near unit size so
// that no power overflows or underflows. x must be finite and nonzero.
func ddPowInt(x complex128, k uint64) (w ddComplex, e int) {
	b, be := ddUnitScale(ddComplex{re: dd{real(x), 0}, im: dd{imag(x), 0}})
	w = ddComplex{re: dd{1, 0}}
	for {
		if k&1 == 1 {
			var we int
			w, we = ddUnitScale(w.mul(b))
			e += we + be
		}
		k >>= 1
		if k == 0 {
			return w, e
		}
		var bs int
		b, bs = ddUnitScale(b.mul(b))
		be = 2*be + bs
	}
}

// ddPowNearOne is xᵏ in double-double for |x| within a few ε of 1, whose
// powers to k = 2⁵³ stay within e^{±8} of 1, so no scaling is needed.
func ddPowNearOne(x complex128, k uint64) ddComplex {
	b := ddComplex{re: dd{real(x), 0}, im: dd{imag(x), 0}}
	w := ddComplex{re: dd{1, 0}}
	for {
		if k&1 == 1 {
			w = ddMulNearOne(w, b)
		}
		k >>= 1
		if k == 0 {
			return w
		}
		b = ddMulNearOne(b, b)
	}
}

// ddMulNearOne is x·y in double-double to about 2⁻¹⁰² of |x||y|, not
// componentwise: each part's products are summed once, with their low
// parts added unnormalized.
func ddMulNearOne(x, y ddComplex) ddComplex {
	part := func(a, b, c, d dd) dd {
		p := float64(a.hi * b.hi)
		q := float64(-c.hi * d.hi)
		s, e := twoSum(p, q)
		lo := e + twoProductLo(a.hi, b.hi, p) + twoProductLo(-c.hi, d.hi, q) +
			float64(a.hi*b.lo) + float64(a.lo*b.hi) - float64(c.hi*d.lo) - float64(c.lo*d.hi)
		return quickTwoSum(s, lo)
	}
	return ddComplex{part(x.re, y.re, x.im, y.im), part(x.re, y.im, x.im.neg(), y.re)}
}

// ddUnitScale returns x·2⁻ᵉ with its larger part in [½, 1), and e.
func ddUnitScale(x ddComplex) (ddComplex, int) {
	_, e := math.Frexp(max(math.Abs(x.re.hi), math.Abs(x.im.hi)))
	return ddComplex{x.re.ldexp(-e), x.im.ldexp(-e)}, e
}

// ioDelaySum returns the total I/O delay of channel (i, j) as the exact sum
// hi + lo of the stored Delay, InputDelay and OutputDelay, hi rounded in
// effectiveIODelayData's order.
func ioDelaySum(sys *System, i, j int) dd {
	var t dd
	if sys.Delay != nil {
		raw := sys.Delay.RawMatrix()
		t.hi = raw.Data[i*raw.Stride+j]
	}
	if sys.InputDelay != nil {
		t = t.addExact(sys.InputDelay[j])
	}
	if sys.OutputDelay != nil {
		t = t.addExact(sys.OutputDelay[i])
	}
	return t
}

// addExact returns x + y with hi rounded as x.hi + y and the rounding error
// added to lo.
func (x dd) addExact(y float64) dd {
	s, e := twoSum(x.hi, y)
	return dd{s, x.lo + e}
}

// Primitive error bounds of the delay factors, from which their charges in
// a certificate are derived (PPXVDS charges ruling; derivations in
// census/ppxvds/arb/chg/derivation.md). Each is the modulus error of a
// computed complex number relative to its exact value, as a multiple of
// termsEps = ε:
//
//   - sincosPairErrSmall, sincosPairErr, sincosPairErrLarge: the pair
//     (cos x, sin x) of math.Sincos for |x| ≤ ½ (no reduction), |x| < 2²⁹
//     (Cody–Waite) and above (trigReduce), read from the Go source; a
//     single result can be far less accurate near a zero, the pair cannot;
//   - expRelErr: math.Exp's relative error, assumed from measurement
//     (assembly on arm64 and amd64);
//   - complexProductErr: one complex product in double, fused or not.
//
// TestDelayFactorPrimitiveBounds pins all of them; a failure means the
// toolchain changed a primitive, and the charges are derived again.
const (
	sincosPairErrSmall = 0.6 * termsEps
	sincosPairErr      = 1.25 * termsEps
	sincosPairErrLarge = 1.8 * termsEps
	expRelErr          = 1.5 * termsEps
	complexProductErr  = 1.21 * termsEps
)

// delayFactorSplit is the argument |Im(s)·τ| from which the low part of
// delayFactor's exact product is no longer below ½, and is reduced as a
// general argument.
const delayFactorSplit = 0x1p53

// ceilEps rounds the bound b up to a whole multiple of ε.
func ceilEps(b float64) float64 { return math.Ceil(b/termsEps) * termsEps }

// delayFactorErr bounds |Δ̂ − Δ|/|Δ| for Δ̂ = delayFactor(s, τ) of one
// stored τ while |Δ̂| is normal: cis(−hi)·cis(−lo) is two Sincos pairs and
// a complex product, the low part's pair unreduced below delayFactorSplit
// (4ε) and a general one from it (5ε); off the axis the modulus
// e^{−mh}·e^{−ml} adds expRelErr, ε for e^{−ml} and its product, and ε/2
// for the scaling (8ε). Where |Δ̂| is subnormal or zero the relative
// error is unbounded, and callers refuse the point.
func delayFactorErr(s complex128, tau float64) float64 {
	lo := sincosPairErrSmall
	if math.Abs(imag(s)*tau) >= delayFactorSplit {
		lo = sincosPairErrLarge
	}
	if real(s) != 0 {
		return ceilEps(2*sincosPairErrLarge + complexProductErr + expRelErr + 1.5*termsEps)
	}
	return ceilEps(sincosPairErrLarge + lo + complexProductErr)
}

// ioDelayFactorErr bounds the relative error of an entry multiplied by the
// continuous I/O factor delayFactorSum(s, τ) for τ = ioDelaySum: the
// factor's bound plus one complex product, 8ε, and 10ε off the axis from
// delayFactorSplit. Where the delay is a sum with a low part, sτ is not
// carried exactly: exactProduct rounds x·τ.lo (u|x||lo|) and its low sum
// (u(u|x||hi| + |x||lo|)), and ioDelaySum rounds the sum of three stored
// delays' low parts (u|lo|), u = ε/2. That moves sτ by up to
// (u²|hi| + 3u|lo|)(1+u)·(|Re s| + |Im s|): 0.75ε²|sτ| for two stored
// delays, whose low part is exact and below u|hi|, and 1.75ε²|sτ| for
// three, whose low part reaches 2u|hi|. Where f̂ is finite and nonzero,
// |Re s|τ ≤ 745.2, so the |Re s| part adds at most 6.4·10⁻²⁹. The product's
// low part x·τ.lo + e is then below ½ only where
// (u|x·hi| + |x·lo|)(1+ε) ≤ ½, x = Im s; off the axis a larger one takes
// the general-argument count, as from delayFactorSplit.
func ioDelayFactorErr(s complex128, tau dd) float64 {
	on := 2*sincosPairErrLarge + complexProductErr
	offBelow := sincosPairErrLarge + sincosPairErrSmall + complexProductErr + expRelErr + 1.5*termsEps
	b := max(on, offBelow) + complexProductErr
	x := math.Abs(imag(s))
	split := x*math.Abs(tau.hi) >= delayFactorSplit
	if tau.lo != 0 && !split {
		const u = termsEps / 2
		split = !((u*x*math.Abs(tau.hi)+x*math.Abs(tau.lo))*(1+termsEps) <= 0.5)
	}
	if real(s) != 0 && split {
		b = 2*sincosPairErrLarge + complexProductErr + expRelErr + 1.5*termsEps + complexProductErr
	}
	c := ceilEps(b)
	if tau.lo != 0 {
		const u = termsEps / 2
		c += (u*u*math.Abs(tau.hi) + 3*u*math.Abs(tau.lo)) * (1 + termsEps) * (math.Abs(real(s)) + math.Abs(imag(s)))
	}
	return c
}

// ioDelayCharge is the charge of channel (i, j)'s I/O delay factor at pt,
// as applyIODelayMatrixAtS forms it, on an entry ĥ of the delay-free
// response: fl(ĥ·f̂) is within (rel·|ĥ| + abs)·|f| of ĥ·f. rel is
// ioDelayFactorErr of the exact delay sum (continuous), 8ε plus
// sampleDelayFactorDDErr (discrete); abs covers the product's underflow:
// a full subnormal spacing 2⁻¹⁰⁷⁴ for each of the four real products,
// 2⁻¹⁰⁷², over |f| ≥ |f̂|/2: 2⁻¹⁰⁷¹/|f̂|. Both are 0 where the factor
// is exactly 1 (no delay, s = 0, z = 1) and at z = 0, where the delayed
// entry is the exact pole Inf. rel is Inf, refusing the point, where the factor is not
// formed to ε (a delay of 2⁵² samples or more) or |f̂| is below the normal
// range, where its relative error is unbounded.
func ioDelayCharge(sys *System, pt frequencyPoint, i, j int) (rel, abs float64) {
	t := ioDelaySum(sys, i, j)
	if t.hi == 0 {
		return 0, 0
	}
	s := pt.value()
	mag := 1.0
	if sys.IsContinuous() {
		if s == 0 {
			return 0, 0
		}
		rel = ioDelayFactorErr(s, t)
		if real(s) != 0 {
			mag = termsAbs(delayFactorSum(s, t))
		}
	} else {
		if pt.p == 0 || pt.isPlain() && pt.p == 1 {
			return 0, 0
		}
		k := math.Round(t.hi)
		if !(k >= 0 && k < 0x1p52) {
			return math.Inf(1), 0
		}
		rel = 8*termsEps + sampleDelayFactorDDErr(k)
		if pt.isPlain() {
			mag = termsAbs(pt.sampleDelayFactor(t.hi))
		}
	}
	if !(mag >= 0x1p-1022 && mag <= math.MaxFloat64) {
		return math.Inf(1), 0
	}
	return rel, 0x1p-1071 / mag
}

// ioCharges holds ioDelayCharge of each delayed entry of a p×m explicit
// response at one point (T5): a value certified within δ of the delay-free
// response stays within |f|δ of the delayed one where the certificate also
// covers rel·|ĥ| + abs. A nil *ioCharges charges nothing.
type ioCharges struct {
	m        int
	rel, abs []float64
}

// load sets c to the charges of sys's I/O delays at pt, reusing its
// storage, and returns it; nil where sys has none.
func (c *ioCharges) load(sys *System, pt frequencyPoint, p, m int) *ioCharges {
	if !hasExternalDelay(sys, true) || p == 0 || m == 0 {
		return nil
	}
	if cap(c.rel) < p*m {
		c.rel, c.abs = make([]float64, p*m), make([]float64, p*m)
	}
	c.m, c.rel, c.abs = m, c.rel[:p*m], c.abs[:p*m]
	for i := range p {
		for j := range m {
			c.rel[i*m+j], c.abs[i*m+j] = ioDelayCharge(sys, pt, i, j)
		}
	}
	return c
}

// of is the charge on entry (i, j) of value h: none where h is 0, whose
// delayed entry is exactly 0, or infinite, whose delayed entry stays Inf.
// A NaN entry gets a NaN charge, which no bound passes.
func (c *ioCharges) of(i, j int, h complex128) float64 {
	if c == nil || h == 0 || cmplx.IsInf(h) {
		return 0
	}
	k := i*c.m + j
	if c.rel[k] == 0 {
		return 0
	}
	return c.rel[k]*termsAbs(h) + c.abs[k]
}

// rounded reports whether each entry ĥ of h, a value within a rounding
// ε|ĥ| of an n-state model's delay-free response, stays within the
// contract's δ ≥ u|h| once charged: (ε|ĥ| + charge)(1+ε) ≤ u|ĥ|(1−ε).
func (c *ioCharges) rounded(h []complex128, n int) bool {
	if c == nil {
		return true
	}
	u := termsU(n)
	for k, v := range h {
		if ch := c.of(k/c.m, k%c.m, v); ch != 0 {
			a := termsAbs(v)
			if !((termsEps*a+ch)*(1+termsEps) <= u*a*(1-termsEps)) {
				return false
			}
		}
	}
	return true
}

// sampleDelayFactorDDErr bounds the relative error of
// sampleDelayFactorDD's z^{−k}: binary powering to K ≤ 2k carries K − 1
// double-double products of ddOpErr each, and the normalization or
// reciprocal tens of u², inside 64·2⁻¹⁰⁴: (32k + 64)·2⁻¹⁰⁴.
func sampleDelayFactorDDErr(k float64) float64 {
	return 2*k*ddOpErr + 64*0x1p-104
}
