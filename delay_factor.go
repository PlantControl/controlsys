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
// continuous I/O factor delayFactorSum(s, τ): the factor's bound plus one
// complex product, 8ε, and 10ε off the axis from delayFactorSplit; where
// the delay is a sum with a low part, exactProduct's rounding of the cross
// term and of the low parts' sum moves the phase by up to ε²·|Im(s)|·τ.
func ioDelayFactorErr(s complex128, tau dd) float64 {
	on := 2*sincosPairErrLarge + complexProductErr
	offBelow := sincosPairErrLarge + sincosPairErrSmall + complexProductErr + expRelErr + 1.5*termsEps
	b := max(on, offBelow) + complexProductErr
	if real(s) != 0 && math.Abs(imag(s)*tau.hi) >= delayFactorSplit {
		b = 2*sincosPairErrLarge + complexProductErr + expRelErr + 1.5*termsEps + complexProductErr
	}
	c := ceilEps(b)
	if tau.lo != 0 {
		c += termsEps * termsEps * math.Abs(imag(s)) * (math.Abs(tau.hi) + math.Abs(tau.lo))
	}
	return c
}

// sampleDelayFactorDDErr bounds the relative error of
// sampleDelayFactorDD's z^{−k}: binary powering to K ≤ 2k carries K − 1
// double-double products of ddOpErr each, and the normalization or
// reciprocal tens of u², inside 64·2⁻¹⁰⁴: (32k + 64)·2⁻¹⁰⁴.
func sampleDelayFactorDDErr(k float64) float64 {
	return 2*k*ddOpErr + 64*0x1p-104
}
