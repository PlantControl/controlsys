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
