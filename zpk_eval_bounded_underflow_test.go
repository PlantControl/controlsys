package controlsys

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// zpkEvalExactErr returns |v − k·Π(s − zᵢ)/Π(s − pᵢ)| for the float roots,
// gain and point as given, in big.Float at a precision far beyond the
// rounding of v.
func zpkEvalExactErr(zs, ps []complex128, k float64, s, v complex128) float64 {
	const prec = 4096
	nf := func(x float64) *big.Float { return new(big.Float).SetPrec(prec).SetFloat64(x) }
	re, im := nf(k), nf(0)
	mul := func(a, b *big.Float) {
		t1 := new(big.Float).SetPrec(prec).Mul(re, a)
		t2 := new(big.Float).SetPrec(prec).Mul(im, b)
		t3 := new(big.Float).SetPrec(prec).Mul(re, b)
		t4 := new(big.Float).SetPrec(prec).Mul(im, a)
		re = t1.Sub(t1, t2)
		im = t3.Add(t3, t4)
	}
	for _, z := range zs {
		a := new(big.Float).SetPrec(prec).Sub(nf(real(s)), nf(real(z)))
		b := new(big.Float).SetPrec(prec).Sub(nf(imag(s)), nf(imag(z)))
		mul(a, b)
	}
	for _, p := range ps {
		a := new(big.Float).SetPrec(prec).Sub(nf(real(s)), nf(real(p)))
		b := new(big.Float).SetPrec(prec).Sub(nf(imag(s)), nf(imag(p)))
		q := new(big.Float).SetPrec(prec).Mul(a, a)
		q.Add(q, new(big.Float).SetPrec(prec).Mul(b, b))
		a.Quo(a, q)
		b.Quo(b, q)
		b.Neg(b)
		mul(a, b)
	}
	dr := re.Sub(nf(real(v)), re)
	di := im.Sub(nf(imag(v)), im)
	dr.Mul(dr, dr)
	di.Mul(di, di)
	d, _ := dr.Add(dr, di).Sqrt(dr).Float64()
	return d
}

// TestZPKEvalBoundedSubnormalGain: the bound covers the exact error when the
// gain or a zero factor is subnormal or the product passes through the
// subnormal range (PWLO63, R3.6). axis-hid/375-unc unf: gain 7.94e-313 at
// its edge probe 2.718e-8i, where the unscaled first product lost every
// bit the bound claimed (error 3.3e-317 against a bound of 1e-323).
func TestZPKEvalBoundedSubnormalGain(t *testing.T) {
	s := complex(0, 2.7180608900748913e-08)
	zs := []complex128{-3.598946928089885e-18, -1.5449967393514765, -2.1257415829521213}
	ps := []complex128{0, -1.5414752984328095, -2.1297787675857274, -1.9462579518592735}
	const k = 7.94458403997e-313
	v, b, ok := zpkEvalBounded(zs, ps, k, s)
	if !ok {
		t.Fatal("not evaluated")
	}
	if e := zpkEvalExactErr(zs, ps, k, s, v); !(e <= b) {
		t.Fatalf("axis-hid/375-unc: error %g beyond bound %g (v %v)", e, b, v)
	}

	rng := rand.New(rand.NewPCG(7, 17))
	root := func() complex128 {
		return complex(rng.NormFloat64()*math.Pow(10, 3*rng.NormFloat64()), rng.NormFloat64()*math.Pow(10, 3*rng.NormFloat64()))
	}
	for i := range 3000 {
		zs, ps := make([]complex128, rng.IntN(6)), make([]complex128, rng.IntN(6))
		for j := range zs {
			zs[j] = root()
		}
		for j := range ps {
			ps[j] = root()
		}
		s := complex(0, math.Pow(10, 4*rng.NormFloat64()))
		if len(zs) > 0 && rng.IntN(3) == 0 {
			zs[0] = s - complex(math.Ldexp(rng.Float64()+0.5, -1030-rng.IntN(40)), 0)
		}
		k := math.Ldexp(rng.Float64()+0.5, -1022-rng.IntN(52))
		if rng.IntN(4) == 0 {
			k = math.Ldexp(rng.Float64()+0.5, -900-rng.IntN(100))
		}
		v, b, ok := zpkEvalBounded(zs, ps, k, s)
		if !ok {
			continue
		}
		if e := zpkEvalExactErr(zs, ps, k, s, v); !(e <= b) {
			t.Fatalf("case %d: zpkEvalBounded(%v, %v, %g, %v) = %v, error %g beyond bound %g", i, zs, ps, k, s, v, e, b)
		}
	}
}
