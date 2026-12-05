package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// ioNormalized returns sys with all of B scaled by 2^−eb and each row i of
// C by 2^−ec[i], the powers of two that put the largest |entry| of B, and
// of each row of C, in [1, 2), and D_ij by 2^−(ec[i]+eb) to match, so that
// every entry of row i of the transfer function becomes G_ij·2^−(ec[i]+eb)
// exactly. One exponent serves all of B: the contract of a row is relative
// to the largest of its entries, which a per-column scaling would change.
// A zero B or row of C keeps exponent 0. A and E are shared; delays, LFT
// and names are not carried. It returns sys itself when every exponent is
// 0, and ok false when a scaled entry is inexact (subnormal) or overflows.
// Two models that differ by an exact power-of-two scaling of all of B and
// of each row of C normalise to the same bits.
func ioNormalized(sys *System) (out *System, eb int, ec []int, ok bool) {
	n, m, p := sys.Dims()
	ec = make([]int, p)
	if n == 0 || m == 0 || p == 0 {
		return sys, 0, ec, true
	}
	b, c := sys.B.RawMatrix(), sys.C.RawMatrix()
	mx := 0.0
	for i := range n {
		for _, x := range b.Data[i*b.Stride : i*b.Stride+m] {
			mx = math.Max(mx, math.Abs(x))
		}
	}
	eb = normExponent(mx)
	scaled := eb != 0
	for i := range p {
		mx := 0.0
		for _, x := range c.Data[i*c.Stride : i*c.Stride+n] {
			mx = math.Max(mx, math.Abs(x))
		}
		ec[i] = normExponent(mx)
		scaled = scaled || ec[i] != 0
	}
	if !scaled {
		return sys, 0, ec, true
	}
	d := sys.D.RawMatrix()
	bs, cs, ds := make([]float64, n*m), make([]float64, p*n), make([]float64, p*m)
	ok = true
	scale := func(x float64, k int) float64 {
		ok = ok && exactLdexp(x, k)
		return math.Ldexp(x, k)
	}
	for i := range n {
		for j := range m {
			bs[i*m+j] = scale(b.Data[i*b.Stride+j], -eb)
		}
	}
	for i := range p {
		for j := range n {
			cs[i*n+j] = scale(c.Data[i*c.Stride+j], -ec[i])
		}
		for j := range m {
			ds[i*m+j] = scale(d.Data[i*d.Stride+j], -(ec[i] + eb))
		}
	}
	if !ok {
		return nil, 0, nil, false
	}
	out = &System{A: sys.A, B: mat.NewDense(n, m, bs), C: mat.NewDense(p, n, cs), D: mat.NewDense(p, m, ds), E: sys.E, Dt: sys.Dt}
	return out, eb, ec, true
}

// normExponent is the e with x·2^−e in [1, 2); 0 for x = 0 or non-finite.
func normExponent(x float64) int {
	if x == 0 || math.IsInf(x, 0) || math.IsNaN(x) {
		return 0
	}
	_, e := math.Frexp(x)
	return e - 1
}
