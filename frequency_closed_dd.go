package controlsys

import (
	"math"
	"sync/atomic"
)

// closedDDCount counts the points of a delay-free descriptor model that the
// double certificate left open and ddCertified certified; for the census.
var closedDDCount atomic.Int64

// ddBoundsHook is a test-only seam, nil outside tests: ddCertified reports
// each entry's value g, its error bound o and the lower bound bar of δ.
var ddBoundsHook func(e int, g complex128, o, bar float64)

// ddCertified is pointInto's double-double retry at N = 0, a delay-free
// descriptor model, at a point pt the double certificate leaves open. It
// solves the κ-form pencil M = pE + qA of the balanced realization with
// the second tier's kernel (ddPencilLU): M̂ formed with each part a sum of
// two exact products, |M̂ − M| ≤ u·Pd, Pd = |p|₁|E| + |q|₁|A|,
// u = ddOpErr; Û = M̂⁻¹B with its bound du ≥ |U − Û|; ĥ = κ·C·Û + D,
// κ = −q, so that
//
//	|ĥ − h| ≤ |κ||C|du + γ(|κ||C||Û| + |D|) + ε|ĥ|,
//
// γ = gammaDD(n+6), plus the I/O factor's charge (ioCharge). With
// (λE − A)⁻¹ = κR, R = M⁻¹, the contract's
//
//	δ = u_t(|κ|²|C||R|P_λ|R||B| + |κ||C||R||B| + |D|),  P_λ = |λ||E| + |A|,
//
// u_t = termsU(n), is bounded below by a lower bound of |R|y applied
// twice: the larger of θ's row form (ddPencilLU)
//
//	|R|y ≥ |R̂|y − κ_y·θ/(1 − θ)·|R̂|md,  κ_y = max_l y_l/md_l,
//
// and its componentwise form: R − R̂ = RF, |F| ≤ H|R̂|, so with
// v = H|R̂|y and the kernel's upper bound on |R|v,
//
//	|R|y ≥ |R̂|y − |R̂|v − κ_v·θ/(1 − θ)·|R̂|md,  κ_v = max_l v_l/md_l,
//
// never weaker in exact arithmetic (v ≤ κ_y·θ·md). Rounding: in units of
// ε/2, |R̂|v nests four sums of at most n terms (rMul, hMul's two, rMul)
// with hMul's three further operations, Pd's three, and three rounded
// magnitudes (abs) of the factors and |R̂|, 4n + 18; κ_v·θ/(1 − θ)·|R̂|md
// adds md's n + 3 and the division to v's, and |R̂|md, θ/(1 − θ) and the
// products, 6n + 30; the subtracted term raised by tier2Round² covers
// 16n + 32 ≥ both. The difference is lowered by ε for its own rounding.
// Each entry is certified where the first bound is within the second; an
// exactD entry is D exactly. It reports false, leaving dst unchanged, where an
// entry is not certified, θ ≥ 1, or a value leaves the tier's range
// (tier2InRange), where the double-double operations would not round as
// ddOpErr assumes.
func (cl *closedLFT) ddCertified(pt frequencyPoint, dst []complex128) bool {
	n, m, p := cl.n, cl.m, cl.p
	if cl.N != 0 || n == 0 || cl.e == nil {
		return false
	}
	pr, pi, qr, qi := real(pt.p), imag(pt.p), real(pt.q), imag(pt.q)
	for _, v := range []float64{pr, pi, qr, qi} {
		if !tier2InRange(v) {
			return false
		}
	}
	p1, q1 := cabs1(pt.p), cabs1(pt.q)
	pd, md := make([]float64, n*n), make([]float64, n)
	lu := make([]ddComplex, n*n)
	for i := range n {
		for j := range n {
			ev, av := cl.e[i*n+j], cl.a[i*n+j]
			er, ei, ar, ai := ddProd(pr, ev), ddProd(pi, ev), ddProd(qr, av), ddProd(qi, av)
			for _, v := range []float64{er.hi, ei.hi, ar.hi, ai.hi} {
				if !tier2InRange(v) {
					return false
				}
			}
			lu[i*n+j] = ddComplex{er.add(ar), ei.add(ai)}
			pd[i*n+j] = p1*math.Abs(ev) + q1*math.Abs(av)
			md[i] += pd[i*n+j]
		}
		if !(md[i] > 0) || !isFinite(md[i]) {
			return false
		}
	}
	f := &ddPencilLU{n: n, lu: lu, pd: pd, md: md}
	if ok, _ := f.factor(); !ok {
		return false
	}
	if _, ok := f.inverse(); !ok || !(f.theta < 1) {
		return false
	}
	for _, v := range cl.c {
		if !tier2InRange(v) {
			return false
		}
	}
	u := make([]ddComplex, n*m)
	for i := range n {
		for j := range m {
			if !tier2InRange(cl.b[i*m+j]) {
				return false
			}
			u[i*m+j] = ddComplex{re: dd{cl.b[i*m+j], 0}}
		}
	}
	absUh, du, ok := f.solveBounded(u, m)
	if !ok {
		return false
	}
	rnd := tier2Round(n)
	kap := f.theta / (1 - f.theta)
	kAbs := termsAbs(-pt.q)
	kUp, kLo := kAbs*(1+2*termsEps), kAbs*(1-2*termsEps)
	lamLo := termsAbs(pt.p) / kAbs * (1 - 4*termsEps)
	kappa := ddComplex{dd{-qr, 0}, dd{-qi, 0}}
	ut := termsU(n)
	gam := gammaDD(n + 6)
	ry, hv, rv := make([]float64, n), make([]float64, n), make([]float64, n)
	rLow := func(y, out []float64) {
		ky := 0.0
		for l := range n {
			ky = math.Max(ky, y[l]/md[l])
		}
		f.rMul(y, ry)
		f.hMul(ry, hv)
		f.rMul(hv, rv)
		kv := 0.0
		for l := range n {
			kv = math.Max(kv, hv[l]/md[l])
		}
		for l := range n {
			row := ry[l]/rnd - ky*kap*f.ahat[l]*rnd
			comp := ry[l]/rnd - (rv[l]+kv*kap*f.ahat[l])*rnd*rnd
			out[l] = math.Max(math.Max(row, comp), 0) * (1 - termsEps)
		}
	}
	h := make([]complex128, p*m)
	y1, w1, y2, w2 := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	for j := range m {
		for l := range n {
			y1[l] = math.Abs(cl.b[l*m+j])
		}
		rLow(y1, w1)
		for l := range n {
			v := 0.0
			for k := range n {
				v += (lamLo*math.Abs(cl.e[l*n+k]) + math.Abs(cl.a[l*n+k])) * w1[k]
			}
			y2[l] = v / rnd
		}
		rLow(y2, w2)
		for i := range p {
			e := i*m + j
			d := cl.d[e]
			if cl.exactD[e] {
				if !cl.feedthroughOK(pt, i, j) {
					return false
				}
				h[e] = complex(d, 0)
				continue
			}
			ci := cl.c[i*n : (i+1)*n]
			var acc ddComplex
			var t1, t2, cu, cd float64
			for l, c := range ci {
				if c == 0 {
					continue
				}
				ac := math.Abs(c)
				acc = acc.add(ddComplex{re: dd{c, 0}}.mul(u[l*m+j]))
				t1 += ac * w1[l]
				t2 += ac * w2[l]
				cu += ac * absUh[l*m+j]
				cd += ac * du[l*m+j]
			}
			ka := acc.mul(kappa)
			if !tier2InRangeC(acc) || !tier2InRangeC(ka) {
				return false
			}
			g := ka.add(ddComplex{re: dd{d, 0}}).complex128()
			ad := math.Abs(d)
			o := (kUp*cd+gam*(kUp*cu+ad))*rnd + termsEps*termsAbs(g)
			if cl.ioDelayed[e] {
				o += cl.ioCharge(pt, i, j, g)
			}
			x := (kLo*kLo*t2/rnd + kLo*t1/rnd) * (1 - 4*termsEps)
			bar := ut * (x + ad) * (1 - 4*termsEps)
			if ddBoundsHook != nil {
				ddBoundsHook(e, g, o, bar)
			}
			if !finiteComplex(g) || !(o <= bar) {
				return false
			}
			h[e], cl.bar[e] = g, bar
		}
	}
	copy(dst, h)
	return true
}
