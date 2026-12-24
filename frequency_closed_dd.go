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

// Double-double solve of the pencil M = sE − A, with bounds on the result.
// The pencil is factored by complex double-double GEPP and inverted; R̂ is
// the computed inverse, R = M⁻¹, m = (|s||E| + |A|)·1, and
//
//	η_d = ε·max_i Σ_l |R_il|·m_l
//
// is bounded in [η_lo, η_hi]: η_lo ≥ 1 means that rounding of the stored
// data leaves the response undetermined.
//
// The bounds. Every column of R̂ and of Û = M̂⁻¹B, solved in the factors,
// satisfies (M + ΔM_j)x̂_j = rhs_j with |ΔM_j| ≤ H = γ·Pᵀ|L_f||U_f| +
// u·Pd, γ = zpkGEPPConstant(n, u), u = ddOpErr, Pd = |s||E| + |A| (the
// forming error of M̂'s real parts). So R̂ = R(I − F), |F| ≤ G = H|R̂|,
// and with θ = max_l (G·m)_l/m_l: |R̂|·m ≤ (1 + θ)|R|·m whatever θ,
// which gives η_lo, and for θ < 1 |R|·m ≤ |R̂|·m/(1 − θ), which gives
// η_hi; for any y ≥ 0 with κ =
// max_l y_l/m_l, |R|·y ≤ |R̂|·y + κθ/(1 − θ)·|R̂|·m, which bounds |U − Û|
// (y = H|Û_j|) and |C_i·R|·z (|C_i R̂|·z plus κ_zθ/(1 − θ)·|C_i||R̂|·m).
// Bounds computed in double are raised by tier2Round.

// tier2Round raises a bound computed in double, a nested sum of three
// levels of at most n nonnegative products of rounded magnitudes, past
// its rounding.
func tier2Round(n int) float64 { return 1 + gammaN(4*n+8) }

// tier2InRange reports whether |x| is zero or within [2⁻⁴⁰⁰, 2⁵⁰⁰], where
// the double-double operations of the tier round as ddOpErr assumes.
func tier2InRange(x float64) bool {
	x = math.Abs(x)
	return x == 0 || x >= 0x1p-400 && x <= 0x1p500
}

func tier2InRangeC(z ddComplex) bool {
	return tier2InRange(z.re.hi) && tier2InRange(z.im.hi)
}

// ddPencilLU is the complex double-double GEPP P·M̂ = L_f·U_f of a pencil
// value M̂ (lu, row-major n×n, factored in place) formed within u·Pd of the
// exact M, u = ddOpErr, md the row sums of Pd. Every solve in its factors
// satisfies (M + ΔM_j)x̂_j = rhs_j with |ΔM_j| ≤ H = γ·Pᵀ|L_f||U_f| + u·Pd,
// γ = zpkGEPPConstant(n, u) (hMul). inverse sets R̂ = M̂⁻¹ and θ =
// max_l (H|R̂|·md)_l/md_l raised by tier2Round: R̂ = R(I − F) with
// |F| ≤ H|R̂|, so for any y ≥ 0 with κ = max_l y_l/md_l and θ < 1,
// |R̂|y − κθ/(1 − θ)·|R̂|md ≤ |R|y ≤ |R̂|y + κθ/(1 − θ)·|R̂|md.
type ddPencilLU struct {
	n          int
	lu         []ddComplex
	perm       []int
	pd, md     []float64
	absL, absU []float64
	gam        float64
	tmp, tmp2  []float64

	absR, ahat []float64
	theta      float64
}

// factor factors lu by GEPP. ok is false at a zero or non-finite pivot
// (inRange true) or where a factor leaves the tier's range (inRange false).
func (f *ddPencilLU) factor() (ok, inRange bool) {
	n, lu := f.n, f.lu
	perm := make([]int, n)
	for k := range n {
		pv, best := k, lu[k*n+k].abs1()
		for i := k + 1; i < n; i++ {
			if v := lu[i*n+k].abs1(); v > best {
				pv, best = i, v
			}
		}
		if best == 0 || !isFinite(best) {
			return false, true
		}
		perm[k] = pv
		if pv != k {
			for j := range n {
				lu[k*n+j], lu[pv*n+j] = lu[pv*n+j], lu[k*n+j]
			}
		}
		for i := k + 1; i < n; i++ {
			if lu[i*n+k].abs1() == 0 {
				continue
			}
			f := lu[i*n+k].div(lu[k*n+k])
			lu[i*n+k] = f
			for j := k + 1; j < n; j++ {
				lu[i*n+j] = lu[i*n+j].sub(f.mul(lu[k*n+j]))
			}
		}
	}
	absL, absU := make([]float64, n*n), make([]float64, n*n)
	for i := range n {
		for j := range n {
			z := lu[i*n+j]
			if !tier2InRangeC(z) {
				return false, false
			}
			if j < i {
				absL[i*n+j] = z.abs()
			} else {
				absU[i*n+j] = z.abs()
			}
		}
	}
	f.perm, f.absL, f.absU = perm, absL, absU
	f.gam = zpkGEPPConstant(n, ddOpErr)
	f.tmp, f.tmp2 = make([]float64, n), make([]float64, n)
	return true, true
}

// hMul sets out = H·y, H = γ·Pᵀ|L_f||U_f| + u·Pd.
func (f *ddPencilLU) hMul(y, out []float64) {
	n, absU, absL, tmp, tmp2 := f.n, f.absU, f.absL, f.tmp, f.tmp2
	for i := range n {
		v := 0.0
		for j := i; j < n; j++ {
			v += absU[i*n+j] * y[j]
		}
		tmp[i] = v
	}
	for i := range n {
		v := tmp[i]
		for j := range i {
			v += absL[i*n+j] * tmp[j]
		}
		tmp2[i] = v
	}
	for k := n - 1; k >= 0; k-- {
		if q := f.perm[k]; q != k {
			tmp2[k], tmp2[q] = tmp2[q], tmp2[k]
		}
	}
	for i := range n {
		v := 0.0
		for j := range n {
			v += f.pd[i*n+j] * y[j]
		}
		out[i] = f.gam*tmp2[i] + ddOpErr*v
	}
}

// rMul sets out = |R̂|·y.
func (f *ddPencilLU) rMul(y, out []float64) {
	n := f.n
	for i := range n {
		v := 0.0
		for l := range n {
			v += f.absR[i*n+l] * y[l]
		}
		out[i] = v
	}
}

// inverse returns R̂ = M̂⁻¹ solved in the factors and sets absR, ahat =
// |R̂|·md and θ; ok is false, θ unset, where the solve leaves the tier's
// range (tier2Solve).
func (f *ddPencilLU) inverse() (inv []ddComplex, ok bool) {
	n := f.n
	inv = make([]ddComplex, n*n)
	for i := range n {
		inv[i*n+i] = ddComplex{re: dd{1, 0}}
	}
	if !tier2Solve(f.lu, f.perm, inv, n, n) {
		return inv, false
	}
	f.absR = make([]float64, n*n)
	for i, z := range inv {
		f.absR[i] = z.abs()
	}
	f.ahat = make([]float64, n)
	f.rMul(f.md, f.ahat)
	gm := make([]float64, n)
	f.hMul(f.ahat, gm)
	theta := 0.0
	for l := range n {
		theta = math.Max(theta, gm[l]/f.md[l])
	}
	f.theta = theta * tier2Round(n)
	return inv, true
}

// solveBounded overwrites the n×m right side u with Û = M̂⁻¹u solved in the
// factors and returns |Û| and du ≥ |U − Û| for the exact U = M⁻¹u: per
// column, |R|·H|Û_j| bounded through θ (inverse, θ < 1). ok is false where
// the solve leaves the tier's range.
func (f *ddPencilLU) solveBounded(u []ddComplex, m int) (absUh, du []float64, ok bool) {
	n, md, ahat := f.n, f.md, f.ahat
	if !tier2Solve(f.lu, f.perm, u, n, m) {
		return nil, nil, false
	}
	rnd := tier2Round(n)
	kap := f.theta / (1 - f.theta)
	absUh, du = make([]float64, n*m), make([]float64, n*m)
	col, hy, ry := make([]float64, n), make([]float64, n), make([]float64, n)
	for j := range m {
		for l := range n {
			col[l] = u[l*m+j].abs()
		}
		f.hMul(col, hy)
		f.rMul(hy, ry)
		k := 0.0
		for l := range n {
			k = math.Max(k, hy[l]/md[l])
		}
		for l := range n {
			absUh[l*m+j] = col[l]
			du[l*m+j] = (ry[l] + k*kap*ahat[l]) * rnd
		}
	}
	return absUh, du, true
}

// tier2Solve solves in the factors left by pencilTier2DDOn and reports
// whether the forward results and the solution stayed in range, so that
// every product the solve formed was of in-range values.
func tier2Solve(lu []ddComplex, perm []int, x []ddComplex, n, m int) bool {
	ddLUForward(lu, perm, x, n, m)
	ok := allInRangeC(x)
	ddLUBack(lu, x, n, m)
	return ok && allInRangeC(x)
}

func allInRangeC(x []ddComplex) bool {
	for _, z := range x {
		if !tier2InRangeC(z) {
			return false
		}
	}
	return true
}
