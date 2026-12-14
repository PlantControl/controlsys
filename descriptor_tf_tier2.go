package controlsys

import (
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// Second tier of the descriptor TF certificate (judgeDescriptorPoints): a
// scheduled point whose float GEPP breaks down or whose η_fact ≥ 1, or
// whose float bounds leave an entry open, is judged against the
// contract's own determinacy
//
//	η_d = ε·max_i Σ_l |R_il|·m_l,  R = (sE − A)⁻¹,  m = (|s||E| + |A|)·1,
//
// which the float factorization cannot prove at or above 1. The pencil is
// factored by complex double-double GEPP (the kernel of zpkDDSolve and
// ddLUSolve), M̂ = sE − A formed with s·e_ij exact and the subtraction of
// a_ij in double-double, and inverted; the computed inverse R̂ bounds η_d
// in [η_lo, η_hi]. η_lo ≥ 1: undetermined, skipped. η_hi < 1: judged by
// the contract's refute rule with Ĝ, T̂ and δ from the double-double solve
// and δ_data/(1 − η_hi). Otherwise (the interval straddles 1, a bound of
// the tier reaches 1, a zero pivot, a value out of range) the exact
// pencil decides by the same formulas at n ≤ tier2ExactMaxOrder, and above
// it the point blocks the certificate. Where the solve for R̂ leaves the
// range, the residual of R̂'s heaviest column (tier2ResidualLo) can still
// prove η_lo ≥ 1 before that fallback. The forward results of every solve
// are range-checked too, so each product the solve forms is of in-range
// values. The tier only refutes or blocks: its points never count as
// verified nor as determined.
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

// tier2Kind is the outcome of the second tier at a point.
type tier2Kind uint8

const (
	tier2Undetermined tier2Kind = iota
	tier2Judged
	tier2Block
)

// tier2Point is the work of the second tier at one point that does not
// depend on the model judged: per entry (row-major p×m) the response g
// (D included), delta0 the bound on |g − G| the judge adds 4ε·|tf| to,
// the terms T̂ and dT, and data, δ_data/(1 − η) already scaled; exact
// marks values from the exact pencil, whose dT is zero and which refute
// whatever T.
type tier2Point struct {
	kind                      tier2Kind
	exact                     bool
	etaLo, etaHi              float64
	g                         []complex128
	delta0, terms, dTer, data []float64
}

// tier2ExactMaxOrder is the largest order whose undecided second-tier
// points the exact pencil decides; above it they block. A test seam.
var tier2ExactMaxOrder = exactDetMaxOrder

// tier2Widen is a test-only seam, nil outside tests: it replaces the
// double-double interval [η_lo, η_hi] before it is used.
var tier2Widen func(lo, hi float64) (float64, float64)

// tier2Round raises a bound computed in double, a nested sum of three
// levels of at most n nonnegative products of rounded magnitudes, past
// its rounding.
func tier2Round(n int) float64 { return 1 + gammaN(4*n+8) }

// tier2Data holds the stored data of a model as the second tier reads it.
type tier2Data struct {
	n, m, p    int
	a, e, b, c []float64
	d          []float64
}

func newTier2Data(sys *System) *tier2Data {
	n, m, p := sys.Dims()
	return &tier2Data{n: n, m: m, p: p, a: denseData(sys.A), e: denseData(sys.E), b: denseData(sys.B),
		c: denseData(sys.C), d: denseData(sys.D)}
}

// tier2InRange reports whether |x| is zero or within [2⁻⁴⁰⁰, 2⁵⁰⁰], where
// the double-double operations of the tier round as ddOpErr assumes.
func tier2InRange(x float64) bool {
	x = math.Abs(x)
	return x == 0 || x >= 0x1p-400 && x <= 0x1p500
}

func tier2InRangeC(z ddComplex) bool {
	return tier2InRange(z.re.hi) && tier2InRange(z.im.hi)
}

// pencilTier2At is the second tier at s for sys.
func pencilTier2At(sys *System, x *tier2Data, s complex128) tier2Point {
	pt, ok := pencilTier2DD(x, s)
	if ok {
		return pt
	}
	if x.n > tier2ExactMaxOrder {
		return tier2Point{kind: tier2Block, etaLo: pt.etaLo, etaHi: pt.etaHi}
	}
	return pencilTier2Exact(sys, x, s)
}

// pencilTier2DD is the double-double stage of pencilTier2At; false where
// it decides nothing. Where the stored data leave the tier's range it runs
// on their power-of-two scaling (pencilPow2Scaled, D apart), under which
// η_d is invariant, and scales the response and its bounds back exactly,
// D added after.
func pencilTier2DD(x *tier2Data, s complex128) (tier2Point, bool) {
	pt, ok, inRange := pencilTier2DDOn(x, s)
	if ok || inRange {
		return pt, ok
	}
	sa, se, sb, sc, shift, scaled := pencilPow2Scaled(x.a, x.e, x.b, x.c, s)
	if !scaled {
		return pt, false
	}
	xs := &tier2Data{n: x.n, m: x.m, p: x.p, a: sa, e: se, b: sb, c: sc, d: make([]float64, len(x.d))}
	pt, ok, _ = pencilTier2DDOn(xs, s)
	if !ok || pt.kind != tier2Judged {
		return pt, ok
	}
	rnd := tier2Round(x.n)
	exact := true
	back := func(v float64) float64 {
		y := math.Ldexp(v, shift)
		exact = exact && math.Ldexp(y, -shift) == v
		return y
	}
	for e, dv := range x.d {
		ad := math.Abs(dv)
		g := complex(back(real(pt.g[e])), back(imag(pt.g[e])))
		pt.g[e] = g + complex(dv, 0)
		pt.delta0[e] = back(pt.delta0[e]) + 2*eps()*(cmplx.Abs(g)+ad)
		pt.terms[e] = back(pt.terms[e]) + ad
		pt.dTer[e] = back(pt.dTer[e]) + 2*eps()*pt.terms[e]
		pt.data[e] = back(pt.data[e]) + eps()*rnd*ad/(1-pt.etaHi)
		if !finiteAll(real(pt.g[e]), imag(pt.g[e]), pt.delta0[e], pt.terms[e], pt.dTer[e], pt.data[e]) {
			return pt, false
		}
	}
	return pt, exact
}

// pencilTier2DDOn is pencilTier2DD on the data x as they are, also
// reporting whether every value stayed in the tier's range.
func pencilTier2DDOn(x *tier2Data, s complex128) (pt tier2Point, ok, inRange bool) {
	n, m, p := x.n, x.m, x.p
	sr, si := real(s), imag(s)
	as := cmplx.Abs(s)
	if !tier2InRange(sr) || !tier2InRange(si) || !isFinite(as) {
		return tier2Point{}, false, false
	}
	pd := make([]float64, n*n)
	md := make([]float64, n)
	lu := make([]ddComplex, n*n)
	for i := range n {
		for j := range n {
			ev, av := x.e[i*n+j], x.a[i*n+j]
			re, im := ddProd(sr, ev), ddProd(si, ev)
			if !tier2InRange(re.hi) || !tier2InRange(im.hi) || !tier2InRange(av) {
				return tier2Point{}, false, false
			}
			lu[i*n+j] = ddComplex{re.add(dd{-av, 0}), im}
			pd[i*n+j] = as*math.Abs(ev) + math.Abs(av)
			md[i] += pd[i*n+j]
		}
		if !(md[i] > 0) || !isFinite(md[i]) {
			return tier2Point{}, false, isFinite(md[i])
		}
	}
	f := &ddPencilLU{n: n, lu: lu, pd: pd, md: md}
	if ok, inRange := f.factor(); !ok {
		return tier2Point{}, false, inRange
	}
	rnd := tier2Round(n)
	inv, ok := f.inverse()
	if !ok {
		if v := tier2PickColumn(inv, md, n); v != nil {
			if lo := tier2ResidualLo(x, s, v); lo >= 1 {
				return tier2Point{kind: tier2Undetermined, etaLo: lo, etaHi: math.Inf(1)}, true, true
			}
		}
		return tier2Point{}, false, false
	}
	absR, ahat, theta := f.absR, f.ahat, f.theta
	amax := 0.0
	for _, v := range ahat {
		amax = math.Max(amax, v)
	}
	if !isFinite(amax) || math.IsNaN(theta) {
		return pt, false, false
	}
	lo, hi := eps()*amax/(1+theta)/rnd, math.Inf(1)
	if theta < 1 {
		hi = eps() * amax / (1 - theta) * rnd
	}
	if tier2Widen != nil {
		lo, hi = tier2Widen(lo, hi)
	}
	pt = tier2Point{etaLo: lo, etaHi: hi}
	if lo >= 1 {
		pt.kind = tier2Undetermined
		return pt, true, true
	}
	if !(theta < 1) || !(hi < 1) {
		return pt, false, true
	}
	u := make([]ddComplex, n*m)
	for i := range n {
		for j := range m {
			u[i*m+j] = ddComplex{re: dd{x.b[i*m+j], 0}}
		}
	}
	absUh, du, ok := f.solveBounded(u, m)
	if !ok {
		return pt, false, false
	}
	kap := theta / (1 - theta)
	ubar := make([]float64, n*m)
	for i, v := range absUh {
		ubar[i] = v + du[i]
	}
	z := make([]float64, n*m)
	zk := make([]float64, m)
	for j := range m {
		for l := range n {
			v := math.Abs(x.b[l*m+j])
			for q := range n {
				v += pd[l*n+q] * ubar[q*m+j]
			}
			z[l*m+j] = v * rnd
			zk[j] = math.Max(zk[j], z[l*m+j]/md[l])
		}
	}
	pm := p * m
	pt.g, pt.delta0, pt.terms, pt.dTer, pt.data = make([]complex128, pm), make([]float64, pm), make([]float64, pm), make([]float64, pm), make([]float64, pm)
	lam := make([]float64, n)
	gdd := gammaDD(n + 1)
	for i := range p {
		ci := x.c[i*n : i*n+n]
		ca := 0.0
		for l := range n {
			var acc ddComplex
			bnd := 0.0
			for q := range n {
				if ci[q] == 0 {
					continue
				}
				acc = acc.add(ddComplex{re: dd{ci[q], 0}}.mul(inv[q*n+l]))
				bnd += math.Abs(ci[q]) * absR[q*n+l]
			}
			lam[l] = acc.abs() + gdd*bnd
			ca += math.Abs(ci[l]) * ahat[l]
		}
		for j := range m {
			e := i*m + j
			dij := x.d[e]
			gs := ddComplex{re: dd{dij, 0}}
			cu, cd, t, cub := 0.0, 0.0, 0.0, 0.0
			lz := 0.0
			for l := range n {
				cl := math.Abs(ci[l])
				if ci[l] != 0 {
					gs = gs.add(ddComplex{re: dd{ci[l], 0}}.mul(u[l*m+j]))
				}
				cu += cl * absUh[l*m+j]
				cd += cl * du[l*m+j]
				t += cl * cabs(u[l*m+j].complex128())
				cub += cl * ubar[l*m+j]
				lz += lam[l] * z[l*m+j]
			}
			gv := gs.complex128()
			ad := math.Abs(dij)
			cd *= rnd
			pt.g[e] = gv
			pt.delta0[e] = cd + gammaDD(n+4)*(cu+ad) + 2*eps()*cmplx.Abs(gv) + eps()*(cmplx.Abs(gv)+ad)
			pt.terms[e] = t + ad
			pt.dTer[e] = cd + gammaN(n+5)*(t+ad)
			data := eps() * rnd * (lz + zk[j]*kap*ca + cub + ad) / (1 - hi)
			pt.data[e] = data
			if !finiteAll(real(gv), imag(gv), pt.delta0[e], pt.terms[e], pt.dTer[e], data) {
				return pt, false, false
			}
		}
	}
	pt.kind = tier2Judged
	return pt, true, true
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

// pencilTier2Exact is the exact stage of pencilTier2At: U and R from one
// exact elimination of sE − A against [B I] (exactPencilAt), η_d, G and T
// exact (exactEntry) and δ_data from the exact R and U rounded.
func pencilTier2Exact(sys *System, x *tier2Data, s complex128) tier2Point {
	n, m, p := x.n, x.m, x.p
	bi := mat.NewDense(n, m+n, nil)
	for i := range n {
		for j := range m {
			bi.Set(i, j, x.b[i*m+j])
		}
		bi.Set(i, m+i, 1)
	}
	ur, ui := exactPencilAt(&System{A: sys.A, E: sys.E, B: bi, C: sys.C, D: sys.D, Dt: sys.Dt}, s)
	if ur == nil {
		return tier2Point{kind: tier2Undetermined, exact: true, etaLo: math.Inf(1), etaHi: math.Inf(1)}
	}
	at := func(i, j int) complex128 {
		a, _ := ur[i][j].Float64()
		b, _ := ui[i][j].Float64()
		return complex(a, b)
	}
	as := cmplx.Abs(s)
	pd := make([]float64, n*n)
	md := make([]float64, n)
	for i := range n {
		for j := range n {
			pd[i*n+j] = as*math.Abs(x.e[i*n+j]) + math.Abs(x.a[i*n+j])
			md[i] += pd[i*n+j]
		}
	}
	r := make([]complex128, n*n)
	etaD := 0.0
	for i := range n {
		v := 0.0
		for l := range n {
			r[i*n+l] = at(i, m+l)
			v += cmplx.Abs(r[i*n+l]) * md[l]
		}
		etaD = math.Max(etaD, v)
	}
	etaD *= eps()
	pt := tier2Point{exact: true, etaLo: etaD, etaHi: etaD}
	if !(etaD < 1) {
		pt.kind = tier2Undetermined
		return pt
	}
	absU := make([]float64, n*m)
	for l := range n {
		for j := range m {
			absU[l*m+j] = cmplx.Abs(at(l, j))
		}
	}
	pm := p * m
	pt.g, pt.delta0, pt.terms, pt.dTer, pt.data = make([]complex128, pm), make([]float64, pm), make([]float64, pm), make([]float64, pm), make([]float64, pm)
	lam := make([]float64, n)
	for i := range p {
		for l := range n {
			var acc complex128
			for q := range n {
				acc += complex(x.c[i*n+q], 0) * r[q*n+l]
			}
			lam[l] = cmplx.Abs(acc)
		}
		for j := range m {
			e := i*m + j
			g, T := exactEntry(sys, ur, ui, i, j)
			data := math.Abs(x.d[e])
			for l := range n {
				w := math.Abs(x.b[l*m+j])
				for q := range n {
					w += pd[l*n+q] * absU[q*m+j]
				}
				data += lam[l]*w + math.Abs(x.c[i*n+l])*absU[l*m+j]
			}
			pt.g[e], pt.terms[e] = g, T
			pt.delta0[e] = 4 * eps() * (cmplx.Abs(g) + T)
			pt.data[e] = eps() * data / (1 - etaD)
		}
	}
	pt.kind = tier2Judged
	return pt
}

// judgeTier2 judges the model rows evaluates at s against the second tier
// pt, refute-only: an entry refutes when |g − tf| − δ > tol·max(scale,
// T̂ + δ_T) + δ_data/(1 − η) outside the windows guarding it, δ = delta0 +
// 4ε·mag, scale the largest |g|, |tf| of the row; with δ_T ≥ T̂ (not
// exact) it does not refute. A block point blocks.
func judgeTier2(rows descriptorRows, s complex128, pt tier2Point, win tfWindows, p, m int, r []complex128, mag []float64) descriptorTFPoint {
	var jp descriptorTFPoint
	switch pt.kind {
	case tier2Block:
		jp.blocked = true
		return jp
	case tier2Undetermined:
		return jp
	}
	tol := math.Sqrt(eps())
	for i := range p {
		if !rows.at(i, s, r, mag) {
			continue
		}
		scale := 0.0
		for j := range m {
			scale = math.Max(scale, math.Max(cmplx.Abs(r[j]), cmplx.Abs(pt.g[i*m+j])))
		}
		if !isFinite(scale) {
			continue
		}
		for j := range m {
			e := i*m + j
			if win.guards(s, i, j) {
				continue
			}
			diff := cmplx.Abs(pt.g[e] - r[j])
			delta := pt.delta0[e] + 4*eps()*mag[j]
			T, dT := pt.terms[e], pt.dTer[e]
			thr := tol*math.Max(scale, T+dT) + pt.data[e]
			if !finiteAll(diff, delta, thr) || !pt.exact && !(dT < T) {
				continue
			}
			jp.worst = math.Max(jp.worst, (diff-delta)/thr)
			if diff-delta > thr {
				jp.refuted = true
				jp.refutedEntries = append(jp.refutedEntries, e)
			}
		}
	}
	return jp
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

// tier2PickColumn returns the column l of the computed inverse inv with
// the largest m_l·max_i |inv_il|, its components below the tier's range
// set to zero, or nil if none is finite, below 2⁵⁰⁰ and nonzero.
func tier2PickColumn(inv []ddComplex, md []float64, n int) []ddComplex {
	flush := func(v dd) (dd, bool) {
		a := math.Abs(v.hi)
		if a < 0x1p-400 {
			return dd{}, true
		}
		return v, a <= 0x1p500
	}
	var best []ddComplex
	bestScore := 0.0
	for l := range n {
		v := make([]ddComplex, n)
		vmax, ok := 0.0, true
		for i := range n {
			re, okR := flush(inv[i*n+l].re)
			im, okI := flush(inv[i*n+l].im)
			if !okR || !okI {
				ok = false
				break
			}
			v[i] = ddComplex{re, im}
			vmax = math.Max(vmax, v[i].abs())
		}
		if sc := vmax * md[l]; ok && isFinite(sc) && sc > bestScore {
			best, bestScore = v, sc
		}
	}
	return best
}

// tier2ResidualLo is a lower bound on η_d at s from any vector v of
// in-range values: v = R(Mv) gives |v_i| ≤ ρ·Σ_l |R_il|·m_l with ρ =
// max_l |(Mv)_l|/m_l, so η_d ≥ ε·‖v‖∞/ρ whatever the accuracy of v. Mv is
// formed in double-double from M̂ as pencilTier2DDOn forms it, its error
// bounded by (u + γ_dd(2n+8)(1 + u))·Pd|v|: per component a complex
// product costs at most three double-double operations and each of the n
// sums one, √2 turns componentwise into modulus, and 2n+8 ≥ √2(n+3)
// covers both. The real part of M̂_ij may cancel below the range, but
// s·e_ij, a_ij and v_j are range-checked, so each nonzero term has
// Pd_ij·|v_j| ≥ 2⁻⁸⁰⁰ and its share of the bound is at least 2⁻⁹⁰⁰,
// far above an underflow error near 2⁻¹⁰⁷⁴ per operation. Zero where a
// value leaves the tier's range.
func tier2ResidualLo(x *tier2Data, s complex128, v []ddComplex) float64 {
	n := x.n
	sr, si := real(s), imag(s)
	as := cmplx.Abs(s)
	if !tier2InRange(sr) || !tier2InRange(si) || !isFinite(as) || !allInRangeC(v) {
		return 0
	}
	c := ddOpErr + gammaDD(2*n+8)*(1+ddOpErr)
	vmax := 0.0
	av := make([]float64, n)
	for j, z := range v {
		av[j] = z.abs()
		vmax = math.Max(vmax, av[j])
	}
	rho := 0.0
	for i := range n {
		var acc ddComplex
		md, pv := 0.0, 0.0
		for j := range n {
			ev, aij := x.e[i*n+j], x.a[i*n+j]
			re, im := ddProd(sr, ev), ddProd(si, ev)
			if !tier2InRange(re.hi) || !tier2InRange(im.hi) || !tier2InRange(aij) {
				return 0
			}
			pij := as*math.Abs(ev) + math.Abs(aij)
			md += pij
			pv += pij * av[j]
			if v[j].re.hi != 0 || v[j].im.hi != 0 {
				acc = acc.add(ddComplex{re.add(dd{-aij, 0}), im}.mul(v[j]))
			}
		}
		if !(md > 0) || !isFinite(acc.abs()) {
			return 0
		}
		rho = math.Max(rho, (acc.abs()+c*pv)/md)
	}
	rnd := tier2Round(n)
	lo := eps() * vmax / (rho * rnd * rnd * rnd)
	if math.IsNaN(lo) {
		return 0
	}
	return lo
}
