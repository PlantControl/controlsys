package controlsys

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"slices"
	"sync"

	"plantcontrol.org/v1/gonum/mat"
)

// pencilBoundedResp is the response of a descriptor model at points s by GEPP
// on sE − A, per entry (row-major p×m per point) with the first-order
// bounds of boundedResponse generalised to the pencil. comp bounds the
// error of the computed strictly proper part Ĉ(sE−A)⁻¹B̂: Û is refined
// pencilRefineSteps times against the residual B − (sE − A)Û formed in
// double-double (pencilResidualDD), and comp = (1 + 2(n+4)ε)·(Λ·ρ +
// γ_{n+1}|C||Û|), ρ the bound on the exact residual and Λ = |L̂| + (η/(1 −
// η) + γ_n)·|C||R̂| the multiplier that covers the error of the computed
// L̂ = Ĉ(sE−A)⁻¹ and R̂ = (sE−A)⁻¹. data, ε·(Λ(|s||E| + |A|)|U| + |C||U| +
// Λ|B| + |D|), is the componentwise change of G(s) when every stored entry
// moves by ε relative: the pencil form of sensWork.bound. terms is the
// entry's terms T̂ = Σ_l |C_il||Û_lj| + |D_ij| and dTer the bound
// ε·(|C|(|R̂|(|s||E| + |A|)|Û| + |R̂||B|) + T̂) + comp on |T̂ − T|, as
// zpkPointFactors bounds the terms of an explicit model. eta is the
// point's determinacy η (pencilDeterminacy); where η < 1 comp, data and
// dTer are scaled by 1/(1 − η), and where η ≥ 1 the point is undetermined
// and its bounds are not valid. ok is false at a point where GEPP meets an
// exactly zero pivot or an output is NaN or ±Inf both on the stored data
// and on their power-of-two scaling (pencilPow2Scaled): such a point is
// undetermined. g excludes D.
type pencilBoundedResp struct {
	p, m                    int
	g                       []complex128
	comp, data, terms, dTer []float64
	eta                     []float64
	ok                      []bool
}

func newPencilBoundedResponse(sys *System, pts []complex128) pencilBoundedResp {
	n, m, p := sys.Dims()
	np, pm := len(pts), p*m
	out := pencilBoundedResp{p: p, m: m, g: make([]complex128, np*pm), comp: make([]float64, np*pm),
		data: make([]float64, np*pm), terms: make([]float64, np*pm), dTer: make([]float64, np*pm),
		eta: make([]float64, np), ok: make([]bool, np)}
	rinv := make([]complex128, n*n)
	absR := make([]float64, n*n)
	rw, rbm := make([]float64, n*m), make([]float64, n*m)
	res, lo := make([]complex128, n*m), make([]complex128, n*m)
	a, e, b, c := denseData(sys.A), denseData(sys.E), denseData(sys.B), denseData(sys.C)
	x := make([]complex128, n*n)
	piv, perm := make([]int, n), make([]int, n)
	luRow := make([]float64, n)
	cr := make([]float64, p*n)
	u, v := make([]complex128, n*m), make([]complex128, n*p)
	absU, au, eu, rb := make([]float64, n*m), make([]float64, n*m), make([]float64, n*m), make([]float64, n*m)
	gam := make([]float64, n)
	for i := range n {
		k := 0
		for j := range n {
			if a[i*n+j] != 0 || e[i*n+j] != 0 {
				k++
			}
		}
		gam[i] = float64(24*k+8) * ddOpErr
	}
	safety, gn := 1+2*float64(n+4)*eps(), gammaN(n+1)
	// point evaluates point k at s from the data a, e, b, c, whose response
	// is 2^−shift times the stored model's (D apart), and reports whether
	// every output is finite and the scaling back exact.
	point := func(k int, s complex128, a, e, b, c []float64, shift int) bool {
		for i := range n * n {
			x[i] = s*complex(e[i], 0) - complex(a[i], 0)
		}
		if !cgeppFactor(x, n, piv) {
			return false
		}
		for i, bv := range b {
			u[i] = complex(bv, 0)
		}
		for i := range n {
			for j := range p {
				v[i*p+j] = complex(c[j*n+i], 0)
			}
		}
		cgeppSolve(x, n, piv, u, m)
		cgeppSolveT(x, n, piv, v, p)
		clear(rinv)
		for i := range n {
			rinv[i*n+i] = 1
		}
		cgeppSolve(x, n, piv, rinv, n)
		for i, z := range rinv {
			absR[i] = cabs(z)
		}
		as := cmplx.Abs(s)
		eta := pencilDeterminacy(x, piv, absR, n, perm, luRow)
		out.eta[k] = eta
		grow := 1.0
		if eta < 1 {
			grow = 1 / (1 - eta)
		}
		clear(lo)
		for range pencilRefineSteps {
			pencilResidualDD(a, e, b, s, u, lo, n, m, res)
			cgeppSolve(x, n, piv, res, m)
			for i := range lo {
				lo[i] += res[i]
			}
		}
		pencilResidualDD(a, e, b, s, u, lo, n, m, res)
		for i := range u {
			u[i] += lo[i]
		}
		for i := range n * m {
			absU[i] = cabs(u[i])
		}
		for i := range n {
			for j := range m {
				var sa, se float64
				for l := range n {
					sa += math.Abs(a[i*n+l]) * absU[l*m+j]
					se += math.Abs(e[i*n+l]) * absU[l*m+j]
				}
				au[i*m+j], eu[i*m+j] = sa, se
				rb[i*m+j] = (1+2*eps())*cabs(res[i*m+j]) + gam[i]*(math.Abs(b[i*m+j])+sa+as*se)
			}
		}
		for i := range n {
			for j := range m {
				var w, bb float64
				for l := range n {
					w += absR[i*n+l] * (au[l*m+j] + as*eu[l*m+j])
					bb += absR[i*n+l] * math.Abs(b[l*m+j])
				}
				rw[i*m+j], rbm[i*m+j] = w, bb
			}
		}
		mult := 1.0
		if eta < 1 {
			mult = eta/(1-eta) + gammaN(n)
		}
		for i := range p {
			for l := range n {
				w := 0.0
				for q := range n {
					w += math.Abs(c[i*n+q]) * absR[q*n+l]
				}
				cr[i*n+l] = w
			}
		}
		exact := true
		back := func(x float64) float64 {
			if shift == 0 {
				return x
			}
			y := math.Ldexp(x, shift)
			exact = exact && math.Ldexp(y, -shift) == x
			return y
		}
		finite := isFinite(eta)
		o := k * pm
		for i := range p {
			for j := range m {
				var g complex128
				var tc, cu, t, ct float64
				for l := range n {
					cl := c[i*n+l]
					g += complex(cl, 0) * u[l*m+j]
					al := cabs(v[l*p+i]) + mult*cr[i*n+l]
					tc += al * rb[l*m+j]
					cu += math.Abs(cl) * absU[l*m+j]
					t += al * (au[l*m+j] + as*eu[l*m+j] + math.Abs(b[l*m+j]))
					ct += math.Abs(cl) * (rw[l*m+j] + rbm[l*m+j])
				}
				g = complex(back(real(g)), back(imag(g)))
				tc, cu, t, ct = back(tc), back(cu), back(t), back(ct)
				d := math.Abs(sys.D.At(i, j))
				q := o + i*m + j
				out.g[q] = g
				out.comp[q] = grow * safety * (tc + gn*cu)
				out.data[q] = grow * eps() * (t + cu + d)
				out.terms[q] = cu + d
				out.dTer[q] = grow*eps()*(ct+cu+d) + out.comp[q]
				finite = finite && isFinite(real(g)) && isFinite(imag(g)) && isFinite(out.comp[q]) &&
					isFinite(out.data[q]) && isFinite(out.dTer[q])
			}
		}
		return finite && exact
	}
	for k, s := range pts {
		if point(k, s, a, e, b, c, 0) {
			out.ok[k] = true
			continue
		}
		if sa, se, sb, sc, shift, ok := pencilPow2Scaled(a, e, b, c, s); ok {
			out.ok[k] = point(k, s, sa, se, sb, sc, shift)
		}
	}
	return out
}

// pencilPow2Scaled returns the data of a pencil scaled by powers of two for
// a point s where the stored data over- or underflow: 2^−eM·A, 2^−eM·E,
// 2^−eB·B and 2^−eC·C with eM, eB and eC the binary exponents of max(|s|·
// max|E|, max|A|), max|B| and max|C|, whose response is 2^−shift times the
// stored one, shift = eC + eB − eM; false when no scaling applies or one
// is inexact.
func pencilPow2Scaled(a, e, b, c []float64, s complex128) (sa, se, sb, sc []float64, shift int, ok bool) {
	exp := func(vs ...[]float64) (int, bool) {
		mx := 0.0
		for _, v := range vs {
			for _, x := range v {
				mx = math.Max(mx, math.Abs(x))
			}
		}
		if mx == 0 || !isFinite(mx) {
			return 0, false
		}
		return frexpExp(mx), true
	}
	ea, okA := exp(a)
	ee, okE := exp(e)
	eB, okB := exp(b)
	eC, okC := exp(c)
	if !okB || !okC || !okA && !okE {
		return nil, nil, nil, nil, 0, false
	}
	eM := ea
	if as := cmplx.Abs(s); okE && as != 0 && isFinite(as) {
		if es := frexpExp(as) + ee; !okA || es > ea {
			eM = es
		}
	}
	scale := func(v []float64, by int) ([]float64, bool) {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = math.Ldexp(x, -by)
			if math.Ldexp(out[i], by) != x {
				return nil, false
			}
		}
		return out, true
	}
	var okS [4]bool
	sa, okS[0] = scale(a, eM)
	se, okS[1] = scale(e, eM)
	sb, okS[2] = scale(b, eB)
	sc, okS[3] = scale(c, eC)
	if !okS[0] || !okS[1] || !okS[2] || !okS[3] || eM == 0 && eB == 0 && eC == 0 {
		return nil, nil, nil, nil, 0, false
	}
	return sa, se, sb, sc, eC + eB - eM, true
}

// exactCertPrec is the precision at which descriptorTFVerified evaluates
// the returned coefficients.
const exactCertPrec = 320

// bigPolyAt evaluates the descending float64 coefficients c at s by
// Horner's rule at exactCertPrec bits, unrounded: its exponent range does
// not overflow where s^deg does in float64.
func bigPolyAt(c []float64, s complex128) (re, im *big.Float) {
	return bigPolyAtOf(bigCoeffs(c), s)
}

// bigCoeffs converts c to exactCertPrec bits, exactly.
func bigCoeffs(c []float64) []*big.Float {
	out := make([]*big.Float, len(c))
	for i, v := range c {
		out[i] = new(big.Float).SetPrec(exactCertPrec).SetFloat64(v)
	}
	return out
}

// bigPolyAtOf is bigPolyAt of coefficients already at exactCertPrec bits.
func bigPolyAtOf(c []*big.Float, s complex128) (re, im *big.Float) {
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	sr, si := nw().SetFloat64(real(s)), nw().SetFloat64(imag(s))
	re, im = nw(), nw()
	var t1, t2 big.Float
	t1.SetPrec(exactCertPrec)
	t2.SetPrec(exactCertPrec)
	for _, v := range c {
		nr := nw().Sub(t1.Mul(re, sr), t2.Mul(im, si))
		ni := nw().Add(t1.Mul(re, si), t2.Mul(im, sr))
		re, im = nr.Add(nr, v), ni
	}
	return re, im
}

// bigDen is a denominator value d = dr + j·di at exactCertPrec bits with
// |d|², the divisor of bigDen.quo.
type bigDen struct{ dr, di, d2 *big.Float }

func newBigDen(den []float64, s complex128) bigDen {
	return newBigDenOf(bigCoeffs(den), s)
}

// newBigDenOf is newBigDen of coefficients already at exactCertPrec bits.
func newBigDenOf(den []*big.Float, s complex128) bigDen {
	dr, di := bigPolyAtOf(den, s)
	d2 := new(big.Float).SetPrec(exactCertPrec).Mul(dr, dr)
	d2.Add(d2, new(big.Float).SetPrec(exactCertPrec).Mul(di, di))
	return bigDen{dr, di, d2}
}

// quo returns num(s)/d at exactCertPrec bits, rounded once to complex128:
// rounding numerator and denominator first would overflow when only
// s^deg of one does (a false 0 or NaN). ok is false when d is zero.
func (d bigDen) quo(num []float64, s complex128) (complex128, bool) {
	return d.quoOf(bigCoeffs(num), s)
}

// quoOf is quo of a numerator already at exactCertPrec bits.
func (d bigDen) quoOf(num []*big.Float, s complex128) (complex128, bool) {
	if d.d2.Sign() == 0 {
		return 0, false
	}
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	nr, ni := bigPolyAtOf(num, s)
	re := nw().Add(nw().Mul(nr, d.dr), nw().Mul(ni, d.di))
	im := nw().Sub(nw().Mul(ni, d.dr), nw().Mul(nr, d.di))
	a, _ := re.Quo(re, d.d2).Float64()
	b, _ := im.Quo(im, d.d2).Float64()
	return complex(a, b), true
}

// tfEntryAt is num(s)/den(s) of descending float64 coefficients, divided
// at exactCertPrec bits and rounded once (bigDen.quo).
func tfEntryAt(num, den []float64, s complex128) (complex128, bool) {
	return newBigDen(den, s).quo(num, s)
}

// pencilRefineSteps is the number of refinement steps of the solve in
// newPencilBoundedResponse: the correction is accumulated apart from Û, so
// the residual sees Û + δ unrounded.
const pencilRefineSteps = 2

// pencilResidualDD sets r to B − (sE − A)·(u + w) for the n×n row-major a,
// e and the n×m b, u, w, every product and sum in double-double
// (margin_ddeval.go), then rounded. Each of the k column positions of the
// row where A or E is nonzero adds, for u and w each, A's two exact
// products (ddProd) and one dd addition, and s·E·z as two exact products
// sr·e, si·e, four dd multiplications, two dd additions and one dd
// subtraction: at most 12 dd operations per position and vector, so a term
// passes through at most 24k + 8 operations of relative error ddOpErr
// each, and |r − r̂| ≤ ε|r̂| + (24k + 8)·ddOpErr·(|B| + (|A| + |s||E|)|u + w|)
// per entry, k the nonzeros of the row of A and E counted once per column.
func pencilResidualDD(a, e, b []float64, s complex128, u, w []complex128, n, m int, r []complex128) {
	sr, si := real(s), imag(s)
	for i := range n {
		for j := range m {
			acc := ddComplex{re: dd{b[i*m+j], 0}}
			for l := range n {
				av, ev := a[i*n+l], e[i*n+l]
				if av == 0 && ev == 0 {
					continue
				}
				er, ei := ddProd(sr, ev), ddProd(si, ev)
				for _, z := range [2]complex128{u[l*m+j], w[l*m+j]} {
					if z == 0 {
						continue
					}
					zr, zi := dd{real(z), 0}, dd{imag(z), 0}
					acc = acc.add(ddComplex{ddProd(av, real(z)), ddProd(av, imag(z))})
					acc = acc.sub(ddComplex{er.mul(zr).add(ei.mul(zi).neg()), er.mul(zi).add(ei.mul(zr))})
				}
			}
			r[i*m+j] = acc.complex128()
		}
	}
}

// pencilDeterminacy is η(s) = γ_n·max_i Σ_l |R_il|·w_l, w = Pᵀ(|L_f||U_f|)·1
// the row sums of the backward error bound of the GEPP factors PM = L_fU_f
// of M = sE − A (cgeppFactor's x and piv, M + ΔM = PᵀL_fU_f with |ΔM| ≤
// γ_n·Pᵀ|L_f||U_f|), and absR = |R̂|, R̂ the computed M⁻¹: a bound on
// ‖R̂·ΔM‖ in the row norm. Below 1 the factorization determines the
// response at s and the first-order bounds hold scaled by 1/(1 − η); at or
// above 1 the point is undetermined and is never counted. It is the one
// determinacy test of the descriptor TF certificate and its census. perm
// and luRow are scratch of length n.
func pencilDeterminacy(x []complex128, piv []int, absR []float64, n int, perm []int, luRow []float64) float64 {
	for i := range perm {
		perm[i] = i
	}
	for k := range n {
		perm[k], perm[piv[k]] = perm[piv[k]], perm[k]
	}
	for r := range n {
		w := 0.0
		for q := 0; q <= r; q++ {
			lq := 1.0
			if q < r {
				lq = cabs(x[r*n+q])
			}
			if lq == 0 {
				continue
			}
			uq := 0.0
			for j := q; j < n; j++ {
				uq += cabs(x[q*n+j])
			}
			w += lq * uq
		}
		luRow[perm[r]] = w
	}
	worst := 0.0
	for i := range n {
		v := 0.0
		for l := range n {
			v += absR[i*n+l] * luRow[l]
		}
		worst = max(worst, v)
	}
	return gammaN(n) * worst
}

// finiteAll reports whether no v is NaN or ±Inf.
func finiteAll(v ...float64) bool {
	for _, x := range v {
		if !isFinite(x) {
			return false
		}
	}
	return true
}

func denseData(a *mat.Dense) []float64 {
	r, c := a.Dims()
	out := make([]float64, r*c)
	for i := range r {
		for j := range c {
			out[i*c+j] = a.At(i, j)
		}
	}
	return out
}

// tfShape returns the roots of tf, the poles of every row's denominator
// and the zeros of every entry's numerator, the poles alone, its largest
// row denominator degree and the most by which an entry's numerator degree
// exceeds its row's; false when a root search fails.
func tfShape(tf *TransferFunc) (roots, poles []complex128, nf, polyDeg int, ok bool) {
	add := func(dst []complex128, c []float64) ([]complex128, bool) {
		c = trimLeadingZeros(c)
		if len(c) < 2 {
			return dst, true
		}
		r, err := Poly(c).Roots()
		if err != nil {
			return nil, false
		}
		for _, z := range r {
			if !slices.Contains(dst, z) {
				dst = append(dst, z)
			}
		}
		return dst, true
	}
	for i, den := range tf.Den {
		d := len(trimLeadingZeros(den)) - 1
		nf = max(nf, d)
		if poles, ok = add(poles, den); !ok {
			return nil, nil, 0, 0, false
		}
		for _, num := range tf.Num[i] {
			polyDeg = max(polyDeg, len(trimLeadingZeros(num))-1-d)
			if roots, ok = add(roots, num); !ok {
				return nil, nil, 0, 0, false
			}
		}
	}
	for _, z := range poles {
		if !slices.Contains(roots, z) {
			roots = append(roots, z)
		}
	}
	return roots, poles, nf, polyDeg, true
}

// rootBand returns the band of roots on the frequency axis: for a
// continuous model the least and largest nonzero finite |λ|, falling back
// to the data scale ‖A‖/‖E‖ of sys when there are none; for a discrete one
// the least nonzero |λ − 1| (at least √ε) and π.
func rootBand(sys *System, roots []complex128) (lo, hi float64) {
	discrete := sys.Dt != 0
	lo, hi = math.Inf(1), 0.0
	for _, z := range roots {
		w := cmplx.Abs(z)
		if discrete {
			w = cmplx.Abs(z - 1)
		}
		if w > 0 && !math.IsInf(w, 0) && !math.IsNaN(w) {
			lo, hi = math.Min(lo, w), math.Max(hi, w)
		}
	}
	if discrete {
		lo = math.Max(math.Min(lo, math.Pi), math.Sqrt(eps()))
		return lo, math.Pi
	}
	if hi == 0 {
		w := mat.Norm(sys.A, 2) / mat.Norm(sys.E, 2)
		if !(w > 0) || math.IsInf(w, 0) {
			w = 1
		}
		lo, hi = w, w
	}
	return lo, hi
}

// axisPoint is j·w for a continuous model, e^{jw} for a discrete one.
func axisPoint(discrete bool, w float64) complex128 {
	if discrete {
		return cmplx.Rect(1, w)
	}
	return complex(0, w)
}

// descriptorTFLadder returns the half-decade frequencies 10^(k/2), k
// integer, over [10⁻³·lo, 10³·hi] (over [10⁻³·lo, π] for a discrete model):
// the census of descriptorTFVerified judges at these and the certificate
// probes them all, so every census point is a certificate point.
func descriptorTFLadder(lo, hi float64, discrete bool) []complex128 {
	var pts []complex128
	top := 1e3 * hi
	if discrete {
		top = math.Pi
	}
	for k := math.Floor(2 * math.Log10(1e-3*lo)); math.Pow(10, k/2) <= top; k++ {
		pts = append(pts, axisPoint(discrete, math.Pow(10, k/2)))
	}
	return pts
}

// descriptorTFProbes returns the structured points of descriptorTFVerified
// for tf of sys: the axis points of tf's roots (eigenAxisProbes,
// gapProbePoints), s = 0 (z = 1 and z = −1 for a discrete model), and the
// half-decade ladder (descriptorTFLadder) over the roots' band.
func descriptorTFProbes(sys *System, roots []complex128) []complex128 {
	discrete := sys.Dt != 0
	var pts []complex128
	push := func(s complex128) {
		if !cmplx.IsNaN(s) && !cmplx.IsInf(s) && !slices.Contains(pts, s) {
			pts = append(pts, s)
		}
	}
	for _, s := range eigenAxisProbes(roots, discrete) {
		push(s)
	}
	for _, s := range gapProbePoints(roots, discrete) {
		push(s)
	}
	if discrete {
		push(1)
		push(-1)
	} else {
		push(0)
	}
	lo, hi := rootBand(sys, roots)
	for _, s := range descriptorTFLadder(lo, hi, discrete) {
		push(s)
	}
	return pts
}

// tfPoleWindows returns the windows of the roots of tf, the poles of every
// row's denominator and the zeros of every entry's numerator: per root λ of
// a polynomial c of degree d, the disk of radius β/tol about the centroid
// μ of the cluster of m roots about λ that rounding cannot separate, β =
// (Σ_k bound_k·|μ|^k / |c^(m)(μ)/m!|)^(1/m) its bound from coefficient
// bounds bound_k = (d + 1)·ε·‖c‖_∞, the rounding the reduction leaves in c:
// from m = 1 (μ = λ), the next nearest root of c joins while the radius
// recomputed for the merged cluster, with m + 1 about its centroid, still
// covers every member. The disk is capped at the distance from μ to the
// nearest pole of poles outside the cluster, and exists when β ≤ tol·|μ|
// or the cluster is rounding-level (|μ| ≤ β): there a rounding-level move
// of the roots changes the response by more than tol, so a point inside
// refutes nothing. A polynomial whose leading coefficient is within its own
// bound has no determined degree, and its roots get no window: a root
// that bound places anywhere would otherwise take its neighbours into
// a cluster with an unbounded disk.
func tfPoleWindows(tf *TransferFunc, poles []complex128, tol float64) tfWindows {
	var w poleWindows
	add := func(c []float64) {
		c = trimLeadingZeros(c)
		d := len(c) - 1
		if d < 1 {
			return
		}
		norm := 0.0
		for _, v := range c {
			norm = math.Max(norm, math.Abs(v))
		}
		bk := float64(d+1) * eps() * norm
		if bk >= math.Abs(c[0]) {
			return
		}
		r, err := Poly(c).Roots()
		if err != nil {
			return
		}
		radius := func(mu complex128, m int) float64 {
			sum, am := 0.0, cmplx.Abs(mu)
			for k := range d + 1 {
				sum += bk * math.Pow(am, float64(k))
			}
			return math.Pow(sum/cmplx.Abs(taylorCoef(c, mu, m)), 1/float64(m))
		}
		for _, lam := range r {
			members, mu := []complex128{lam}, lam
			beta := radius(mu, 1)
			for len(members) < d {
				next, best := complex(0, 0), math.Inf(1)
				for _, o := range r {
					if dist := cmplx.Abs(o - mu); !slices.Contains(members, o) && dist < best {
						next, best = o, dist
					}
				}
				cand := append(slices.Clone(members), next)
				var sum complex128
				for _, z := range cand {
					sum += z
				}
				nmu := sum / complex(float64(len(cand)), 0)
				nb := radius(nmu, len(cand))
				spread := 0.0
				for _, z := range cand {
					spread = math.Max(spread, cmplx.Abs(z-nmu))
				}
				if !(spread <= nb) {
					break
				}
				members, mu, beta = cand, nmu, nb
			}
			am := cmplx.Abs(mu)
			if !(beta <= tol*am || am <= beta) {
				continue
			}
			lim := math.Inf(1)
			for _, o := range poles {
				if !slices.Contains(members, o) {
					lim = math.Min(lim, cmplx.Abs(mu-o))
				}
			}
			w.centre = append(w.centre, mu)
			w.radius = append(w.radius, math.Min(beta/tol, lim))
		}
	}
	out := tfWindows{m: len(tf.Num[0])}
	for _, den := range tf.Den {
		add(den)
	}
	out.pole, w = w, poleWindows{}
	for i := range tf.Den {
		for _, num := range tf.Num[i] {
			add(num)
			out.zero = append(out.zero, w)
			w = poleWindows{}
		}
	}
	return out
}

// tfWindows are the windows of tfPoleWindows: pole the windows of the
// row denominators' roots, which guard every entry, and zero, per entry
// (row-major i·m + j), the windows of that entry's numerator roots, which
// guard that entry only: a rounding-level zero of one numerator says
// nothing of the response of another.
type tfWindows struct {
	pole poleWindows
	zero []poleWindows
	m    int
}

// contain reports whether s lies in any window, pole or zero.
func (w tfWindows) contain(s complex128) bool {
	if w.pole.contain(s) {
		return true
	}
	for _, z := range w.zero {
		if z.contain(s) {
			return true
		}
	}
	return false
}

// guards reports whether s lies in a window guarding entry (i, j): a pole
// window or a window of that entry's own numerator.
func (w tfWindows) guards(s complex128, i, j int) bool {
	if w.pole.contain(s) {
		return true
	}
	e := i*w.m + j
	return e < len(w.zero) && w.zero[e].contain(s)
}

// descriptorTFPoint is the judgement of tf at one point: verified, refuted,
// or neither: undetermined at η ≥ 1, inside a pole window, or open, an
// entry outside every window that the bounds of pencilBoundedResp neither
// verify nor refute. An open entry is evaluated exactly (exactPencilAt,
// within exactDetMaxOrder) and refutes tf when |tf − G| > tol·max(scale, T) +
// δ_data; otherwise, or past that cost cap, it is conceded: it neither
// counts as verified nor blocks the certificate. The exact evaluation is
// skipped where the bounds already exclude both outcomes: |G − tf| lies in
// |Ĝ − tf| ± δ and T in T̂ ± δ_T, so an entry whose upper |Ĝ − tf| + δ is
// within tol·max(scale, T̂ − δ_T) + δ_data and whose lower |Ĝ − tf| − δ
// exceeds tol·max(scale, T̂ + δ_T) can neither refute nor verify; worst
// is the largest (|Ĝ − tf| − δ)/(tol·max(scale, T̂ + δ_T) + δ_data) over its
// entries that can refute, above 1 exactly when the point refutes tf.
// A point the float bounds skip (a zero pivot or η ≥ 1) goes to the second
// tier (pencilTier2At) when exact evaluation is allowed: it may refute, or
// set blocked where an order above tier2ExactMaxOrder leaves it undecided,
// and is never determined nor verified. So does, refute-only, a determined
// point with an entry left neither verified nor refuted whose |Ĝ − tf| + δ
// exceeds tol·max(scale, T)/2: δ_data scaled by 1/(1 − η) and inflated by
// the error of the float R̂ and L̂ can exceed the change rounding of the
// data can make by orders of magnitude where η nears 1 (a fast mode
// rotated over slow ones), and the tier's δ_data, from R and U accurate to
// double-double or exact, is the contract's resolution.
type descriptorTFPoint struct {
	determined, verified, refuted, open, blocked bool
	worst                                        float64
	refutedEntries                               []int
}

// judgeDescriptorTF judges tf against full, the bounded pencil response of
// sys at pts (see descriptorTFVerified), with win the windows: an entry
// inside a window guarding it (tfWindows.guards: a pole window, or a zero
// window of its own numerator) neither refutes nor triggers exact
// evaluation.
func judgeDescriptorTF(sys *System, tf *TransferFunc, pts []complex128, full pencilBoundedResp, win tfWindows) []descriptorTFPoint {
	return judgeDescriptorTFCached(sys, tf, pts, full, win, nil)
}

// judgeDescriptorTFCached is judgeDescriptorTF taking exact evaluations of
// open points from c (nil: none cached).
func judgeDescriptorTFCached(sys *System, tf *TransferFunc, pts []complex128, full pencilBoundedResp, win tfWindows, c *pencilCache) []descriptorTFPoint {
	return judgeDescriptorCached(sys, newTFRows(tf), pts, full, win, c)
}

// descriptorRows evaluates a model judged against a descriptor's pencil
// response (judgeDescriptorCached): at returns row i of the model at s in
// r with the rounding magnitudes mag, |r̂_j − r_j| ≤ 4ε·mag_j, false where
// the row is not finite at s.
type descriptorRows interface {
	at(i int, s complex128, r []complex128, mag []float64) bool
}

// tfRows evaluates a transfer function from its float64 coefficients as
// returned: numerator and denominator in double-double by Horner's rule
// with a running error bound, the quotient in double-double, and the
// bound carried through (tfRows.bounded); where that bound exceeds 2ε of
// the value, or a quantity leaves the range in which the double-double
// operations are exact, numerator, denominator and quotient at
// exactCertPrec bits, then rounded (bigDen.quo), the coefficients
// converted once per row (big, when set). mag = |r| covers either
// rounding. A row with a non-finite coefficient or value is not finite.
type tfRows struct {
	tf  *TransferFunc
	big *tfBigCoeffs
}

// tfBigCoeffs holds per row the denominator and numerators of a transfer
// function at exactCertPrec bits, converted on first use.
type tfBigCoeffs struct {
	den  [][]*big.Float
	nums [][][]*big.Float
}

// newTFRows is tfRows of tf with the conversion to exactCertPrec bits
// kept across points.
func newTFRows(tf *TransferFunc) tfRows {
	return tfRows{tf: tf, big: &tfBigCoeffs{den: make([][]*big.Float, len(tf.Den)), nums: make([][][]*big.Float, len(tf.Den))}}
}

func (t tfRows) at(i int, s complex128, r []complex128, mag []float64) bool {
	if !t.finiteRow(i) {
		return false
	}
	if dv, de, ok := ddPolyAt(t.tf.Den[i], s); ok {
		for j := range r {
			v, b, fast := tfQuotientDD(t.tf.Num[i][j], dv, de, s)
			if !fast || !(b <= 2*eps()*cmplx.Abs(v)) {
				ok = false
				break
			}
			r[j], mag[j] = v, cmplx.Abs(v)
		}
		if ok {
			return true
		}
	}
	return t.at320(i, s, r, mag)
}

// bounded sets r to row i of the transfer function at s with β bounding
// |r̂_j − r_j|, by tfQuotientDD, or at exactCertPrec bits with β = 4ε|r̂_j|
// where that bound exceeds 2ε of the value; false where the row is not
// finite at s.
func (t tfRows) bounded(i int, s complex128, r []complex128, beta []float64) bool {
	if !t.finiteRow(i) {
		return false
	}
	if dv, de, ok := plainPolyAt(t.tf.Den[i], s); ok && de <= dv.abs()/2 {
		da := cmplx.Abs(complex(dv.re.hi, dv.im.hi))
		for j := range r {
			nv, ne, nok := plainPolyAt(t.tf.Num[i][j], s)
			if !nok {
				ok = false
				break
			}
			v := complex(nv.re.hi, nv.im.hi) / complex(dv.re.hi, dv.im.hi)
			qa := cmplx.Abs(v)
			b := ((ne+qa*(1+eps())*de)/(da-de)*(1+4*eps()) + 8*eps()*qa) * (1 + 4*eps())
			if !isFinite(qa) || !(b <= 1e6*eps()*qa) && !(nv.re.hi == 0 && nv.im.hi == 0 && ne == 0) {
				ok = false
				break
			}
			r[j], beta[j] = v, b
		}
		if ok {
			return true
		}
	}
	if dv, de, ok := ddPolyAt(t.tf.Den[i], s); ok {
		for j := range r {
			v, b, fast := tfQuotientDD(t.tf.Num[i][j], dv, de, s)
			if !fast || !(b <= 2*eps()*cmplx.Abs(v)) {
				ok = false
				break
			}
			r[j], beta[j] = v, b
		}
		if ok {
			return true
		}
	}
	if !t.at320(i, s, r, beta) {
		return false
	}
	for j := range beta {
		beta[j] *= 4 * eps()
	}
	return true
}

func (t tfRows) finiteRow(i int) bool {
	if !finiteAll(t.tf.Den[i]...) {
		return false
	}
	for _, num := range t.tf.Num[i] {
		if !finiteAll(num...) {
			return false
		}
	}
	return true
}

// at320 is at at exactCertPrec bits.
func (t tfRows) at320(i int, s complex128, r []complex128, mag []float64) bool {
	var d bigDen
	var nums [][]*big.Float
	if t.big != nil {
		if t.big.den[i] == nil {
			t.big.den[i] = bigCoeffs(t.tf.Den[i])
			t.big.nums[i] = make([][]*big.Float, len(t.tf.Num[i]))
			for j, num := range t.tf.Num[i] {
				t.big.nums[i][j] = bigCoeffs(num)
			}
		}
		d, nums = newBigDenOf(t.big.den[i], s), t.big.nums[i]
	} else {
		d = newBigDen(t.tf.Den[i], s)
	}
	if d.d2.Sign() == 0 {
		return false
	}
	for j := range r {
		var v complex128
		var ok bool
		if nums != nil {
			v, ok = d.quoOf(nums[j], s)
		} else {
			v, ok = d.quo(t.tf.Num[i][j], s)
		}
		if !ok || !isFinite(real(v)) || !isFinite(imag(v)) {
			return false
		}
		r[j], mag[j] = v, cmplx.Abs(v)
	}
	return true
}

// tfQuotientDD is num(s)/den(s) of descending float64 coefficients in
// double-double, rounded, with b bounding its distance from the exact
// quotient: each Horner step y ← y·s + a adds at most 8u_dd(√2|ŷ||s| +
// |a| + |ŷ'|) to the propagated |s|·e, u_dd = ddOpErr, and the quotient
// errs by (e_N + |q̂|e_D)/(|D̂| − e_D) + 16u_dd|q̂| + ε|q̂|, the last its
// rounding to complex128. fast is false where a value leaves [2⁻⁴⁰⁰,
// 2⁵⁰⁰] (zero aside), where its double-double products could round
// inexactly or overflow, or where e_D ≥ |D̂|/2.
// The denominator comes as its value dv and bound de (ddPolyAt).
func tfQuotientDD(num []float64, dv ddComplex, de float64, s complex128) (v complex128, b float64, fast bool) {
	nv, ne, ok := ddPolyAt(num, s)
	if !ok {
		return 0, 0, false
	}
	da := dv.abs()
	if !(de <= da/2) || da == 0 {
		return 0, 0, false
	}
	if nv.re.hi == 0 && nv.im.hi == 0 && ne == 0 {
		return 0, 0, true
	}
	q := nv.div(dv)
	v = q.complex128()
	qa := cmplx.Abs(v)
	if !isFinite(qa) || qa > 0x1p500 || qa < 0x1p-400 {
		return 0, 0, false
	}
	b = ((ne+qa*(1+eps())*de)/(da-de)*(1+4*eps()) + 16*ddOpErr*qa + eps()*qa) * (1 + 4*eps())
	return v, b, true
}

// plainPolyAt is the value of the descending coefficients c at s by
// Horner's rule in complex128, in the hi words of v, with e bounding its
// error, γ_{6(d+1)} times Σ|c_k||s|^k; false where a value or bound leaves
// [2⁻⁵⁰⁰, 2⁵⁰⁰] (zero aside).
func plainPolyAt(c []float64, s complex128) (v ddComplex, e float64, ok bool) {
	const lo, hi = 0x1p-500, 0x1p500
	as := cmplx.Abs(s)
	var y complex128
	mag := 0.0
	for _, a := range c {
		y = y*s + complex(a, 0)
		mag = mag*as + math.Abs(a)
	}
	ya := cmplx.Abs(y)
	if !(mag <= hi) || ya != 0 && ya < lo || mag != 0 && mag < lo {
		return v, 0, false
	}
	return ddComplex{re: dd{real(y), 0}, im: dd{imag(y), 0}}, gammaN(6*len(c)+6) * mag * (1 + 4*eps()), true
}

// ddPolyAt is the Horner step of tfQuotientDD: the double-double value of the
// descending coefficients c at s and its error bound.
func ddPolyAt(c []float64, s complex128) (v ddComplex, e float64, ok bool) {
	sr, si := real(s), imag(s)
	as := math.Abs(sr) + math.Abs(si)
	const lo, hi = 0x1p-400, 0x1p500
	inRange := func(x float64) bool { x = math.Abs(x); return x == 0 || x >= lo && x <= hi }
	if !inRange(sr) || !inRange(si) {
		return v, 0, false
	}
	for _, a := range c {
		if !inRange(a) {
			return v, 0, false
		}
		ya := v.abs1()
		re := ddMulF(v.re, sr).add(ddMulF(v.im, si).neg()).add(dd{a, 0})
		im := ddMulF(v.re, si).add(ddMulF(v.im, sr))
		v = ddComplex{re, im}
		if !inRange(re.hi) || !inRange(im.hi) {
			return v, 0, false
		}
		e = as*e + 8*ddOpErr*(1.5*ya*as+math.Abs(a)+v.abs1())
		if ya*as != 0 && ya*as < lo {
			return v, 0, false
		}
	}
	return v, e * (1 + 4*eps()), isFinite(e)
}

// zpkRows evaluates a zero-pole-gain model by zpkEvalBounded: mag is its
// error bound over 4ε.
type zpkRows struct{ z *ZPK }

func (zr zpkRows) at(i int, s complex128, r []complex128, mag []float64) bool {
	for j := range r {
		v, b, ok := zpkEvalBounded(zr.z.Zeros[i][j], zr.z.Poles[i][j], zr.z.Gain[i][j], s)
		if !ok {
			return false
		}
		r[j], mag[j] = v, b/(4*eps())
	}
	return true
}

// judgeDescriptorCached is judgeDescriptorTFCached for any model rows
// evaluate, with the bound 4ε·|tf| replaced by 4ε·mag. A row rows cannot
// evaluate finitely, a row whose scale is not finite, or an entry with a
// NaN or ±Inf quantity of the test keeps the point from verifying and
// refutes nothing itself; the finite entries are judged as ever, so their
// refutations stand whatever the order of the rows.
func judgeDescriptorCached(sys *System, rows descriptorRows, pts []complex128, full pencilBoundedResp, win tfWindows, c *pencilCache) []descriptorTFPoint {
	return judgeDescriptorPoints(sys, rows, pts, full, win, c, true)
}

// judgeDescriptorPoints is judgeDescriptorCached, evaluating open entries
// exactly, and the points the float bounds skip by the second tier, only
// when exact is set; otherwise they are conceded.
func judgeDescriptorPoints(sys *System, rows descriptorRows, pts []complex128, full pencilBoundedResp, win tfWindows, c *pencilCache, exact bool) []descriptorTFPoint {
	_, m, p := sys.Dims()
	tol := math.Sqrt(eps())
	pm := p * m
	out := make([]descriptorTFPoint, len(pts))
	r := make([]complex128, m)
	mag := make([]float64, m)
	for k, s := range pts {
		if !full.ok[k] || !(full.eta[k] < 1) {
			if exact {
				out[k] = judgeTier2(rows, s, c.tier2(sys, s), win, p, m, r, mag)
			}
			continue
		}
		jp := descriptorTFPoint{determined: true, verified: true}
		var ur, ui [][]*big.Rat
		tried := !exact
		second := false
		for i := range p {
			if !rows.at(i, s, r, mag) {
				jp.verified = false
				continue
			}
			scale := 0.0
			for j := range m {
				g := full.g[k*pm+i*m+j] + complex(sys.D.At(i, j), 0)
				scale = math.Max(scale, math.Max(cmplx.Abs(r[j]), cmplx.Abs(g)))
			}
			if !isFinite(scale) {
				jp.verified = false
				continue
			}
			for j := range m {
				e := k*pm + i*m + j
				d := math.Abs(sys.D.At(i, j))
				g := full.g[e] + complex(sys.D.At(i, j), 0)
				diff := cmplx.Abs(g - r[j])
				delta := full.comp[e] + eps()*(cmplx.Abs(g)+d) + 4*eps()*mag[j]
				T, dT := full.terms[e], full.dTer[e]
				ver := diff+delta <= tol*math.Max(scale, T-dT)
				thr := tol*math.Max(scale, T+dT) + full.data[e]
				ref := dT < T && diff-delta > thr
				in := win.guards(s, i, j)
				lo, hi := math.Max(0, diff-delta), diff+delta
				canRef := hi > tol*math.Max(scale, math.Max(0, T-dT))+full.data[e]
				canVer := lo <= tol*math.Max(scale, T+dT)
				if !finiteAll(diff, delta, T, dT, thr) {
					jp.verified = false
					continue
				}
				if !ver && !ref && !in && (canRef || canVer || !tfPruneExact) {
					if !tried {
						tried = true
						if n, _, _ := sys.Dims(); n <= exactDetMaxOrder {
							ur, ui = c.exactAt(sys, s)
						}
					}
					if ur != nil {
						g, T = exactEntry(sys, ur, ui, i, j)
						diff = cmplx.Abs(g - r[j])
						delta = 4 * eps() * (cmplx.Abs(g) + mag[j] + T)
						if !finiteAll(diff, delta, T) {
							jp.verified = false
							continue
						}
						ver = diff+delta <= tol*math.Max(scale, T)
						thr = tol*math.Max(scale, T) + full.data[e]
						ref = diff-delta > thr
					}
					jp.open = jp.open || !ver && !ref
				}
				if exact && !ver && !ref && !in {
					Tlo := T
					if ur == nil {
						Tlo = math.Max(0, T-dT)
					}
					second = second || diff+delta > tol*math.Max(scale, Tlo)/2
				}
				if !ver {
					jp.verified = false
				}
				if !in && (dT < T || ur != nil) {
					jp.refuted = jp.refuted || ref
					if ref {
						jp.refutedEntries = append(jp.refutedEntries, i*m+j)
					}
					jp.worst = math.Max(jp.worst, (diff-delta)/thr)
				}
			}
		}
		if second && !jp.refuted {
			if t2 := judgeTier2(rows, s, c.tier2(sys, s), win, p, m, r, mag); t2.refuted {
				jp.verified, jp.refuted, jp.refutedEntries, jp.worst = false, true, t2.refutedEntries, t2.worst
			}
		}
		out[k] = jp
	}
	return out
}

// descriptorTFVerified reports whether tf, the transfer function
// TransferFunction returns for the descriptor sys (no internal delays), is
// verified against the stored model. The contract, per entry at every axis
// point where GEPP on sE − A determines the response (pencilDeterminacy
// η < 1), is |G − tf| ≤ tol·max(scale, T), tol = √ε, G = C(sE − A)⁻¹B + D,
// scale the largest |G|, |tf| of the row and T = Σ_l |C_il||U_lj| + |D_ij|
// the entry's terms, U = (sE − A)⁻¹B, as zpkRowCheck.check states it for an
// explicit model. Ĝ and its bound δ_G come from pencilBoundedResp, and tf
// from its float64 coefficients as returned, numerator, denominator and
// quotient at exactCertPrec bits, then rounded (bigDen.quo), δ_tf =
// 4ε·|tf| covering that rounding. An entry verifies when |Ĝ − tf| + δ ≤
// tol·max(scale, T̂ − δ_T), δ = δ_G + ε(|Ĝ| + |D|) + δ_tf, and refutes tf
// when |Ĝ − tf| − δ > tol·max(scale, T̂ + δ_T) + δ_data outside the
// windows guarding it (tfPoleWindows: the row denominators' for every
// entry, its own numerator's zeros for that entry alone), δ_data the data bound, the resolution of the
// stored model; with δ_T ≥ T̂ it only verifies against scale, and a point
// with η ≥ 1 is never counted. A point verifies when all its entries do.
// tf is verified when no point refutes it and the verified points,
// conjugate-weighted (probeWeight), give at least n + nf + polyDeg + 1
// interpolation conditions, n the order of sys, nf the largest row
// denominator degree of tf and polyDeg its polynomial degree: G − tf has a
// numerator of degree at most n + nf + polyDeg, so agreement there fixes
// it in exact arithmetic but bounds it nowhere between the points. The
// points are descriptorTFProbes of tf's roots, its poles and the zeros of
// every entry; for a continuous model the ladder then continues upward
// to dominatedFrequency, a point at a time, skipping undetermined points
// (η ≥ 1 or a zero pivot), and
// the point at ∞ is judged (descriptorTFInfinityRefutes), refuting but
// never counted; while short of the count, up to three rounds of
// zpkFillProbes add ⌈k/2⌉·2^r new points over [lo/10, 10·hi] of the roots,
// k the shortfall, points already judged skipped. Fixed fill rounds of
// 4·2^r points (r = 0, 1, 2) are judged whatever the count, and the ladder
// continues below 10⁻³·lo, a point at a time, down to belowLadderFloor,
// skipping undetermined points: there the response tends to its static
// value, which the stored data determine. Once the count is met, the
// stretches next to determined but unverified points are bisected: the
// geometric midpoint of every adjacent pair of axis points of which one
// is unverified (gapMidpoints), then, for at most two more rounds (three
// in all, as many as the fixed fill rounds), the midpoints of the two
// halves about each midpoint that is unverified with a larger worst
// than both its ends, a bump between them. These points refute from the
// bounds alone, without exact evaluation, and are never counted. The schedule stays sampled: a narrower excursion
// between points is not judged. The census of these models judges
// descriptorTFPoints.
func descriptorTFVerified(sys *System, tf *TransferFunc) bool {
	return descriptorTFVerifiedCached(sys, tf, nil)
}

// descriptorTFVerifiedCached is descriptorTFVerified with c's per-point
// work (pencilCache).
func descriptorTFVerifiedCached(sys *System, tf *TransferFunc, c *pencilCache) bool {
	if !tfVerdictMemo {
		v, _ := descriptorTFJudgeCached(sys, tf, c)
		return v
	}
	key := tfVerdictKey(sys, tf)
	tfVerdicts.Lock()
	v, ok := tfVerdicts.m[key]
	tfVerdicts.Unlock()
	if ok {
		return v
	}
	v, _ = descriptorTFJudgeCached(sys, tf, c)
	tfVerdicts.Lock()
	if tfVerdicts.m == nil || len(tfVerdicts.m) >= tfVerdictMemoSize {
		tfVerdicts.m = make(map[string]bool)
	}
	tfVerdicts.m[key] = v
	tfVerdicts.Unlock()
	return v
}

// tfVerdicts memoizes descriptorTFVerified per model and transfer function,
// so TransferFunction, IsProper and Step, which judge the same reduction,
// share one verdict. The key holds every stored entry and coefficient
// bit for bit, and the verdict is a deterministic function of them, so a
// memoized verdict is the one a fresh judgement gives. tfVerdictMemoSize
// bounds the entries; the map is dropped when full. tfVerdictMemo is a
// test seam.
var (
	tfVerdicts struct {
		sync.Mutex
		m map[string]bool
	}
	tfVerdictMemo = true
	// tfPruneExact is a test seam: false forces the exact evaluation of
	// every open entry.
	tfPruneExact = true
)

const tfVerdictMemoSize = 1024

// tfVerdictKey encodes sys's A, B, C, D, E and Dt and tf's coefficients.
func tfVerdictKey(sys *System, tf *TransferFunc) string {
	return tfVerdictKeyOf(sys, tf, false)
}

// tfVerdictKeyOf is tfVerdictKey, with identity encoding E as the identity
// of an explicit sys under its own marker.
func tfVerdictKeyOf(sys *System, tf *TransferFunc, identity bool) string {
	var b []byte
	put := func(v float64) { b = binary.LittleEndian.AppendUint64(b, math.Float64bits(v)) }
	putDense := func(a *mat.Dense) {
		if a == nil {
			put(-1)
			return
		}
		r, c := a.Dims()
		put(float64(r))
		put(float64(c))
		for i := range r {
			for j := range c {
				put(a.At(i, j))
			}
		}
	}
	for _, a := range []*mat.Dense{sys.A, sys.B, sys.C, sys.D} {
		putDense(a)
	}
	if identity {
		put(-2)
	} else {
		putDense(sys.E)
	}
	put(sys.Dt)
	for i, den := range tf.Den {
		put(float64(len(den)))
		for _, v := range den {
			put(v)
		}
		for _, num := range tf.Num[i] {
			put(float64(len(num)))
			for _, v := range num {
				put(v)
			}
		}
	}
	return string(b)
}

// descriptorTFVerify is descriptorTFVerified without the memo.
func descriptorTFVerify(sys *System, tf *TransferFunc) bool {
	v, _ := descriptorTFJudge(sys, tf)
	return v
}

// descriptorTFJudge is descriptorTFVerify also returning, when a point
// refutes tf, the entries (row-major i·m + j) refuted there; none when tf
// is only short of verified points or the point at ∞ refutes it.
func descriptorTFJudge(sys *System, tf *TransferFunc) (bool, []int) {
	return descriptorTFJudgeCached(sys, tf, nil)
}

// descriptorTFJudgeCached is descriptorTFJudge with the per-point work on
// sys, which does not depend on tf, taken from c (nil: none cached).
func descriptorTFJudgeCached(sys *System, tf *TransferFunc, c *pencilCache) (bool, []int) {
	v, ref, _ := descriptorTFJudgeWhy(sys, tf, c)
	return v, ref
}

// descriptorTFJudgeWhy is descriptorTFJudgeCached also saying why tf is
// not verified: the refuting point and its worst ratio, the point at ∞,
// or the verified count short of the need. It is a diagnostic only.
func descriptorTFJudgeWhy(sys *System, tf *TransferFunc, c *pencilCache) (bool, []int, string) {
	return descriptorJudgeWhy(sys, tf, newTFRows(tf), c)
}

// descriptorJudgeWhy is descriptorTFJudgeWhy judging the model rows
// evaluates, with tf's roots, orders, windows and verdict at ∞: rows is tf
// itself or a form with tf's roots and orders.
func descriptorJudgeWhy(sys *System, tf *TransferFunc, rows descriptorRows, c *pencilCache) (bool, []int, string) {
	return descriptorScheduleWhy(sys, tf, pencilPointJudge(sys, tf, rows, c), func() bool {
		return descriptorTFInfinityRefutesCached(sys, tf, c)
	})
}

// pointJudge judges a model at pts: a point where the stored data do not
// determine the response (η ≥ 1, a zero pivot) neither verifies nor
// refutes. exact allows the exact evaluation of open entries
// (judgeDescriptorPoints).
type pointJudge func(pts []complex128, exact bool) []descriptorTFPoint

// pencilPointJudge returns, for tf's row poles, the pointJudge of
// judgeDescriptorCached against the bounded pencil response of sys, the
// windows of tf (tfPoleWindows) formed on first use.
func pencilPointJudge(sys *System, tf *TransferFunc, rows descriptorRows, c *pencilCache) func(poles []complex128) pointJudge {
	return func(poles []complex128) pointJudge {
		var win *tfWindows
		return func(pts []complex128, exact bool) []descriptorTFPoint {
			if win == nil {
				w := tfPoleWindows(tf, poles, math.Sqrt(eps()))
				win = &w
			}
			return judgeDescriptorPoints(sys, rows, pts, c.response(sys, pts), *win, c, exact)
		}
	}
}

// descriptorScheduleWhy is descriptorJudgeWhy with the points judged by
// the judge mk returns for tf's row poles and the point at ∞ by
// infRefutes (continuous models only).
func descriptorScheduleWhy(sys *System, tf *TransferFunc, mk func(poles []complex128) pointJudge, infRefutes func() bool) (bool, []int, string) {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 {
		return true, nil, ""
	}
	roots, poles, nf, polyDeg, ok := tfShape(tf)
	if !ok {
		return false, nil, "roots failed"
	}
	judge := mk(poles)
	need := n + nf + polyDeg + 1
	seen := make(map[complex128]bool, 128)
	unverified := make(map[complex128]float64)
	var refuted []int
	why := ""
	verified := 0
	var blocked []complex128
	judgeNew := func(cand []complex128, exact bool) bool {
		var pts []complex128
		for _, s := range cand {
			if !seen[s] {
				seen[s] = true
				pts = append(pts, s)
			}
		}
		if len(pts) == 0 {
			return true
		}
		for k, jp := range judge(pts, exact) {
			if jp.refuted {
				refuted = jp.refutedEntries
				why = fmt.Sprintf("refuted at %.4g (%.3g× the threshold), entries %v", pts[k], jp.worst, jp.refutedEntries)
				return false
			}
			if jp.blocked {
				blocked = append(blocked, pts[k])
			}
			if jp.verified {
				verified += probeWeight(pts[k])
			} else if jp.determined {
				unverified[pts[k]] = jp.worst
			}
		}
		return true
	}
	if !judgeNew(descriptorTFProbes(sys, roots), true) {
		return false, refuted, why
	}
	if sys.Dt == 0 {
		_, hi := rootBand(sys, roots)
		sdom := dominatedFrequency(sys)
		for k := math.Ceil(2*math.Log10(1e3*hi)) + 1; ; k++ {
			w := math.Pow(10, k/2)
			if !(w <= sdom) {
				break
			}
			if !judgeNew([]complex128{complex(0, w)}, true) {
				return false, refuted, why
			}
		}
	}
	if sys.Dt == 0 && infRefutes() {
		return false, nil, "refuted at ∞"
	}
	for r := range 3 {
		if !judgeNew(zpkFillProbes(roots, nil, sys.Dt != 0, 4<<r), true) {
			return false, refuted, why
		}
	}
	for r := 0; r < 3 && verified < need; r++ {
		if !judgeNew(zpkFillProbes(roots, nil, sys.Dt != 0, (need-verified+1)/2<<r), true) {
			return false, refuted, why
		}
	}
	lo, _ := rootBand(sys, roots)
	discrete := sys.Dt != 0
	floor := belowLadderFloor(sys)
	for k := math.Floor(2*math.Log10(1e-3*lo)) - 1; ; k-- {
		w := math.Pow(10, k/2)
		if !(w > floor) {
			break
		}
		if !judgeNew([]complex128{axisPoint(discrete, w)}, true) {
			return false, refuted, why
		}
	}
	if verified < need {
		return false, nil, fmt.Sprintf("short: %d verified of %d needed", verified, need)
	}
	open := make(map[complex128]bool, len(unverified))
	for s := range unverified {
		open[s] = true
	}
	for range 3 {
		mids, ends := gapMidpoints(seen, open, discrete)
		if len(mids) == 0 {
			break
		}
		if !judgeNew(mids, false) {
			return false, refuted, why
		}
		open = make(map[complex128]bool)
		for k, s := range mids {
			if unverified[s] > max(unverified[ends[k][0]], unverified[ends[k][1]]) {
				open[s] = true
			}
		}
	}
	if len(blocked) > 0 {
		return false, nil, fmt.Sprintf("blocked at %.4g: undecided above order %d", blocked, tier2ExactMaxOrder)
	}
	return true, nil, ""
}

// axisFrequency is w of the axis point s (axisPoint): Im s for a
// continuous model, false off the imaginary axis, and arg s for a
// discrete one, whose judged points all lie on the unit circle; false at
// w ≤ 0.
func axisFrequency(s complex128, discrete bool) (float64, bool) {
	if discrete {
		w := cmplx.Phase(s)
		return w, w > 0
	}
	return imag(s), real(s) == 0 && imag(s) > 0
}

// gapMidpoints returns the geometric midpoints in w of the adjacent pairs
// of seen axis points (axisFrequency) of which at least one is open, with
// each midpoint's pair.
func gapMidpoints(seen, open map[complex128]bool, discrete bool) (mids []complex128, ends [][2]complex128) {
	type pw struct {
		s complex128
		w float64
	}
	var axis []pw
	for s := range seen {
		if w, ok := axisFrequency(s, discrete); ok {
			axis = append(axis, pw{s, w})
		}
	}
	slices.SortFunc(axis, func(a, b pw) int { return cmp.Compare(a.w, b.w) })
	for k := 1; k < len(axis); k++ {
		a, b := axis[k-1], axis[k]
		if !open[a.s] && !open[b.s] {
			continue
		}
		if w := math.Sqrt(a.w) * math.Sqrt(b.w); w > a.w && w < b.w {
			mids = append(mids, axisPoint(discrete, w))
			ends = append(ends, [2]complex128{a.s, b.s})
		}
	}
	return mids, ends
}

// descriptorTFPoints returns the points descriptorTFVerified judges for a
// transfer function with roots: descriptorTFProbes, the upward ladder to
// dominatedFrequency (continuous), the fixed fill rounds of
// zpkFillProbes(roots, 4·2^r), r = 0, 1, 2, and the downward ladder to
// belowLadderFloor; not the shortfall fills, ∞ nor the midpoints of
// stretches next to unverified points.
func descriptorTFPoints(sys *System, roots []complex128) []complex128 {
	pts := descriptorTFProbes(sys, roots)
	push := func(s complex128) {
		if !slices.Contains(pts, s) {
			pts = append(pts, s)
		}
	}
	discrete := sys.Dt != 0
	if !discrete {
		_, hi := rootBand(sys, roots)
		sdom := dominatedFrequency(sys)
		for k := math.Ceil(2*math.Log10(1e3*hi)) + 1; math.Pow(10, k/2) <= sdom; k++ {
			push(complex(0, math.Pow(10, k/2)))
		}
	}
	for r := range 3 {
		for _, s := range zpkFillProbes(roots, nil, discrete, 4<<r) {
			push(s)
		}
	}
	lo, _ := rootBand(sys, roots)
	floor := belowLadderFloor(sys)
	for k := math.Floor(2*math.Log10(1e-3*lo)) - 1; math.Pow(10, k/2) > floor; k-- {
		push(axisPoint(discrete, math.Pow(10, k/2)))
	}
	return pts
}

// pencilCache holds, for one model, the work of descriptorTFJudge that
// does not depend on the transfer function judged: the bounded pencil
// response per point (newPencilBoundedResponse computes each point on its
// own, so a cached point is the one a fresh call gives bit for bit), the
// exact U at open points (exactPencilAt) and the swapped pencil's response
// at t = 0 for the point at ∞. A nil cache computes everything afresh.
type pencilCache struct {
	pts   map[complex128]pencilPoint
	exact map[complex128][2][][]*big.Rat
	inf   *pencilBoundedResp
	t2    map[complex128]tier2Point
	t2d   *tier2Data
}

type pencilPoint struct {
	g                       []complex128
	comp, data, terms, dTer []float64
	eta                     float64
	ok                      bool
}

func newPencilCache() *pencilCache {
	return &pencilCache{pts: make(map[complex128]pencilPoint), exact: make(map[complex128][2][][]*big.Rat)}
}

// response is newPencilBoundedResponse(sys, pts) with cached points.
func (c *pencilCache) response(sys *System, pts []complex128) pencilBoundedResp {
	if c == nil {
		return newPencilBoundedResponse(sys, pts)
	}
	var miss []complex128
	for _, s := range pts {
		if _, ok := c.pts[s]; !ok && !slices.Contains(miss, s) {
			miss = append(miss, s)
		}
	}
	if len(miss) > 0 {
		r := newPencilBoundedResponse(sys, miss)
		pm := r.p * r.m
		for k, s := range miss {
			o := k * pm
			c.pts[s] = pencilPoint{g: r.g[o : o+pm], comp: r.comp[o : o+pm], data: r.data[o : o+pm],
				terms: r.terms[o : o+pm], dTer: r.dTer[o : o+pm], eta: r.eta[k], ok: r.ok[k]}
		}
	}
	_, m, p := sys.Dims()
	pm := p * m
	np := len(pts)
	out := pencilBoundedResp{p: p, m: m, g: make([]complex128, np*pm), comp: make([]float64, np*pm),
		data: make([]float64, np*pm), terms: make([]float64, np*pm), dTer: make([]float64, np*pm),
		eta: make([]float64, np), ok: make([]bool, np)}
	for k, s := range pts {
		q := c.pts[s]
		o := k * pm
		copy(out.g[o:o+pm], q.g)
		copy(out.comp[o:o+pm], q.comp)
		copy(out.data[o:o+pm], q.data)
		copy(out.terms[o:o+pm], q.terms)
		copy(out.dTer[o:o+pm], q.dTer)
		out.eta[k], out.ok[k] = q.eta, q.ok
	}
	return out
}

// exactAt is exactPencilAt(sys, s), cached.
func (c *pencilCache) exactAt(sys *System, s complex128) (ur, ui [][]*big.Rat) {
	if c == nil {
		return exactPencilAt(sys, s)
	}
	if e, ok := c.exact[s]; ok {
		return e[0], e[1]
	}
	ur, ui = exactPencilAt(sys, s)
	c.exact[s] = [2][][]*big.Rat{ur, ui}
	return ur, ui
}

// tier2 is pencilTier2At(sys, s), cached.
func (c *pencilCache) tier2(sys *System, s complex128) tier2Point {
	if c == nil {
		return pencilTier2At(sys, newTier2Data(sys), s)
	}
	if pt, ok := c.t2[s]; ok {
		return pt
	}
	if c.t2d == nil {
		c.t2d = newTier2Data(sys)
	}
	if c.t2 == nil {
		c.t2 = make(map[complex128]tier2Point)
	}
	pt := pencilTier2At(sys, c.t2d, s)
	c.t2[s] = pt
	return pt
}

// infinity is the response of the swapped pencil tA − E of sys (D = 0) at
// t = 0, cached.
func (c *pencilCache) infinity(sys *System) pencilBoundedResp {
	if c != nil && c.inf != nil {
		return *c.inf
	}
	_, m, p := sys.Dims()
	sw := sys.Copy()
	sw.A, sw.E = mat.DenseCopyOf(sys.E), mat.DenseCopyOf(sys.A)
	sw.D = mat.NewDense(p, m, nil)
	full := newPencilBoundedResponse(sw, []complex128{0})
	if c != nil {
		c.inf = &full
	}
	return full
}

// belowLadderFloor is the frequency under which the continuation of the
// ladder below the roots of descriptorTFVerified stops: the largest w at
// which some row l of the pencil still tells s = jw from s = 0 to the data,
// w·Σ_j|E_lj| > ε·Σ_j|A_lj| (for a discrete model z = e^{jw} from z = 1,
// w·Σ_j|E_lj| > ε·Σ_j|E_lj − A_lj|), and at least the least positive
// normal number: below it the static probe covers the band.
func belowLadderFloor(sys *System) float64 {
	n, _, _ := sys.Dims()
	floor := 0.0
	for l := range n {
		var se, sa float64
		for j := range n {
			e, a := sys.E.At(l, j), sys.A.At(l, j)
			se += math.Abs(e)
			if sys.Dt != 0 {
				sa += math.Abs(e - a)
			} else {
				sa += math.Abs(a)
			}
		}
		if se > 0 {
			floor = math.Max(floor, eps()*sa/se)
		}
	}
	return math.Max(floor, 0x1p-1022)
}

// exactPencilAt solves (sE − A)U = B over the exact stored rationals.
// A singular pencil at s gives nil.
func exactPencilAt(sys *System, s complex128) (ur, ui [][]*big.Rat) {
	return solveExactPencil(sys, s, nil)
}

// solveExactPencil optionally fills inv with the rounded inverse. Solve
// [B I] together, keeping the inverse columns over the common determinant
// until rounding. Only the columns of U need reduced fractions.
func solveExactPencil(sys *System, s complex128, inv []complex128) (ur, ui [][]*big.Rat) {
	return solveExactPencilPoint(sys, pointAt(s), inv)
}

// The discrete point is −p/q exactly. Form (pE + qA)U = −qB
// so no rounding of the point can turn a tiny response into zero.
func solveExactPencilPoint(sys *System, pt frequencyPoint, inv []complex128) (ur, ui [][]*big.Rat) {
	s := pt.p
	if !finiteComplex(s) || !finiteComplex(pt.q) || pt.q == 0 {
		return nil, nil
	}
	n, m, _ := sys.Dims()
	if n == 0 {
		return [][]*big.Rat{}, [][]*big.Rat{}
	}
	N, rhs := n, m
	if imag(s) != 0 || imag(pt.q) != 0 {
		N += n
	}
	if inv != nil {
		rhs += n
	}
	w := N + rhs
	ss := floatScale([]float64{real(s), imag(s)})
	qs := 0
	var qr, qi *big.Int
	if !pt.isPlain() {
		qs = floatScale([]float64{real(pt.q), imag(pt.q)})
		qr, qi = scaledInt(-real(pt.q), qs), scaledInt(-imag(pt.q), qs)
	}
	shift := max(ss, qs)
	for i := range n {
		shift = max(shift, ss+floatScale(sys.E.RawRowView(i)))
		shift = max(shift, qs+floatScale(sys.A.RawRowView(i)))
		if m != 0 {
			shift = max(shift, qs+floatScale(sys.B.RawRowView(i)))
		}
	}
	sr, si := scaledInt(real(s), ss), scaledInt(imag(s), ss)
	a := make([]*big.Int, N*w)
	slab := make([]big.Int, N*(w+rhs))
	for i := range a {
		a[i] = &slab[i]
	}
	var tmp big.Int
	put := func(row, col int, b *big.Int) {
		if qr != nil {
			if N != n {
				a[(row+n)*w+col].Mul(qi, b)
			}
			b.Mul(b, qr)
		}
		a[row*w+col] = b
	}
	for i := range n {
		ar, er := sys.A.RawRowView(i), sys.E.RawRowView(i)
		for j := range n {
			re := a[i*w+j]
			e := scaledInt(er[j], shift-ss)
			re.Mul(sr, e)
			v := scaledInt(ar[j], shift-qs)
			if qr == nil {
				re.Sub(re, v)
			} else {
				re.Sub(re, tmp.Mul(qr, v))
			}
			if N != n {
				im := a[(n+i)*w+j]
				im.Mul(si, e)
				if qi != nil {
					im.Sub(im, tmp.Mul(qi, v))
				}
				a[i*w+n+j].Neg(im)
				a[(n+i)*w+n+j].Set(re)
			}
		}
		if m != 0 {
			for j, b := range sys.B.RawRowView(i) {
				put(i, N+j, scaledInt(b, shift-qs))
			}
		}
		if inv != nil {
			unit := a[i*w+N+m+i]
			put(i, N+m+i, unit.SetBit(unit, shift-qs, 1))
		}
	}
	y := make([]*big.Int, N*rhs)
	for i := range y {
		y[i] = &slab[N*w+i]
	}
	det, ok := bareissSolve(a, y, N, rhs, new(big.Int))
	if !ok {
		return nil, nil
	}
	ur, ui = make([][]*big.Rat, n), make([][]*big.Rat, n)
	for i := range n {
		ur[i], ui[i] = make([]*big.Rat, m), make([]*big.Rat, m)
		for j := range m {
			ur[i][j] = new(big.Rat).SetFrac(y[i*rhs+j], det)
			ui[i][j] = new(big.Rat)
			if N != n {
				ui[i][j].SetFrac(y[(i+n)*rhs+j], det)
			}
		}
		if inv != nil {
			for j := range n {
				re := dyadicQuoFloat64(y[i*rhs+m+j], det, 0, 0)
				im := 0.0
				if N != n {
					im = dyadicQuoFloat64(y[(i+n)*rhs+m+j], det, 0, 0)
				}
				inv[i*n+j] = complex(re, im)
			}
		}
	}
	return ur, ui
}

// exactEntry returns G_ij = Σ_l C_il·U_lj + D_ij from the exact U of
// exactPencilAt, rounded, and its terms T = Σ_l |C_il||U_lj| + |D_ij|,
// summed at exactCertPrec bits so that a |U_lj| beyond float64's range
// against a C_il that brings it back still counts, then rounded.
func exactEntry(sys *System, ur, ui [][]*big.Rat, i, j int) (complex128, float64) {
	if len(ur) == 0 {
		return complex(sys.D.At(i, j), 0), math.Abs(sys.D.At(i, j))
	}
	gr, gi := exactOutputEntry(sys, ur, ui, i, j)
	nw := func() *big.Float { return new(big.Float).SetPrec(exactCertPrec) }
	T := nw().SetFloat64(math.Abs(sys.D.At(i, j)))
	for l, cl := range sys.C.RawRowView(i) {
		if cl == 0 {
			continue
		}
		a, b := nw().SetRat(ur[l][j]), nw().SetRat(ui[l][j])
		u := nw().Add(nw().Mul(a, a), nw().Mul(b, b))
		T.Add(T, u.Sqrt(u).Mul(u, nw().SetFloat64(math.Abs(cl))))
	}
	a, _ := gr.Float64()
	b, _ := gi.Float64()
	tv, _ := T.Float64()
	return complex(a, b), tv
}

func exactOutputEntry(sys *System, ur, ui [][]*big.Rat, i, j int) (re, im big.Rat) {
	var c, t big.Rat
	re.SetFloat64(sys.D.At(i, j))
	for k, w := range sys.C.RawRowView(i) {
		if w == 0 {
			continue
		}
		c.SetFloat64(w)
		re.Add(&re, t.Mul(&c, ur[k][j]))
		im.Add(&im, t.Mul(&c, ui[k][j]))
	}
	return re, im
}

// taylorCoef returns c^(m)(λ)/m! for the descending coefficients c.
func taylorCoef(c []float64, lam complex128, m int) complex128 {
	d := len(c) - 1
	var v complex128
	for k := m; k <= d; k++ {
		binom := 1.0
		for i := range m {
			binom = binom * float64(k-i) / float64(i+1)
		}
		v += complex(binom*c[d-k], 0) * cmplx.Pow(lam, complex(float64(k-m), 0))
	}
	return v
}

// dominatedFrequency is s_dom = max_l Σ_j|A_lj| / (ε·Σ_j|E_lj|) over the
// rows of the pencil with E nonzero: above it sE − A rounds to sE row by
// row, and the point at ∞ (descriptorTFInfinityRefutes) judges what is
// left of the band.
func dominatedFrequency(sys *System) float64 {
	n, _, _ := sys.Dims()
	sdom := 0.0
	for l := range n {
		var se, sa float64
		for j := range n {
			se += math.Abs(sys.E.At(l, j))
			sa += math.Abs(sys.A.At(l, j))
		}
		if se > 0 {
			sdom = math.Max(sdom, sa/(eps()*se))
		}
	}
	if sdom == 0 || math.IsInf(sdom, 0) {
		return math.MaxFloat64
	}
	return sdom
}

// descriptorTFInfinityRefutes judges tf of the continuous descriptor sys at
// s = ∞ through the swapped pencil tA − E at t = 0. Its determinacy η_∞
// (pencilDeterminacy of GEPP on −E) at or above 1 concedes ∞ (false).
// Otherwise E is robustly invertible, every model within terms of the data
// is proper with G(∞) = D, and an entry refutes tf when tf has an s-term
// (polyDeg ≥ 1) or |t₀ − D| > √ε·max(|t₀|, |D|) + ε|D|/(1 − η_∞), t₀ = tf(∞)
// in exact rationals. When D = 0 = t₀ the Markov parameters decide: g_k =
// C(E⁻¹A)^(k−1)E⁻¹B exactly, t_k the s^(−k) coefficient of tf exactly, T_k
// = Σ_l |C_il||(E⁻¹A)^(k−1)E⁻¹B|_lj, and δ_1 the data bound of the swapped
// pencil's response at t = 0 (pencilBoundedResp, D = 0); order k refutes when |t_k − g_k| > √ε·max(|t_k|,
// |g_k|, T_k) + δ_k, and the next order is judged while t_k, g_k and T_k
// are all 0, up to n orders. δ_k above order 1 is markovBounds.bound over
// (1 − η_∞)^k.
func descriptorTFInfinityRefutes(sys *System, tf *TransferFunc) bool {
	return descriptorTFInfinityRefutesCached(sys, tf, nil)
}

// descriptorTFInfinityRefutesCached is descriptorTFInfinityRefutes with the
// swapped pencil's response at t = 0 taken from c (nil: none cached).
func descriptorTFInfinityRefutesCached(sys *System, tf *TransferFunc, c *pencilCache) bool {
	n, m, p := sys.Dims()
	if n == 0 || n > exactDetMaxOrder {
		return false
	}
	full := c.infinity(sys)
	if !full.ok[0] || !(full.eta[0] < 1) {
		return false
	}
	eta := full.eta[0]
	tol := math.Sqrt(eps())
	if tfPolyDegree(tf) >= 1 {
		return true
	}
	U := make([][][]*big.Rat, 0, n)
	var mb *markovBounds
	for i := range p {
		ser := tfInfinitySeries(tf.Num[i], tf.Den[i], n+1)
		for j := range m {
			t0, _ := ser[j][0].Float64()
			d := sys.D.At(i, j)
			if math.Abs(t0-d) > tol*math.Max(math.Abs(t0), math.Abs(d))+eps()*math.Abs(d)/(1-eta) {
				return true
			}
			if d != 0 || ser[j][0].Sign() != 0 {
				continue
			}
			for k := 1; k <= n; k++ {
				for len(U) < k {
					prev := (*[][]*big.Rat)(nil)
					if len(U) > 0 {
						prev = &U[len(U)-1]
					}
					next, ok := markovSolve(sys, prev)
					if !ok {
						return false
					}
					U = append(U, next)
				}
				g, T := new(big.Rat), 0.0
				var tmp big.Rat
				for l := range n {
					c := new(big.Rat).SetFloat64(sys.C.At(i, l))
					g.Add(g, tmp.Mul(c, U[k-1][l][j]))
					v, _ := U[k-1][l][j].Float64()
					T += math.Abs(sys.C.At(i, l)) * math.Abs(v)
				}
				tk, _ := ser[j][k].Float64()
				gk, _ := g.Float64()
				delta := full.data[i*m+j]
				if k > 1 {
					if mb == nil {
						var mok bool
						if mb, mok = newMarkovBounds(sys); !mok {
							return false
						}
					}
					delta = mb.bound(k, i, j) / math.Pow(1-eta, float64(k))
				}
				if math.Abs(tk-gk) > tol*math.Max(math.Max(math.Abs(tk), math.Abs(gk)), T)+delta {
					return true
				}
				if tk != 0 || gk != 0 || T != 0 {
					break
				}
			}
		}
	}
	return false
}

// tfPolyDegree is the most by which an entry's numerator degree exceeds
// its row denominator's.
func tfPolyDegree(tf *TransferFunc) int {
	pd := 0
	for i, den := range tf.Den {
		d := len(trimLeadingZeros(den)) - 1
		for _, num := range tf.Num[i] {
			pd = max(pd, len(trimLeadingZeros(num))-1-d)
		}
	}
	return pd
}

// tfInfinitySeries returns, per numerator of a row over den (descending
// float64 coefficients, deg num ≤ deg den), the first k coefficients of
// its expansion num/den = Σ_j c_j·s^(−j) at s = ∞, exactly.
func tfInfinitySeries(nums [][]float64, den []float64, k int) [][]*big.Rat {
	d := trimLeadingZeros(den)
	dr := make([]*big.Rat, len(d))
	for i, v := range d {
		dr[i] = new(big.Rat).SetFloat64(v)
	}
	out := make([][]*big.Rat, len(nums))
	for j, num := range nums {
		nm := trimLeadingZeros(num)
		r := make([]*big.Rat, len(d)+k)
		for i := range r {
			r[i] = new(big.Rat)
		}
		off := len(d) - len(nm)
		for i, v := range nm {
			if off+i >= 0 {
				r[off+i].SetFloat64(v)
			}
		}
		c := make([]*big.Rat, k)
		var t big.Rat
		for q := range k {
			c[q] = new(big.Rat).Quo(r[q], dr[0])
			for i := 1; i < len(dr) && q+i < len(r); i++ {
				r[q+i].Sub(r[q+i], t.Mul(c[q], dr[i]))
			}
		}
		out[j] = c
	}
	return out
}

// markovSolve returns E⁻¹B (prev nil) or E⁻¹A·prev exactly, by elimination
// on E in rationals; false when E is exactly singular.
func markovSolve(sys *System, prev *[][]*big.Rat) ([][]*big.Rat, bool) {
	n, m, _ := sys.Dims()
	M := make([][]*big.Rat, n)
	var t big.Rat
	for i := range n {
		M[i] = make([]*big.Rat, n+m)
		for j := range n {
			M[i][j] = new(big.Rat).SetFloat64(sys.E.At(i, j))
		}
		for j := range m {
			v := new(big.Rat)
			if prev == nil {
				v.SetFloat64(sys.B.At(i, j))
			} else {
				for l := range n {
					a := new(big.Rat).SetFloat64(sys.A.At(i, l))
					v.Add(v, t.Mul(a, (*prev)[l][j]))
				}
			}
			M[i][n+j] = v
		}
	}
	for col := range n {
		piv := -1
		for r := col; r < n; r++ {
			if M[r][col].Sign() != 0 {
				piv = r
				break
			}
		}
		if piv < 0 {
			return nil, false
		}
		M[col], M[piv] = M[piv], M[col]
		inv := new(big.Rat).Inv(M[col][col])
		for j := col; j < n+m; j++ {
			M[col][j].Mul(M[col][j], inv)
		}
		for r := range n {
			if r == col || M[r][col].Sign() == 0 {
				continue
			}
			f := new(big.Rat).Set(M[r][col])
			for j := col; j < n+m; j++ {
				M[r][j].Sub(M[r][j], t.Mul(f, M[col][j]))
			}
		}
	}
	out := make([][]*big.Rat, n)
	for i := range n {
		out[i] = M[i][n:]
	}
	return out, true
}

// markovBounds holds what markovBounds.bound needs: the computed Ê⁻¹, R =
// |Ê⁻¹|, |A|, |E|, B and C of a model with E invertible.
type markovBounds struct {
	n, m, p          int
	einv, a, b, c    *mat.Dense
	absR, absA, absE *mat.Dense
}

func newMarkovBounds(sys *System) (*markovBounds, bool) {
	n, m, p := sys.Dims()
	var einv mat.Dense
	if err := einv.Inverse(sys.E); err != nil {
		return nil, false
	}
	abs := func(x *mat.Dense) *mat.Dense {
		out := mat.DenseCopyOf(x)
		out.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, out)
		return out
	}
	return &markovBounds{n: n, m: m, p: p, einv: &einv, a: sys.A, b: sys.B, c: sys.C,
		absR: abs(&einv), absA: abs(sys.A), absE: abs(sys.E)}, true
}

// bound returns the first-order change of entry (i, j) of the Markov
// parameter g_k = C(E⁻¹A)^(k−1)E⁻¹B when every entry of A, E, B and C moves
// by ε relative, componentwise: ε times the sum, over the 2k − 1 factor
// positions of the product and over C and B, of the product with that one
// factor replaced by its perturbation bound and every other factor by the
// modulus of its partial product, |L_p|·F_p·|R_p|, F_p = |A| at an A
// position and R|E|R at an E⁻¹ position (δ(E⁻¹) = −E⁻¹δE·E⁻¹, R = |Ê⁻¹|
// bounding |E⁻¹| to first order), |C|·|R_0| for C and |L_{2k−1}|·|B| for B,
// times 1 + γ_{(2k+1)n} for the rounding of its own evaluation. At k = 1 its
// E⁻¹ term ε·|C|R|E|R|B| bounds ε·|CE⁻¹||E||E⁻¹B|, the corresponding term
// of the data bound δ₁ of pencilBoundedResp, which order 1 keeps.
func (mb *markovBounds) bound(k, i, j int) float64 {
	n := mb.n
	factors := make([]*mat.Dense, 0, 2*k-1)
	abs := make([]*mat.Dense, 0, 2*k-1)
	rer := new(mat.Dense)
	rer.Product(mb.absR, mb.absE, mb.absR)
	for q := range 2*k - 1 {
		if q%2 == 0 {
			factors, abs = append(factors, mb.einv), append(abs, rer)
		} else {
			factors, abs = append(factors, mb.a), append(abs, mb.absA)
		}
	}
	left := make([]*mat.VecDense, 2*k)
	left[0] = mat.NewVecDense(n, nil)
	for l := range n {
		left[0].SetVec(l, mb.c.At(i, l))
	}
	for q, f := range factors {
		left[q+1] = mat.NewVecDense(n, nil)
		left[q+1].MulVec(f.T(), left[q])
	}
	right := make([]*mat.VecDense, 2*k)
	right[2*k-1] = mat.NewVecDense(n, nil)
	for l := range n {
		right[2*k-1].SetVec(l, mb.b.At(l, j))
	}
	for q := 2*k - 2; q >= 0; q-- {
		right[q] = mat.NewVecDense(n, nil)
		right[q].MulVec(factors[q], right[q+1])
	}
	absVec := func(v *mat.VecDense) *mat.VecDense {
		out := mat.NewVecDense(v.Len(), nil)
		for l := range v.Len() {
			out.SetVec(l, math.Abs(v.AtVec(l)))
		}
		return out
	}
	sum := 0.0
	var tmp mat.VecDense
	for q := range factors {
		tmp.MulVec(abs[q], absVec(right[q+1]))
		sum += mat.Dot(absVec(left[q]), &tmp)
	}
	absC := mat.NewVecDense(n, nil)
	absB := mat.NewVecDense(n, nil)
	for l := range n {
		absC.SetVec(l, math.Abs(mb.c.At(i, l)))
		absB.SetVec(l, math.Abs(mb.b.At(l, j)))
	}
	sum += mat.Dot(absC, absVec(right[0])) + mat.Dot(absVec(left[2*k-1]), absB)
	return eps() * sum * (1 + gammaN((2*k+1)*n))
}

// ddMulF is x.mul(dd{y, 0}) with the product's error by prodErr, so that
// it takes Dekker's form where FMA is emulated.
func ddMulF(x dd, y float64) dd {
	p := float64(x.hi * y)
	return quickTwoSum(p, prodErr(x.hi, y, p)+(x.hi*0+x.lo*y))
}
