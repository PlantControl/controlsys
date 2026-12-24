package controlsys

import (
	"math"
	"math/cmplx"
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
		gam[i] = float64(24*k+8) * 0x1p-100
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

// pencilRefineSteps is the number of refinement steps of the solve in
// newPencilBoundedResponse: the correction is accumulated apart from Û, so
// the residual sees Û + δ unrounded.
const pencilRefineSteps = 2
