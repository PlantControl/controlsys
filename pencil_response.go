package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// sampledResponse is the response of a pencil at points s by GEPP on sE − A,
// per entry (row-major p×m per point), g without D. data is the
// componentwise first-order change of the entry when every stored value moves
// by ε relative, terms its terms Σ_l |C_il||X_lj| + |D_ij|. ok is false where
// the pencil is singular to rounding or a value is not finite.
type sampledResponse struct {
	g           []complex128
	data, terms []float64
	// eta bounds the relative change of (sE − A)⁻¹ from rounding: at or above
	// 1 the pencil is singular to working precision.
	eta []float64
	ok  []bool
}

func newSampledResponse(sys *System, pts []complex128) sampledResponse {
	n, m, p := sys.Dims()
	pm := p * m
	out := sampledResponse{g: make([]complex128, len(pts)*pm), data: make([]float64, len(pts)*pm),
		terms: make([]float64, len(pts)*pm), eta: make([]float64, len(pts)), ok: make([]bool, len(pts))}
	a, e, b, c := denseData(sys.A), denseData(sys.E), denseData(sys.B), denseData(sys.C)
	shift := pow2Normalize(c) + pow2Normalize(b) - pow2Normalize(a, e)
	x, piv := make([]complex128, n*n), make([]int, n)
	u, v, rinv := make([]complex128, n*m), make([]complex128, p*n), make([]complex128, n*n)
	res, zero := make([]complex128, n*m), make([]complex128, n*m)
	absR, absU, mu := make([]float64, n*n), make([]float64, n*m), make([]float64, n*m)
	perm, luRow := make([]int, n), make([]float64, n)
	for k, s := range pts {
		as := cmplx.Abs(s)
		for i := range x {
			x[i] = s*complex(e[i], 0) - complex(a[i], 0)
		}
		out.eta[k] = math.Inf(1)
		if !cgeppFactor(x, n, piv) {
			continue
		}
		clear(rinv)
		for i := range n {
			rinv[i*n+i] = 1
		}
		cgeppSolve(x, n, piv, rinv, n)
		for i, z := range rinv {
			absR[i] = cabs(z)
		}
		eta := pencilDeterminacy(x, piv, absR, n, perm, luRow)
		if !(eta < 1) {
			continue
		}
		out.eta[k] = eta
		for i := range n {
			for j := range m {
				var re, im float64
				for l, z := range rinv[i*n : (i+1)*n] {
					re += real(z) * b[l*m+j]
					im += imag(z) * b[l*m+j]
				}
				u[i*m+j] = complex(re, im)
			}
		}
		for err := eta; ; err *= eta {
			pencilResidualDD(a, e, b, s, u, zero, n, m, res)
			cgeppSolve(x, n, piv, res, m)
			for i := range u {
				u[i] += res[i]
			}
			if !(err*eta > eps()) || err < 1e-60 {
				break
			}
		}
		for i := range u {
			absU[i] = cabs(u[i])
		}
		clear(v)
		for i := range p {
			vi := v[i*n : (i+1)*n]
			for q, cq := range c[i*n : (i+1)*n] {
				if cq != 0 {
					addScaledComplex(vi, cq, rinv[q*n:(q+1)*n])
				}
			}
		}
		for i := range n {
			for j := range m {
				t := math.Abs(b[i*m+j])
				for l := range n {
					t += (as*math.Abs(e[i*n+l]) + math.Abs(a[i*n+l])) * absU[l*m+j]
				}
				mu[i*m+j] = t
			}
		}
		finite := true
		for i := range p {
			for j := range m {
				var g complex128
				var cu, t float64
				for l := range n {
					g += complex(c[i*n+l], 0) * u[l*m+j]
					cu += math.Abs(c[i*n+l]) * absU[l*m+j]
					t += cabs(v[i*n+l]) * mu[l*m+j]
				}
				q, d := k*pm+i*m+j, math.Abs(sys.D.At(i, j))
				g = complex(math.Ldexp(real(g), shift), math.Ldexp(imag(g), shift))
				cu, t = math.Ldexp(cu, shift), math.Ldexp(t, shift)
				out.g[q], out.terms[q], out.data[q] = g, cu+d, eps()*(t+cu+d)/(1-eta)
				finite = finite && isFinite(real(g)) && isFinite(imag(g)) && isFinite(out.data[q])
			}
		}
		out.ok[k] = finite
	}
	return out
}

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
// above 1 the point is undetermined and is never counted. perm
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

// addScaledComplex adds f·x to dst.
func addScaledComplex(dst []complex128, f float64, x []complex128) {
	for i, z := range x {
		dst[i] += complex(f*real(z), f*imag(z))
	}
}

// pow2Normalize divides the slices by one power of two that brings their
// largest magnitude to [1/2, 1), and returns its exponent.
func pow2Normalize(vs ...[]float64) int {
	mx := 0.0
	for _, v := range vs {
		for _, x := range v {
			mx = math.Max(mx, math.Abs(x))
		}
	}
	_, k := math.Frexp(mx)
	for _, v := range vs {
		for i, x := range v {
			v[i] = math.Ldexp(x, -k)
		}
	}
	return k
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

// distinctRoots returns the distinct roots of the polynomials; false when a
// root search fails.
func distinctRoots(polys [][]float64) ([]complex128, bool) {
	var roots []complex128
	for _, c := range polys {
		if c = trimLeadingZeros(c); len(c) < 2 {
			continue
		}
		r, err := Poly(c).Roots()
		if err != nil {
			return nil, false
		}
		for _, z := range r {
			if !slices.Contains(roots, z) {
				roots = append(roots, z)
			}
		}
	}
	return roots, true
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
// integer, over [10⁻³·lo, 10³·hi] (over [10⁻³·lo, π] for a discrete model).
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

// descriptorTFProbes returns the points at which formMatchesResponse compares
// a form of sys with the given roots, of them poles: the axis points of the
// poles (eigenAxisProbes, gapProbePoints), s = 0 (z = 1 and z = −1 for a discrete model), and the
// half-decade ladder (descriptorTFLadder) over the roots' band.
func descriptorTFProbes(sys *System, roots, poles []complex128) []complex128 {
	discrete := sys.Dt != 0
	var pts []complex128
	push := func(s complex128) {
		if !cmplx.IsNaN(s) && !cmplx.IsInf(s) && !slices.ContainsFunc(pts, func(z complex128) bool { return cmplx.Abs(s-z) <= 1e-9*cmplx.Abs(z) }) {
			pts = append(pts, s)
		}
	}
	for _, s := range eigenAxisProbes(poles, discrete) {
		push(s)
	}
	for _, s := range gapProbePoints(poles, discrete) {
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
