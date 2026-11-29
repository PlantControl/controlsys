package controlsys

import (
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack/lapack64"
	"plantcontrol.org/v1/gonum/mat"
)

// dcRegularSolve is the regular DC solve of P = x0·E − A, P·X = B, with an
// a posteriori forward-error certificate (HUUZRO).
type dcRegularSolve struct {
	// g is D + C·X from the refined X, rounded once from double-double.
	g *mat.Dense
	// x is the refined X, row-major n×m, where g is.
	x []dd
	// lu and ipiv are the LU factors of the double P, where the solve ran.
	lu   []float64
	ipiv []int
	// cond is the LU condition estimate of the double P.
	cond float64
	// solveErr is the LU solve's failure (an ill-conditioned or exactly
	// singular double P).
	solveErr error
	// overflow reports a non-finite X or gain.
	overflow bool
	// certified reports that every entry of g lies within
	// ε·(|D_ij| + Σ_l |C_il||X_lj|) + ½ulp of the exact gain, and that an
	// entry of 0 is exact: its error bound is 0, or the entry is D_ij by
	// structure.
	certified bool
	// tau is, where certified, that bound's ε·(…) term for each entry of g,
	// row-major p×m, as the certificate formed it; ½ulp of g is on top.
	tau []float64
	// steps counts the refinement steps taken; stalled reports that the
	// residual stopped halving; unbound that β ≥ 1, a non-finite bound or a
	// product below dcProductFloor left no bound.
	steps            int
	stalled, unbound bool
}

// dcUnit is the unit roundoff u = 2⁻⁵³; dcGamma(k) is γ_k = k·u/(1 − k·u).
const dcUnit = 0x1p-53

// dcUnderflow is the smallest subnormal 2⁻¹⁰⁷⁴: a product rounded in the
// subnormal range errs by up to ½·dcUnderflow absolutely, which no factor
// 1 + γ_k covers.
const dcUnderflow = 0x1p-1074

func dcGamma(k int) float64 { return float64(k) * dcUnit / (1 - float64(k)*dcUnit) }

// dcProductFloor is the smallest nonzero product the certificate admits:
// below MinNormal/u² the low word of a double-double product, or the error
// of a double one, leaves the normal range and the u-based bounds fail.
const dcProductFloor = 0x1p-1022 / (dcUnit * dcUnit)

// solveDCRegular solves P·X = B with the double LU of P = x0·E − A, E nil
// for the identity, and certifies G = D + C·X entry by entry. x0·E must be
// exact (x0 = 1 for a descriptor); P is rounded entry by entry, its low
// words plo carried into the residual (OECG2I). For E ≠ I, u·max|P_ii|
// below is max_i Σ_j|plo_ij|·(1 + γ_{2n+2}): twoSum's plo is the exact
// rounding error, so that is ‖P − fl(P)‖∞ itself, 0 for an exact P, and a
// descriptor model with E = 2I certifies as its explicit twin (KQVXXL).
// P⁻¹ is bounded rigorously from an approximate inverse Rinv and the
// Neumann series:
//
//	β = (‖I − fl(P·Rinv)‖∞ + (γ_n‖P‖∞ + u·max|P_ii|·[x0 ≠ 0])‖Rinv‖∞)(1 + γ_{n+4}),
//	ν = ‖Rinv‖∞/(1 − β)·(1 + γ_{n+4}) ≥ ‖P⁻¹‖∞ for β < 1,
//
// the u·max|P_ii| term covering the rounded diagonal x0 − a_ii. The
// residual R = B − P·X, P exact and X double-double, is a compensated dot
// product: s collects B and the products' high words through twoSum, which
// with the FMA product errors e is exact, and c sums in double the twoSum
// errors q, the e and the low-word products t; only c's 3n roundings and
// t's own err, so with S_ij = Σ_k(|q_k| + |e_k| + |t_k|),
//
//	‖X_j − X*_j‖∞ ≤ η_j = ν·max_i(|fl(s_ij + c_ij)|·(1 + γ₁) + γ_{6n+5}·S_ij),
//
// γ_{6n+5} covering c's recursive sum (γ_{3n}), t's rounding (γ₂), the
// dropped low·low product (u), and the double rounding of S itself.
// G_ij = D_ij + Σ_l C_il·X_lj is the same compensated sum, s' + c' with
// error terms summing to S'_ij, and is certified when
//
//	(‖C_i‖₁·η_j + γ_{6n+5}·S'_ij)·(1 + γ_{3n+10}) ≤ τ_ij = ε·(|D_ij| + Σ_l|C_il||X_lj|),
//
// so the once-rounded fl(s' + c') is within τ_ij + ½ulp of the exact gain.
// A rounded 0 is certified only with a bound of 0: within a nonzero bound it
// has no correct digit, and consumers read 0 as a zero gain (UP7H7O), so
// the refinement goes on until the sum resolves from 0 or stalls. With
// refine set, a stall whose every failing entry is D_ij exactly by the
// structure of (P, B, C) (dcStructuralZeros), P nonsingular by β < 1,
// certifies those entries as D_ij with τ = 0 (XERDQF): a column bound η_j
// never reaches 0 beside the column's nonzero entries.
// The last factor covers the double rounding of the bound and τ
// themselves, and τ's own error ε·‖C_i‖₁·η_j against τ at the exact X
// (2u). An entry whose bound exceeds ε·(|D_ij| + ‖C_i‖₁·max_l|X_lj|), above
// τ_ij, skips the sum. After a refinement step X₁ = X₀ ⊕ δ, δ solving
// P·δ = r = fl(R₀) on the LU, the next residual is first bounded without
// forming it (Higham, Accuracy and Stability of Numerical Algorithms,
// Thm 9.4: the solve's backward error is at most γ_{3n}|L̂||Û|; the
// double-double add errs by at most 4u²|X₁|):
//
//	η_j = ν·(‖R₀_j − r_j‖∞ + γ_{3n}‖|L̂||Û||δ_j|‖∞ + ‖(P − fl(P))δ_j‖∞ + 4u²‖P‖∞‖X₁_j‖∞)·(1 + γ_{2n+6}),
//
// ‖R₀ − r‖ ≤ u|r| + γ_{6n+5}·S from the residual above, the last factor
// covering the bound's own rounding; only where that fails to certify is
// R₁ formed. Uncertified, X is refined in double-double on the same LU until
// every column certifies or one stops halving its residual bound (LAPACK
// dgerfs's test).
//
// The factorization, its condition estimate and the solve are mat.LU's
// (Getrf, Gecon in the ∞-norm, Getrs), on raw storage the certificate
// reuses.
//
// The roundings of ρ_j (two products) and of ν·ρ_j may fall in the
// subnormal range, each erring by up to ½·dcUnderflow absolutely, so a
// column with a nonzero residual term takes
//
//	η_j = ν·ρ_j + ν·dcUnderflow + dcUnderflow,
//
// ν·dcUnderflow covering ρ_j's own two roundings scaled by ν, the last
// dcUnderflow those of ν·ρ_j and ν·dcUnderflow. An addition that rounds
// either away lost at most ½ulp(η), within the bound's own rounding; in
// the subnormal range the additions are exact. Without them an X
// that underflowed to 0 leaves ρ_j = |B_j| ≠ 0 while ν·ρ_j rounds to 0,
// and the zero gain passes with τ = 0. A one-step η whose sum of terms
// lies below dcProductFloor, or which lies below MinNormal itself, forms
// the residual instead: above MinNormal/u² the at most n² + n + 6
// subnormal product errors of the sum stay below u² of it, within
// 1 + γ_{2n+6}.
//
// β ≥ 1, a non-finite bound, or a nonzero product below dcProductFloor
// leaves the row unbound; with refine unset it then returns at once.
func solveDCRegular(E, A, B, C, D *mat.Dense, x0 float64, refine bool) dcRegularSolve {
	n, m := B.Dims()
	p, _ := C.Dims()
	ar, br, cr := A.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	nn, nm := n*n, n*m
	full := E != nil && x0 != 0
	nlo := n
	if full {
		nlo = nn
	}
	slab := make([]float64, 4*nn+2*nm+5*n+nlo+p+5*m)
	take := func(k int) []float64 {
		v := slab[:k:k]
		slab = slab[k:]
		return v
	}
	pd, luf, rinv, f := take(nn), take(nn), take(nn), take(nn)
	xd, rhs := take(nm), take(nm)
	plo, work := take(nlo), take(4*n)
	cnorm, rho, rhoPrev, xmax := take(p), take(m), take(m), take(m)
	eta, rerr, w := take(m), take(m), take(n)
	ints := make([]int, 2*n)
	ipiv, iwork := ints[:n:n], ints[n:]

	pround := 0.0
	for i := range n {
		for j := range n {
			pd[i*n+j] = -ar.Data[i*ar.Stride+j]
		}
		switch {
		case full:
			er := E.RawMatrix()
			for j := range n {
				pd[i*n+j], plo[i*n+j] = twoSum(x0*er.Data[i*er.Stride+j], -ar.Data[i*ar.Stride+j])
			}
		case x0 != 0:
			pd[i*n+i], plo[i] = twoSum(x0, -ar.Data[i*ar.Stride+i])
			pround = max(pround, math.Abs(pd[i*n+i]))
		}
	}
	plomax := 0.0
	for i := range n {
		if !full {
			plomax = max(plomax, math.Abs(plo[i]))
			continue
		}
		rs := 0.0
		for _, v := range plo[i*n : i*n+n] {
			rs += math.Abs(v)
		}
		plomax = max(plomax, rs)
	}
	if full {
		pround = plomax * (1 + dcGamma(2*n+2)) / dcUnit
	}
	copy(luf, pd)
	P := blas64.General{Rows: n, Cols: n, Stride: n, Data: pd}
	LU := blas64.General{Rows: n, Cols: n, Stride: n, Data: luf}
	anorm := lapack64.Lange(mat.CondNorm, LU, work)
	ok := lapack64.Getrf(LU, ipiv)
	res := dcRegularSolve{cond: 1 / lapack64.Gecon(mat.CondNorm, LU, anorm, work, iwork)}
	if !ok {
		res.solveErr = mat.Condition(math.Inf(1))
		return res
	}
	if res.cond > mat.ConditionTolerance {
		res.solveErr = mat.Condition(res.cond)
		return res
	}
	res.lu, res.ipiv = luf, ipiv
	X := blas64.General{Rows: n, Cols: m, Stride: m, Data: xd}
	for i := range n {
		copy(xd[i*m:i*m+m], br.Data[i*br.Stride:i*br.Stride+m])
	}
	lapack64.Getrs(blas.NoTrans, LU, X, ipiv)
	for _, v := range xd {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			res.overflow = true
			return res
		}
	}

	nu, pnorm, bound := dcInverseBound(P, LU, ipiv, rinv, f, work, pround)
	res.unbound = !bound
	if !bound && !refine {
		return res
	}

	x := make([]dd, nm)
	for k, v := range xd {
		x[k] = dd{v, 0}
	}
	var dr blas64.General
	if D != nil {
		dr = D.RawMatrix()
	}
	for i := range p {
		for _, v := range cr.Data[i*cr.Stride : i*cr.Stride+n] {
			cnorm[i] += math.Abs(v)
		}
	}
	flags := make([]bool, 2*m+p*m)
	colOK, live, fail := flags[:m], flags[m:2*m], flags[2*m:]
	R := blas64.General{Rows: n, Cols: m, Stride: m, Data: rhs}
	g := mat.NewDense(p, m, nil)
	gr := g.RawMatrix()
	resGamma := dcGamma(6*n + 5)
	rFactor := 1 + dcGamma(1)
	eFactor := 1 + dcGamma(3*n+10)
	tauFactor := 1 + dcGamma(2*n+4)
	lnGamma, onestepFactor := dcGamma(3*n), 1+dcGamma(2*n+6)
	pexact := (pnorm + plomax) * (1 + dcGamma(1))
	onestep := false
	for step := 0; ; step++ {
		finite := true
		for j := 0; !onestep && j < m; j++ {
			rho[j], rerr[j], live[j] = 0, 0, false
		}
		for i := 0; !onestep && i < n; i++ {
			prow := pd[i*n : i*n+n]
			for j := range m {
				s, c, cabs := br.Data[i*br.Stride+j], 0.0, 0.0
				for k, v := range prow {
					if v == 0 {
						continue
					}
					xk := x[k*m+j]
					pr := float64(-v * xk.hi)
					if pr != 0 && math.Abs(pr) < dcProductFloor {
						bound = false
					}
					e := math.FMA(-v, xk.hi, -pr)
					var q float64
					s, q = twoSum(s, pr)
					t := -v * xk.lo
					if full {
						t -= plo[i*n+k] * xk.hi
					} else if k == i {
						t -= plo[i] * xk.hi
					}
					c += q
					c += e
					c += t
					cabs += math.Abs(q) + math.Abs(e) + math.Abs(t)
				}
				r := s + c
				rhs[i*m+j] = r
				v := math.Abs(r)*rFactor + resGamma*cabs
				if math.IsNaN(v) || math.IsInf(v, 0) {
					finite = false
				}
				rho[j] = max(rho[j], v)
				live[j] = live[j] || r != 0 || cabs != 0
				rerr[j] = max(rerr[j], dcUnit*math.Abs(r)+resGamma*cabs)
			}
		}
		for j := 0; !onestep && j < m; j++ {
			eta[j] = nu * rho[j]
			if live[j] {
				eta[j] += nu*dcUnderflow + dcUnderflow
			}
		}
		if !finite {
			res.unbound = true
			break
		}
		certified := bound
		for j := range m {
			colOK[j] = bound
		}
		for j := range m {
			xmax[j] = 0
			for l := range n {
				xmax[j] = max(xmax[j], math.Abs(x[l*m+j].hi)+math.Abs(x[l*m+j].lo))
			}
		}
		clear(fail)
		for i := 0; bound && i < p; i++ {
			crow := cr.Data[i*cr.Stride : i*cr.Stride+n]
			for j := range m {
				d := 0.0
				if D != nil {
					d = math.Abs(dr.Data[i*dr.Stride+j])
				}
				if cnorm[i]*eta[j] > 0x1p-52*(d+cnorm[i]*xmax[j])*tauFactor {
					certified, colOK[j], fail[i*m+j] = false, false, true
					continue
				}
				gs, gc, gabs, t := 0.0, 0.0, 0.0, 0.0
				if D != nil {
					gs = dr.Data[i*dr.Stride+j]
					t = math.Abs(gs)
				}
				for l, cv := range crow {
					xl := x[l*m+j]
					pr := float64(cv * xl.hi)
					if pr != 0 && math.Abs(pr) < dcProductFloor {
						bound = false
					}
					e := math.FMA(cv, xl.hi, -pr)
					var q float64
					gs, q = twoSum(gs, pr)
					tl := cv * xl.lo
					gc += q
					gc += e
					gc += tl
					gabs += math.Abs(q) + math.Abs(e) + math.Abs(tl)
					t += math.Abs(pr) + math.Abs(tl)
				}
				gr.Data[i*gr.Stride+j] = gs + gc
				tau := 0x1p-52 * t
				if res.tau == nil {
					res.tau = make([]float64, p*m)
				}
				res.tau[i*m+j] = tau
				e := (cnorm[i]*eta[j] + resGamma*gabs) * eFactor
				ok := e <= tau && !math.IsInf(tau, 0) && (tau == 0 || tau >= 0x1p-1022)
				if e == 0 && cnorm[i] != 0 && eta[j] != 0 {
					ok = false
				}
				if gr.Data[i*gr.Stride+j] == 0 && e > 0 {
					ok = false
				}
				if !ok {
					certified, colOK[j], fail[i*m+j] = false, false, true
				}
			}
		}
		if !bound {
			res.unbound = true
			if !refine {
				return res
			}
			certified = false
		}
		if certified {
			res.certified = true
			break
		}
		if onestep {
			onestep = false
			continue
		}
		if step > 0 {
			stalled := false
			for j := range m {
				if !colOK[j] && rho[j] >= rhoPrev[j]/2 {
					stalled = true
				}
			}
			if stalled {
				res.stalled = true
				if refine && bound && dcStructuralZeros(pd, br, cr, n, m, p, fail) {
					if res.tau == nil {
						res.tau = make([]float64, p*m)
					}
					for k, f := range fail {
						if !f {
							continue
						}
						i, j := k/m, k%m
						gr.Data[i*gr.Stride+j], res.tau[k] = 0, 0
						if D != nil {
							gr.Data[i*gr.Stride+j] = dr.Data[i*dr.Stride+j]
						}
					}
					res.certified = true
				}
				break
			}
		}
		copy(rhoPrev, rho)
		lapack64.Getrs(blas.NoTrans, LU, R, ipiv)
		for k, v := range rhs {
			x[k] = x[k].add(dd{v, 0})
		}
		res.steps++
		onestep = bound
		for j := 0; onestep && j < m; j++ {
			lud, plod, xm := 0.0, 0.0, 0.0
			for i := n - 1; i >= 0; i-- {
				t := 0.0
				for k := i; k < n; k++ {
					t += math.Abs(luf[i*n+k]) * math.Abs(rhs[k*m+j])
				}
				w[i] = t
			}
			for i := range n {
				t := w[i]
				for k := range i {
					t += math.Abs(luf[i*n+k]) * w[k]
				}
				lud = max(lud, t)
				if full {
					t = 0
					for k, v := range plo[i*n : i*n+n] {
						t += math.Abs(v * rhs[k*m+j])
					}
					plod = max(plod, t)
				} else {
					plod = max(plod, math.Abs(plo[i]*rhs[i*m+j]))
				}
				xm = max(xm, math.Abs(x[i*m+j].hi)+math.Abs(x[i*m+j].lo))
			}
			r := rerr[j] + lnGamma*lud + plod + pexact*4*dcUnit*dcUnit*xm
			eta[j] = nu * r * onestepFactor
			onestep = !math.IsNaN(eta[j]) && !math.IsInf(eta[j], 0) && r >= dcProductFloor && eta[j] >= 0x1p-1022
		}
	}
	if !res.certified && !refine {
		return res
	}
	for i := 0; !res.certified && i < p; i++ {
		crow := cr.Data[i*cr.Stride : i*cr.Stride+n]
		for j := range m {
			var s dd
			if D != nil {
				s.hi = dr.Data[i*dr.Stride+j]
			}
			for l, c := range crow {
				s = s.add(dd{c, 0}.mul(x[l*m+j]))
			}
			gr.Data[i*gr.Stride+j] = s.hi + s.lo
		}
	}
	if !allFiniteDense(g) {
		res.overflow, res.certified = true, false
		return res
	}
	res.g, res.x = g, x
	return res
}

// dcInverseBound returns ν ≥ ‖P⁻¹‖∞ for the exact P whose rounded form P
// the factors LU (with ipiv) are of, from Rinv = LU⁻¹ (in rinv) and
// F = fl(P·Rinv) (in f); ok is false where β ≥ 1, a bound is not finite, or
// a product of P and Rinv may lie below dcProductFloor. u·pround bounds
// ‖P − fl(P)‖∞.
func dcInverseBound(P, LU blas64.General, ipiv []int, rinv, f, work []float64, pround float64) (nu, pnorm float64, ok bool) {
	n := P.Rows
	copy(rinv, LU.Data)
	Rinv := blas64.General{Rows: n, Cols: n, Stride: n, Data: rinv}
	if !lapack64.Getri(Rinv, ipiv, work, len(work)) {
		return 0, 0, false
	}
	pmin := math.Inf(1)
	rmin, rnorm := math.Inf(1), 0.0
	for i := range n {
		ps, rs := 0.0, 0.0
		for j := range n {
			a, b := math.Abs(P.Data[i*n+j]), math.Abs(rinv[i*n+j])
			ps += a
			rs += b
			if a != 0 {
				pmin = min(pmin, a)
			}
			if b != 0 {
				rmin = min(rmin, b)
			}
		}
		pnorm, rnorm = max(pnorm, ps), max(rnorm, rs)
	}
	if pmin*rmin < dcProductFloor {
		return 0, 0, false
	}
	resid := 0.0
	for i := range n {
		fi := f[i*n : i*n+n]
		clear(fi)
		for k, a := range P.Data[i*n : i*n+n] {
			if a == 0 {
				continue
			}
			for j, b := range rinv[k*n : k*n+n] {
				fi[j] += a * b
			}
		}
		s := 0.0
		for j, v := range fi {
			if i == j {
				v = 1 - v
			}
			s += math.Abs(v)
		}
		resid = max(resid, s)
	}
	g := 1 + dcGamma(n+4)
	beta := (resid + (dcGamma(n)*pnorm+dcUnit*pround)*rnorm) * g
	if !(beta < 1) {
		return 0, 0, false
	}
	nu = rnorm / (1 - beta) * g
	if math.IsInf(nu, 0) || math.IsNaN(nu) {
		return 0, 0, false
	}
	return nu, pnorm, true
}

// dcExactResidualPrec is the precision of dcGainExactResidual's sums: one
// that would round fails the check.
const dcExactResidualPrec = 512

// dcGainExactResidual certifies solveDCRegular's refined X where it is the
// exact solution: B − (x0·E − A)·X, E nil for the identity, x0·E exact, is
// 0 in exact arithmetic. G = D + C·X is then summed exactly and rounded
// once, the exact gain, a 0 included. ok is false where a residual is
// nonzero, a sum needs more than dcExactResidualPrec bits, or G overflows.
// It costs a product per nonzero pair and stops at the first nonzero
// residual, so a dyadic model past exactDetMaxOrder, whose exact X fits
// double-double, certifies without the exact solve.
func dcGainExactResidual(E, A, B, C, D *mat.Dense, x0 float64, x []dd) (*mat.Dense, bool) {
	n, m := B.Dims()
	p, _ := C.Dims()
	ar, br, cr := A.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	full := E != nil && x0 != 0
	var er blas64.General
	if full {
		er = E.RawMatrix()
	}
	s := new(big.Float).SetPrec(dcExactResidualPrec)
	t := new(big.Float).SetPrec(dcExactResidualPrec)
	f := new(big.Float).SetPrec(53)
	exact := true
	add := func(a float64, v dd) {
		for _, w := range [2]float64{v.hi, v.lo} {
			if !exact || a == 0 || w == 0 {
				continue
			}
			if math.IsNaN(w) || math.IsInf(w, 0) {
				exact = false
				continue
			}
			t.SetFloat64(a)
			t.Mul(t, f.SetFloat64(w))
			s.Add(s, t)
			exact = s.Acc() == big.Exact
		}
	}
	for i := range n {
		for j := range m {
			s.SetFloat64(br.Data[i*br.Stride+j])
			for k := range n {
				xk := x[k*m+j]
				add(ar.Data[i*ar.Stride+k], xk)
				switch {
				case full:
					add(-x0*er.Data[i*er.Stride+k], xk)
				case x0 != 0 && k == i:
					add(-x0, xk)
				}
			}
			if !exact || s.Sign() != 0 {
				return nil, false
			}
		}
	}
	g := mat.NewDense(p, m, nil)
	gr := g.RawMatrix()
	var dr blas64.General
	if D != nil {
		dr = D.RawMatrix()
	}
	for i := range p {
		for j := range m {
			s.SetFloat64(0)
			if D != nil {
				s.SetFloat64(dr.Data[i*dr.Stride+j])
			}
			for l, c := range cr.Data[i*cr.Stride : i*cr.Stride+n] {
				add(c, x[l*m+j])
			}
			v, _ := s.Float64()
			if !exact || math.IsInf(v, 0) {
				return nil, false
			}
			gr.Data[i*gr.Stride+j] = v
		}
	}
	return g, true
}

// dcStructuralZeros reports whether every entry of G = D + C·P⁻¹·B marked
// in fail (row-major p×m) is D_ij exactly, P exact and nonsingular, pd its
// pattern. R_j, the states reached from supp(B_j) along l → k for
// P_kl ≠ 0, is closed, so P[Rᶜ_j, R_j] = 0 and the block-triangular P
// leaves P[Rᶜ_j, Rᶜ_j] nonsingular; B[Rᶜ_j, j] = 0 then gives X[Rᶜ_j, j] = 0
// exactly, and C_i zero on R_j gives G_ij = D_ij. The argument is
// combinatorial: no zero-free diagonal is needed, and the computed X, whose
// support pivoting smears, takes no part.
func dcStructuralZeros(pd []float64, br, cr blas64.General, n, m, p int, fail []bool) bool {
	reach := make([]bool, n)
	stack := make([]int, 0, n)
	for j := range m {
		need := false
		for i := range p {
			need = need || fail[i*m+j]
		}
		if !need {
			continue
		}
		clear(reach)
		stack = stack[:0]
		for k := range n {
			if br.Data[k*br.Stride+j] != 0 {
				reach[k] = true
				stack = append(stack, k)
			}
		}
		for len(stack) > 0 {
			l := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for k := range n {
				if !reach[k] && pd[k*n+l] != 0 {
					reach[k] = true
					stack = append(stack, k)
				}
			}
		}
		for i := range p {
			if !fail[i*m+j] {
				continue
			}
			for l, c := range cr.Data[i*cr.Stride : i*cr.Stride+n] {
				if c != 0 && reach[l] {
					return false
				}
			}
		}
	}
	return true
}
