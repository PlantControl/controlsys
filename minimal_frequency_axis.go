package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// cutMatchesResponse reports whether the response of red matches that of sys
// to tol at sampled points of the frequency axis: beside the poles of sys and
// the removed modes, and on a decade grid. Each entry is compared relative to
// the larger of the two responses and the entry's own terms Σ_l |C_il||X_lj|.
func cutMatchesResponse(sys, red *System, removed []*mat.Dense, tol float64) bool {
	pts, ok := axisProbes(sys, red, removed, tol)
	if !ok {
		return false
	}
	n, m, p := sys.Dims()
	nr, _, _ := red.Dims()
	rf, rc := newReduceBalancedRealization(sys, n, m, p), newReduceBalancedRealization(red, nr, m, p)
	// A common scale of B and of C keeps the products C·X in range.
	for _, io := range [][2][]float64{{rf.b, rc.b}, {rf.c, rc.c}} {
		peak := 0.0
		for _, v := range io[0] {
			peak = math.Max(peak, math.Abs(v))
		}
		_, e := math.Frexp(peak)
		for _, d := range io {
			for k := range d {
				d[k] = math.Ldexp(d[k], -e)
			}
		}
	}
	full, cut := boundedResponseOf(rf, pts), boundedResponseOf(rc, pts)
	defer full.release()
	defer cut.release()
	compared := false
	pm := p * m
	for k := range pts {
		if !full.ok[k] {
			continue
		}
		if !cut.ok[k] {
			return false
		}
		g, r := full.g[k*pm:(k+1)*pm], cut.g[k*pm:(k+1)*pm]
		scale := probeScale(g, r)
		for e := range g {
			if !(cmplx.Abs(g[e]-r[e]) <= tol*math.Max(scale, full.terms[k*pm+e])) {
				return false
			}
		}
		compared = true
	}
	return compared
}

// newReduceBalancedRealization is Reduce's balancing: [A B; C 0] with B
// and C weighed down to A's scale (ioWeights, balanceWeighted), so the
// resolution ρ = nε‖Â‖_F by which axisProbes leaves out points does not grow
// with an I/O or time scaling. The weights are Reduce's only, not
// newBalancedRealization's:
// its other consumers assume B̂ and Ĉ balanced jointly with Â at their
// stored scale, and weighting them broke three (DP5QM3): the explicit
// transfer function's fast-tier inverse, whose residual reads the sweep's
// plainly balanced Â; the margin loop's QZ crossing pencils, which contain
// B and C and failed to converge; and margin's SISO evaluator, which
// dropped a phase crossing with a nil error.
func newReduceBalancedRealization(sys *System, n, m, p int) balancedRealization {
	br := newRealizationCopy(sys, n, m, p)
	wB, wC := br.ioWeights()
	br.balanceWeighted(nil, wB, wC)
	return br
}

// probeScale is the largest |Ĝ|, |R̂| of a point's entries.
func probeScale(g, r []complex128) float64 {
	scale := 0.0
	for i, v := range g {
		scale = math.Max(scale, math.Max(cmplx.Abs(v), cmplx.Abs(r[i])))
	}
	return scale
}

// probeWeight is the number of interpolation conditions a point gives:
// two off the real axis, one on it.
func probeWeight(s complex128) int {
	if imag(s) != 0 {
		return 2
	}
	return 1
}

// modelPoles holds the eigenvalues of the model's A with their
// componentwise rounding bounds β (eigenRoundingBounds), ‖A_bal‖_F, the
// eigensolver's resolution ρ₀ = n·ε·‖A_bal‖_F, A_bal the power-of-two
// balanced A of boundedResponse, and, per pole, the resolution
// ρ_j = min(ρ₀, 2n·β_j) of a pole the model resolves from zero
// (β_j < |λ_j|), ρ₀ of one it does not: a backward-stable eigensolver's
// error is componentwise in the entries a pole's eigenvectors see, ε‖A_bal‖
// on a dense matrix and the rounding of its own rows on a graded one. The
// factor 2 calibrates a Gaussian-dense pole with κ = 1 (n·β_j ≈ ρ₀/2) to
// ρ₀; on non-stiff census models n·β_j/ρ₀ has quartiles 0.38, 0.75, 2.3.
type modelPoles struct {
	evals    []complex128
	beta     []float64
	resolved []bool
	rho      []float64
	rho0     float64
}

// axisProbes returns the frequency-axis points a cut of sys is judged at,
// without those so near an eigenvalue that sI − A is singular to working
// precision, or so near one on the axis that red keeps that a rounding of it moves
// the response by more than tol, unless that would leave out a pole off the
// axis too. False when the eigenvalues of A do not converge.
func axisProbes(sys, red *System, removed []*mat.Dense, tol float64) ([]complex128, bool) {
	n, m, p := sys.Dims()
	discrete := sys.Dt != 0
	evals, beta, ok := eigenRoundingBounds(sys.A)
	if !ok {
		return nil, false
	}
	var cut []complex128
	var betaR []float64
	if nr, _, _ := red.Dims(); nr > 0 {
		if cut, betaR, ok = eigenRoundingBounds(red.A); !ok {
			return nil, false
		}
	}
	norm := 0.0
	for _, a := range newReduceBalancedRealization(sys, n, m, p).a {
		norm = math.Hypot(norm, a)
	}
	rho0 := float64(n) * eps() * norm
	rho, resolved := make([]float64, len(evals)), true
	for k, ev := range evals {
		rho[k] = rho0
		if ev != 0 && beta[k] < cmplx.Abs(ev) {
			rho[k] = math.Min(rho[k], 2*float64(n)*beta[k])
		} else {
			resolved = false
		}
	}
	offAxis := func(ev complex128) float64 {
		if discrete {
			return math.Abs(cmplx.Abs(ev) - 1)
		}
		return math.Abs(real(ev))
	}
	for k, ev := range evals {
		for j, r := range cut {
			b := beta[k] + betaR[j]
			if offAxis(ev) > b || cmplx.Abs(r-ev) > b {
				continue
			}
			radius, hides := math.Min(2*b, rho0)/tol, false
			for i, other := range evals {
				hides = hides || offAxis(other) > beta[i] && cmplx.Abs(other-ev) <= radius
			}
			if !hides {
				rho[k] = math.Max(rho[k], radius)
			}
		}
	}
	pts, _ := removedModeProbes(removed, discrete)
	pts = append(pts, eigenAxisProbes(evals, discrete)...)
	pts = append(pts, gapProbePoints(evals, discrete)...)
	if discrete {
		pts = append(pts, -1)
	}
	pts = append(pts, decadeAxisProbes(evals, resolved, discrete)...)
	kept := pts[:0]
	for _, s := range pts {
		rs := float64(n) * eps() * cmplx.Abs(s)
		near := func(k int) bool { return cmplx.Abs(s-evals[k]) <= rs+rho[k] }
		drop := slices.Contains(kept, s)
		for k := 0; k < len(evals) && !drop; k++ {
			drop = near(k)
		}
		if !drop {
			kept = append(kept, s)
		}
	}
	return kept, true
}

// eigenRoundingBounds returns the eigenvalues of A with their
// componentwise rounding bounds β = ε·|y|ᵀ|A||x|/|yᴴx|, computed for a
// zero eigenvalue too (eigenvalueRoundingTerms skips it): 0 when the
// terms are, as for a zero column of A, so a computed zero that rounding
// does move keeps its bound. False when the eigenvalues do not converge.
func eigenRoundingBounds(A *mat.Dense) ([]complex128, []float64, bool) {
	pe, ok := newPoleEigen(A)
	if !ok {
		return nil, nil, false
	}
	beta := make([]float64, len(pe.poles))
	for k := range pe.poles {
		yax, yx := pe.coupling(A, k, k)
		if yax != 0 {
			beta[k] = eps() * yax / cmplx.Abs(yx)
		}
	}
	return pe.poles, beta, true
}

// poleWindows are disks of the frequency plane.
type poleWindows struct {
	centre []complex128
	radius []float64
}

func (w poleWindows) contain(s complex128) bool {
	for i, c := range w.centre {
		if cmplx.Abs(s-c) <= w.radius[i] {
			return true
		}
	}
	return false
}

// eigenAxisProbes returns the axis points beside every eigenvalue, one set
// per conjugate pair: on the imaginary axis j·Im λ and j·|λ|; on the unit
// circle λ/|λ| (z = 1 for λ = 0) and the corner e^{jθ}, θ = min(|ln λ|, π)
// (z = −1 for λ = 0): λ = e^{(−a+jb)T} has |ln λ| = |λ_c|·T, the discrete
// form of j·|λ|. A corner nearer than √ε to z = 1 is skipped: so near its
// pole the model is not determined to √ε.
func eigenAxisProbes(evals []complex128, discrete bool) []complex128 {
	var pts []complex128
	for _, ev := range evals {
		if cmplx.IsNaN(ev) || cmplx.IsInf(ev) || imag(ev) < 0 {
			continue
		}
		if !discrete {
			pts = append(pts, complex(0, imag(ev)), complex(0, cmplx.Abs(ev)))
			continue
		}
		r := cmplx.Abs(ev)
		if r == 0 {
			pts = append(pts, 1, -1)
			continue
		}
		pts = append(pts, ev/complex(r, 0))
		switch th := cmplx.Abs(cmplx.Log(ev)); {
		case th >= math.Pi:
			pts = append(pts, -1)
		case th >= math.Sqrt(eps()):
			pts = append(pts, cmplx.Rect(1, th))
		}
	}
	return pts
}

// decadeAxisProbes returns points a decade apart across the band the
// model's data can carry. Continuous: ω from lo to max|λ|, lo = ε·max|λ|
// (the rounding floor of gapProbePoints) unless every eigenvalue is
// resolved from zero, then max(min|λ|, ε·max|λ|): an unresolved eigenvalue
// can sit anywhere below the resolution. Discrete: θ from lo to π, lo =
// max(min|λ−1|, √ε), or √ε when an eigenvalue is unresolved.
func decadeAxisProbes(evals []complex128, resolved, discrete bool) []complex128 {
	lo, hi := math.Inf(1), 0.0
	for _, ev := range evals {
		w := cmplx.Abs(ev)
		if discrete {
			w = cmplx.Abs(ev - 1)
		}
		if w > 0 && !math.IsInf(w, 0) {
			lo = math.Min(lo, w)
			hi = math.Max(hi, w)
		}
	}
	var pts []complex128
	if discrete {
		lo = math.Max(lo, math.Sqrt(eps()))
		if !resolved || math.IsInf(lo, 0) {
			lo = math.Sqrt(eps())
		}
		for th := lo; th <= math.Pi; th *= 10 {
			pts = append(pts, cmplx.Rect(1, th))
		}
		return pts
	}
	if hi == 0 {
		return nil
	}
	if !resolved {
		lo = eps() * hi
	}
	lo = math.Max(lo, eps()*hi)
	for w := lo; w <= hi; w *= 10 {
		pts = append(pts, complex(0, w))
	}
	return pts
}

// removedModeProbes returns the frequency-axis points beside the
// eigenvalues of the blocks, one set per conjugate pair: z = λ/|λ| (z = 1
// for λ = 0) on the unit circle, and on the imaginary axis both the
// nearest point j·Im λ and j·|λ|. For a real λ the nearest point is s = 0,
// while (sI−A₂₂)⁻¹ keeps its size up to |s| ≈ |λ|, beyond which a
// realization inexact in its Markov parameters (CAᵏB) shows its error;
// j·|λ| sits at that corner. False when the eigenvalues do not converge or
// are not finite.
func removedModeProbes(blocks []*mat.Dense, discrete bool) ([]complex128, bool) {
	var pts []complex128
	push := func(s complex128) {
		if !slices.Contains(pts, s) {
			pts = append(pts, s)
		}
	}
	add := func(ev complex128) bool {
		if cmplx.IsNaN(ev) || cmplx.IsInf(ev) {
			return false
		}
		if imag(ev) < 0 {
			return true
		}
		if !discrete {
			push(complex(0, imag(ev)))
			push(complex(0, cmplx.Abs(ev)))
			return true
		}
		z := complex(1, 0)
		if r := cmplx.Abs(ev); r > 0 {
			z = ev / complex(r, 0)
		}
		push(z)
		return true
	}
	for _, blk := range blocks {
		raw := blk.RawMatrix()
		switch raw.Rows {
		case 1:
			if !add(complex(raw.Data[0], 0)) {
				return nil, false
			}
		case 2:
			a, b, c, d := raw.Data[0], raw.Data[1], raw.Data[raw.Stride], raw.Data[raw.Stride+1]
			h := (a + d) / 2
			disc := (a-d)*(a-d)/4 + b*c
			ev := []complex128{complex(h+math.Sqrt(disc), 0), complex(h-math.Sqrt(disc), 0)}
			if disc < 0 {
				ev = []complex128{complex(h, math.Sqrt(-disc))}
			}
			for _, e := range ev {
				if !add(e) {
					return nil, false
				}
			}
		default:
			var eig storedEigen
			if !eig.Factorize(blk, mat.EigenNone) {
				return nil, false
			}
			for _, e := range eig.Values(nil) {
				if !add(e) {
					return nil, false
				}
			}
		}
	}
	return pts, true
}

// cgeppFactor overwrites the n×n row-major x with its partial-pivoting LU
// factors, the unit lower factor's multipliers below the diagonal, and
// records the row swaps in piv; false at an exactly zero or NaN pivot.
func cgeppFactor(x []complex128, n int, piv []int) bool {
	for k := range n {
		p, best := k, cabs1(x[k*n+k])
		for i := k + 1; i < n; i++ {
			if v := cabs1(x[i*n+k]); v > best {
				p, best = i, v
			}
		}
		if !(best > 0) || math.IsInf(best, 0) {
			return false
		}
		piv[k] = p
		if p != k {
			rk, rp := x[k*n:(k+1)*n], x[p*n:(p+1)*n]
			for j := range rk {
				rk[j], rp[j] = rp[j], rk[j]
			}
		}
		ik := crecip(x[k*n+k])
		rk := x[k*n+k+1 : (k+1)*n]
		for i := k + 1; i < n; i++ {
			f := x[i*n+k] * ik
			if f == 0 {
				continue
			}
			x[i*n+k] = f
			ri := x[i*n+k+1 : (i+1)*n]
			for j, v := range rk {
				ri[j] -= f * v
			}
		}
	}
	return true
}

// cgeppSolve overwrites the n×r row-major y with X⁻¹y for the factors of
// cgeppFactor: PX = LU, the multipliers swapped along with their rows.
func cgeppSolve(x []complex128, n int, piv []int, y []complex128, r int) {
	for k := range n {
		if p := piv[k]; p != k {
			yk, yp := y[k*r:(k+1)*r], y[p*r:(p+1)*r]
			for j := range yk {
				yk[j], yp[j] = yp[j], yk[j]
			}
		}
	}
	for k := range n {
		yk := y[k*r : (k+1)*r]
		for i := k + 1; i < n; i++ {
			if f := x[i*n+k]; f != 0 {
				yi := y[i*r : (i+1)*r]
				for j, v := range yk {
					yi[j] -= f * v
				}
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		yi := y[i*r : (i+1)*r]
		for l := i + 1; l < n; l++ {
			if f := x[i*n+l]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
		ii := crecip(x[i*n+i])
		for j := range yi {
			yi[j] *= ii
		}
	}
}

// cgeppSolveT overwrites the n×r row-major y with X⁻ᵀy for the factors of
// cgeppFactor: PX = LU gives Xᵀ = UᵀLᵀP.
func cgeppSolveT(x []complex128, n int, piv []int, y []complex128, r int) {
	for i := range n {
		yi := y[i*r : (i+1)*r]
		for l := range i {
			if f := x[l*n+i]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
		ii := crecip(x[i*n+i])
		for j := range yi {
			yi[j] *= ii
		}
	}
	for i := n - 1; i >= 0; i-- {
		yi := y[i*r : (i+1)*r]
		for l := i + 1; l < n; l++ {
			if f := x[l*n+i]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
	}
	for k := n - 1; k >= 0; k-- {
		if p := piv[k]; p != k {
			yk, yp := y[k*r:(k+1)*r], y[p*r:(p+1)*r]
			for j := range yk {
				yk[j], yp[j] = yp[j], yk[j]
			}
		}
	}
}
