package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// samplerHessenbergMin is the order from which Hessenberg solves at about one
// point per state cost less than GEPP.
const samplerHessenbergMin = 24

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
	// From samplerHessenbergMin states the O(n²) Hessenberg solves come first;
	// GEPP judges every point they do not show to match.
	var fastF, fastC *hessenbergSweep
	if n >= samplerHessenbergMin {
		hf, hc := rf, rc
		hf.d, hc.d = nil, nil
		fastF, fastC = newHessenbergSweepOf(hf), newHessenbergSweepOf(hc)
	}
	full, cut := newDenseSampler(rf), newDenseSampler(rc)
	pm := p * m
	g, work := make([]complex128, 2*pm), make([]float64, 2*pm)
	g, r, terms, termsR := g[:pm], g[pm:], work[:pm], work[pm:]
	matches := func() bool {
		scale := probeScale(g, r)
		for e := range g {
			if !(cmplx.Abs(g[e]-r[e]) <= tol*math.Max(scale, terms[e])) {
				return false
			}
		}
		return true
	}
	compared := false
	for _, s := range pts {
		if fastF != nil && fastF.sampleInto(s, g, terms) && fastC.sampleInto(s, r, termsR) && matches() {
			compared = true
			continue
		}
		if !full.sampleInto(s, g, terms) {
			continue
		}
		if !cut.sampleInto(s, r, termsR) || !matches() {
			return false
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
// stored scale, and weighting them broke three: the explicit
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
	yax, yx := pe.roundingTerms(A)
	for k, v := range yax {
		if v != 0 {
			beta[k] = eps() * v / yx[k]
		}
	}
	return pe.poles, beta, true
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
