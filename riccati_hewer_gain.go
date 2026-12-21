package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// hewerGainPrecMin is the least precision of hewerGainSubstituted, which
// carries log2 of the gain's condition plus 96 bits: at 106 bits the
// Hewer gain stalled 8e-9 off the 320-bit one, at 160 it matched it.
const hewerGainPrecMin = 128

// hewerGainSubstituted returns res with K the gain of X taken two Hewer
// steps on in extended precision (extendedDare's model, E unrounded),
// starting from the gain gainMissIn measures K against, and Eig that of
// A − BK, once the second step moves K by at most newtonTol, A − BK is
// shown stable in that precision and in double-double (closedLoopStable),
// and X is within newtonTol of the iterate the new K is the gain of. X is
// kept. With reduced inputs under cheap control both the float64 pencil K
// and the double-double gain of the rounded X were off the 320-bit gain by
// up to 6e-6 and 4.7e-6, either one the worse depending on the rounding of
// X, within the gain's move under X∘(1 ± eps); the gain of the extended
// Hewer iterate was within 1e-10 of it. So K is held to the gain of its
// next iterate in this precision, not to the ddGain of the rounded X: with
// X 9.7e-11 off the 320-bit X, that ddGain was 1.2e-4 from a K within 2e-17
// of the 320-bit gain, at a tolerance of 1.7e-9.
func hewerGainSubstituted(A, B, Q, R *mat.Dense, opts *RiccatiOpts, red *reducedInputs, res *RiccatiResult) (*RiccatiResult, bool) {
	r, _, ok := hewerGain(A, B, Q, R, opts, red, res, false, false)
	return r, ok
}

// hewerGainConverged is hewerGainSubstituted with the Hewer sequence run on
// should its second step move K beyond newtonTol: K is taken at the first
// step from the second on that moves it by at most newtonTol, failing on a
// move from the third step on that does not shrink (Hewer is monotone from
// its first iterate; the first starts from the gain of X, which is not one)
// or after ceil(log2 prec) steps, enough for quadratic convergence from one
// correct bit to the whole precision. The two-step check lagged the
// sequence by a step: on cheap-control reduced inputs its moves were
// 1.7e-5, 8.1e-8, 2.7e-12, then 3e-21 (rv48 846), the third iterate
// matching the 320-bit gain where the K of X was 1.35e-5 off it (2.76e-3
// on rv49v 4080, Q(1 - 171 eps)).
func hewerGainConverged(A, B, Q, R *mat.Dense, opts *RiccatiOpts, red *reducedInputs, res *RiccatiResult) (*RiccatiResult, bool) {
	r, _, ok := hewerGain(A, B, Q, R, opts, red, res, true, false)
	return r, ok
}

// hewerSolution is hewerGainConverged run until Y converges with K. It
// returns res itself once res.X is within newtonTol and res.K within
// gainFloor of that solution, the extended Hewer fixed point certifying
// them: near a stability boundary (closed-loop margin 7.9e-11) the
// rounded Hewer gain failed stableLoop where the K of res, 4.8e-12 off,
// was stabilizing. Both moves must stay small one step on. Otherwise
// a transient dip can certify a diverging iteration. For a new K it
// replaces X and EᵀXE (xe) too unless res.X is within
// newtonTol of it, rounded once, rather than failing: res.X need not be
// within newtonTol of the solution where newtonUnproven voids its
// certificate. Under cheap control K converged within newtonTol while Y
// was still 2.8e-4 off. y is EᵀXE of the fixed point, rounded once, with
// E given, else nil: the certificate of X does not bound the EᵀXE of a
// kept X, which E carried from 3.7e-11 to 1.7e-7 off (rv48 758).
func hewerSolution(A, B, Q, R *mat.Dense, opts *RiccatiOpts, red *reducedInputs, res *RiccatiResult) (r *RiccatiResult, y *mat.Dense, ok bool) {
	r, y, ok = hewerGain(A, B, Q, R, opts, red, res, true, true)
	if ok {
		r.confirm()
	}
	return r, y, ok
}

func hewerGain(A, B, Q, R *mat.Dense, opts *RiccatiOpts, red *reducedInputs, res *RiccatiResult, converge, takeX bool) (*RiccatiResult, *mat.Dense, bool) {
	k0, cond, ok := gainIn(A, B, R, opts, red)(res.X)
	if !ok {
		return nil, nil, false
	}
	n, _ := A.Dims()
	var E *mat.Dense
	if opts != nil {
		E = opts.E
	}
	model := E
	if E != nil {
		var lu mat.LU
		lu.Factorize(E)
		if luNearSingular(&lu) {
			return nil, nil, false
		}
		cond = max(cond, lu.Cond())
	} else {
		model = eyeDense(n)
	}
	bits := math.Log2(cond)
	if red != nil && red.exact {
		// The reduced gain omits the cancellation in the null space of
		// B. Hewer solves with the full R + BᵀXB and must resolve R.
		if spread := 2*math.Log2(red.sigma) + math.Log2(maxAbsDense(res.X)) - math.Log2(maxAbsDense(R)); spread > bits {
			bits = spread
		}
	}
	prec := uint(min(extendedPrecMax, max(hewerGainPrecMin, math.Ceil(bits)+96)))
	d := extendedDare{A: A, B: B, Q: Q, R: R, S: crossTerm(opts), E: model}
	sol, ok := d.model(prec, nil)
	if !ok {
		return nil, nil, false
	}
	steps := 2
	if converge {
		steps = int(math.Ceil(math.Log2(float64(prec))))
	}
	k, y, last := xFrom(k0, prec), xMat{}, math.Inf(1)
	for i := 0; ; i++ {
		if i == steps {
			return nil, nil, false
		}
		yPrev := y
		if y, ok = sol.hewer(k); !ok {
			return nil, nil, false
		}
		k1, ok := d.gain(sol, y)
		if !ok {
			return nil, nil, false
		}
		prev := k
		k = k1
		if i == 0 {
			continue
		}
		move := xRel(k, prev)
		if move <= newtonTol {
			if !takeX || xRel(y, yPrev) <= newtonTol {
				break
			}
			last = move
			continue
		}
		if !converge || i >= 2 && !(move < last) {
			return nil, nil, false
		}
		last = move
	}
	if takeX {
		y1, ok := sol.hewer(k)
		if !ok || !(xRel(y1, y) <= newtonTol) {
			return nil, nil, false
		}
		k1, ok := d.gain(sol, y1)
		if !ok || !(xRel(k1, k) <= newtonTol) {
			return nil, nil, false
		}
		y, k = y1, k1
		if x, ok := sol.xOf(y); ok && xRel(x, xFrom(res.X, prec)) <= newtonTol && xRel(xFrom(res.K, prec), k) <= gainFloor {
			return res, roundedY(y, E), true
		}
	}
	K := k.dense()
	if !stableLoop(d.closedLoop(sol, K)) {
		return nil, nil, false
	}
	eig := make([]complex128, len(res.Eig))
	if !closedLoopStable(A, B, K, E, eig) {
		return nil, nil, false
	}
	c := *res
	c.K, c.Eig = K, eig
	x, ok := sol.xOf(y)
	if !ok {
		return nil, nil, false
	}
	if takeX && !(xRel(x, xFrom(res.X, prec)) <= newtonTol) {
		c.X, c.step, c.x1 = x.dense(), 0, nil
		if E != nil {
			c.xe = roundedY(y, E)
		}
		symmetrize(c.X.RawMatrix().Data, n, n)
		c.xeStep, c.xeX, c.xeLoose = 0, 0, false
		return &c, c.xe, true
	}
	if !(xRel(x, xFrom(res.X, prec)) <= newtonTol) {
		return nil, nil, false
	}
	var Y *mat.Dense
	if takeX {
		Y = roundedY(y, E)
	}
	return &c, Y, true
}

// roundedY is y rounded once and symmetrized with E given, else nil.
func roundedY(y xMat, E *mat.Dense) *mat.Dense {
	if E == nil {
		return nil
	}
	Y := y.dense()
	n, _ := Y.Dims()
	symmetrize(Y.RawMatrix().Data, n, n)
	return Y
}
