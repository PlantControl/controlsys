package controlsys

import "math/big"

// exactNyquistZeros counts unstable finite closed-loop poles of a small
// delay-free descriptor with exactly singular E. A zero Routh pivot leaves
// the verdict to the contour, including any actual boundary singularity.
func exactNyquistZeros(sys *System) (int, bool) {
	n, _, _ := sys.Dims()
	N := n + 2
	if N > exactPencilMaxStates+1 || sys.HasDelay() || sys.LFT != nil || !exactDetIsZero(sys.E.RawMatrix()) {
		return 0, false
	}
	cl, err := closedLoopPencil(sys)
	if err != nil {
		return 0, false
	}
	l, m, ok := integerPencil(cl.E.RawMatrix().Data, cl.A.RawMatrix().Data)
	if !ok || !exactPencilWithinBudget(l, m, N) {
		return 0, false
	}
	p := exactDetPoly(l, m, N, n)
	if len(p) == 0 {
		return 0, false
	}
	if sys.IsDiscrete() {
		q := make(ipoly, len(p))
		for i, c := range p {
			q[i] = c.Num()
		}
		q = ipolyBilinear(q, len(q)-1)
		if len(q) != len(p) { // z = −1 maps to infinity.
			return 0, false
		}
		for i, c := range q {
			p[i].SetInt(c)
		}
	}

	// Interleave two consecutive Routh rows in the ascending coefficients.
	// Each elimination overwrites the older row and drops its first entry.
	var ratio, term big.Rat
	count := 0
	for i := len(p) - 1; i > 0; i-- {
		if p[i-1].Sign() == 0 {
			return 0, false
		}
		ratio.Quo(p[i], p[i-1])
		if ratio.Sign() < 0 {
			count++
		}
		for j := i - 2; j > 0; j -= 2 {
			p[j].Sub(p[j], term.Mul(&ratio, p[j-1]))
		}
	}
	return count, true
}
