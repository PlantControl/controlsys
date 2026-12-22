package controlsys

import (
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// A slow pole can stretch the capped grid past an entire fast transient.
func descriptorMissedStep(sys *System, resp *TimeResponse, run func(*System, float64) (*TimeResponse, error)) bool {
	if !sys.IsContinuous() || len(resp.T) != autoMaxSamples {
		return false
	}
	_, half, _, err := autoGridScales(sys)
	if err != nil || half*resp.T[1] <= math.Pi {
		return false
	}
	fine, err := run(sys, 5/half)
	if err != nil || fine == nil {
		return false
	}
	for i := range resp.Y.RawMatrix().Rows {
		if maxAbsSlice(resp.Y.RawRowView(i))*1e7 < maxAbsSlice(fine.Y.RawRowView(i)) {
			return true
		}
	}
	return false
}

// A good fit at the transfer-function probes need not survive iteration.
// Check small SISO reductions against the original pencil on the returned grid.
func descriptorReductionMismatch(sys *System, resp *TimeResponse, kind standardInputResponse) bool {
	p := exactLoopPolys(sys, true)
	if p == nil {
		return false
	}
	num, den := p.numZ.trim(), p.denZ.trim()
	if len(den) == 0 || len(num) > len(den) {
		return false
	}
	if len(den) == sys.n()+1 {
		// A nonzero det(E) admits the singular model only within the rank floor.
		var sv mat.SVD
		if !sv.Factorize(sys.E, mat.SVDNone) {
			return true
		}
		top := sv.Values(nil)[0]
		floor := float64(sys.n()) * (math.Nextafter(top, math.Inf(1)) - top)
		return !isFinite(floor) || !descriptorWithinRankFloor(sys.E, floor)
	}
	if len(num) > 1 && !coprimeModPrime(num, den) {
		if g := ipolyGCD(num, den); len(g) > 1 {
			// Cancel hidden unstable modes before rounding. ipolyExactQuo
			// strips the content of each polynomial independently.
			cancel := func(a ipoly) ipoly {
				q, c := ipolyExactQuo(a, g), ipolyContent(a)
				for _, v := range q {
					v.Mul(v, c)
				}
				return q
			}
			num, den = cancel(num), cancel(den)
		}
	}
	y := resp.Y.RawRowView(0)
	tol := 1e-7 * maxAbsSlice(y)
	if sys.IsContinuous() {
		a, next := descriptorMarkov(num, den, p.k, 512)
		return descriptorTaylorMismatch(a, next, resp.T, y, kind, tol)
	}
	_, next := descriptorMarkov(num, den, 0, 192)
	sum := new(big.Float).SetPrec(192)
	for i, v := range y {
		z := next(i)
		if kind == stepResponse {
			z = sum.Add(sum, z)
		}
		r, _ := z.Float64()
		if !isFinite(r) || math.Abs(r-v) > tol {
			return true
		}
	}
	return false
}

// Successive coefficients at infinity of num(2^shift s)/den(2^shift s).
// The first is feedthrough. The ring retains one denominator's history.
func descriptorMarkov(num, den ipoly, shift int, prec uint) (a []big.Float, next func(int) *big.Float) {
	m := len(den)
	lead := new(big.Float).SetPrec(prec).SetInt(den[m-1])
	coeff := func(poly ipoly) []big.Float {
		z := make([]big.Float, m)
		for i, v := range poly {
			j := m - i - 1
			x := &z[j]
			x.SetPrec(prec).SetInt(v)
			x.Quo(x, lead)
			x.SetMantExp(x, -shift*j)
		}
		return z
	}
	a = coeff(den)
	b := coeff(num)
	h := make([]big.Float, m)
	for j := range h {
		h[j].SetPrec(prec)
	}
	tmp := new(big.Float).SetPrec(prec)
	return a, func(i int) *big.Float {
		z := &h[i%m]
		if i < m {
			z.Set(&b[i])
		} else {
			z.SetInt64(0)
		}
		for j := 1; j < m && j <= i; j++ {
			z.Sub(z, tmp.Mul(&a[j], &h[(i-j)%m]))
		}
		return z
	}
}

// For continuous time the Markov coefficients are derivatives at zero.
// The impulse skips feedthrough. Use the last sample within 192 times
// the reciprocal root bound to limit cancellation in the Taylor sum.
func descriptorTaylorMismatch(a []big.Float, next func(int) *big.Float, t, y []float64, kind standardInputResponse, tol float64) bool {
	bound := 0.
	for j := 1; j < len(a); j++ {
		bound = max(bound, 2*math.Exp2(bigLog2(&a[j])/float64(j)))
	}
	i := len(y) - 1
	for i > 0 && t[i]*bound > 192 {
		i /= 2
	}
	if i <= 0 {
		return false
	}
	prec := a[0].Prec()
	time := new(big.Float).SetPrec(prec).SetFloat64(t[i])
	mul := new(big.Float).SetPrec(prec).SetInt64(1)
	sum := new(big.Float).SetPrec(prec)
	tmp := new(big.Float).SetPrec(prec)
	offset := 0
	if kind == impulseResponse {
		next(0)
		offset = 1
	}
	terms := int(4*(t[i]*bound)) + 96 + len(a)
	for j := 0; j <= terms; j++ {
		if j > 0 {
			mul.Mul(mul, time)
			mul.Quo(mul, tmp.SetInt64(int64(j)))
		}
		sum.Add(sum, tmp.Mul(mul, next(j+offset)))
	}
	r, _ := sum.Float64()
	return !isFinite(r) || math.Abs(r-y[i]) > tol
}

// descriptorWithinRankFloor reports whether σ_min(E) ≤ floor exactly:
// whether EᵀE − floor²·I, built in big.Rat from the stored entries, fails
// to be positive definite (a nonpositive pivot of its elimination).
func descriptorWithinRankFloor(E *mat.Dense, floor float64) bool {
	n, _ := E.Dims()
	f := new(big.Rat).SetFloat64(floor)
	f.Mul(f, f)
	raw := E.RawMatrix()
	e := make([]*big.Rat, n*n)
	for i := range e {
		e[i] = new(big.Rat).SetFloat64(raw.Data[i/n*raw.Stride+i%n])
	}
	g := make([][]*big.Rat, n)
	var t big.Rat
	for i := range n {
		g[i] = make([]*big.Rat, n)
		for j := range n {
			v := new(big.Rat)
			for r := range n {
				v.Add(v, t.Mul(e[r*n+i], e[r*n+j]))
			}
			if i == j {
				v.Sub(v, f)
			}
			g[i][j] = v
		}
	}
	for k := range n {
		if g[k][k].Sign() <= 0 {
			return true
		}
		for i := k + 1; i < n; i++ {
			m := new(big.Rat).Quo(g[i][k], g[k][k])
			for j := k; j < n; j++ {
				g[i][j].Sub(g[i][j], t.Mul(m, g[k][j]))
			}
		}
	}
	return false
}
