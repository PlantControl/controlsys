package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"sync/atomic"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// FreqResponse's contract on a model with internal delays (PPXVDS): at the
// exact point λ (s as given; z = −p/q of a discrete FreqResponse point,
// frequencyPoint), with Δ_k = e^{−λτ_k} (z^{−τ_k} discrete) for the stored
// τ_k, the response is h = c·P⁻¹·b + D of the closed pencil of order
// q = n + N
//
//	P = [λE − A, −B2·Δ; −C2, I − D22·Δ],  b = [B; D21],  c = [C, D12·Δ],
//
// and a nil error certifies each entry ĥ within
//
//	δ = u(|c||M||P_d||M||b| + |c||M||b| + |D|),  M = P⁻¹,  u = 4(q+5)ε,
//	|P_d| = [|λ||E| + |A|, |B2||Δ|; |C2|, |D22||Δ|],
//
// FKYKOG's terms (termsCert) on the closed pencil: only stored entries get
// room; the delay loop's I, the I of a model without E, λ and Δ are exact.
// closedLFT solves P directly, without eliminating the delay channels,
// with Δ formed to a few ε (delayFactor, sampleDelayFactor), and proves
// the bound a posteriori as termsCert does, the computed Δ̂ charged to the
// residual and the output (closedDeltaErr).
//
// The states are balanced first (balancedRealization.balance on [|A|+|E|,
// B, B2; C, C2]): an exact power-of-two similarity, under which the terms,
// the identities and the pencil's singularity are unchanged, while the
// certificate's bounds on |M| tighten.
//
// For a w-free model (C2 = D21 = D22 = 0) the response is the delay-free
// core's FreqResponse (lftCore). A delay-free descriptor model takes this
// certificate at N = 0, its points left open retried in double-double
// (ddCertified).
type closedLFT struct {
	sys        *System
	n, N, q    int
	m, p       int
	e, a, b, c []float64
	d          []float64
	b2, c2     []float64
	d12, d21   []float64
	d22        []float64
	tau        []float64
	ioDelayed  []bool // p×m: channel carries an I/O delay factor
	pattern    []bool // q×q: structurally nonzero entries of P
	undriven   []bool // q×m: unknowns input j cannot reach, exactly 0
	exactD     []bool // p×m: entries reading no reached unknown, exactly D

	pt                  frequencyPoint
	kappa               complex128
	delta, coefB2       []complex128
	dUp, dLow           []float64
	deltaErr            float64
	hiErr, coefErr      float64
	deltaLo, coefB2Lo   []complex128 // the low parts of Δ̃ and q·Δ̃ (discrete)
	lu, x, r            []complex128
	piv                 []int
	rowScale, rowW      []float64
	t2Shared            []float64     // the tail on s summed over the columns
	kW, yb              []float64     // q: |κ| rounded up on state rows, 1 on loop rows; bound's buffer
	ib                  *inverseBound // the approximate-inverse tier at the point, or nil
	absT, absPd         []float64     // q×q: termwise magnitudes (κ form, identities in), data magnitudes
	absLU, absDiag      []float64
	s, sAll, t, t2, w   []float64
	h                   []complex128
	xm                  []float64
	lamUp               float64
	hErr                []float64 // p×m: output's bound on |ĥ − (c·x̂ + D)|
	bar                 []float64 // p×m: lower bound on each entry's bar where certified
	barSet              bool      // bar holds the bars of the value pointInto certified
	factored, nonFinite bool

	base   func(frequencyPoint, []complex128) error
	dcDone bool
	dcG    []complex128
	dcErr  error
}

// closedTierCounts counts how closedLFT settled each point: certified in
// double (refined where closedRefinedCount also counts it, through the
// approximate-inverse tier where closedInverseCount does), DC from DCGain,
// an exact pole (pole limit), a hard error kept from the base route, or
// unverified; for the census.
var closedPassCount, closedRefinedCount, closedInverseCount, closedDCCount, closedPoleCount, closedBaseCount, closedUnverifiedCount atomic.Int64

// closedFloatCertOff is a test-only seam, false outside tests: it treats
// every point the double certificate settles as left open.
var closedFloatCertOff bool

// errClosedUnverified is FreqResponse's failure where the closed pencil's
// solution is not certified within the rounding of the model's terms;
// errDescriptorUnverified the same at N = 0, a delay-free descriptor model.
var (
	errClosedUnverified     = fmt.Errorf("internal-delay response not certified within the rounding of the model's terms: %w", ErrAccuracyUnverified)
	errDescriptorUnverified = fmt.Errorf("descriptor response not certified within the rounding of the model's terms: %w", ErrAccuracyUnverified)
)

// lftWFree reports whether no delay channel of sys reaches the response:
// C2, D21 and D22 are zero.
func lftWFree(sys *System) bool {
	L := sys.LFT
	return L == nil || (allZeroDense(L.C2) && allZeroDense(L.D21) && allZeroDense(L.D22))
}

// lftCore returns the delay-free core of a w-free sys (its I/O delays
// kept), whose FreqResponse is sys's.
func lftCore(sys *System) (*System, bool) {
	if !lftWFree(sys) {
		return nil, false
	}
	core := *sys
	core.LFT = nil
	return &core, true
}

func newClosedLFT(sys *System) *closedLFT {
	n, m, p := sys.Dims()
	N := sys.internalDelayCount()
	if lftWFree(sys) {
		N = 0
	}
	q := n + N
	cl := &closedLFT{sys: sys, n: n, N: N, q: q, m: m, p: p}
	cl.d = rawCopy(sys.D, p, m)
	cl.b2, cl.c2, cl.d12 = make([]float64, n*N), make([]float64, N*n), make([]float64, p*N)
	cl.d21, cl.d22 = make([]float64, N*m), make([]float64, N*N)
	if N > 0 {
		L := sys.LFT
		cl.b2, cl.c2, cl.d12 = rawCopy(L.B2, n, N), rawCopy(L.C2, N, n), rawCopy(L.D12, p, N)
		cl.d21, cl.d22, cl.tau = rawCopy(L.D21, N, m), rawCopy(L.D22, N, N), L.Tau
	}
	br := newRealizationCopy(sys, n, m, p)
	mN, pN := m+N, p+N
	bb, cc := make([]float64, n*mN), make([]float64, pN*n)
	for i := range n {
		copy(bb[i*mN:i*mN+m], br.b[i*m:(i+1)*m])
		copy(bb[i*mN+m:(i+1)*mN], cl.b2[i*N:(i+1)*N])
	}
	copy(cc, br.c)
	copy(cc[p*n:], cl.c2)
	br.m, br.p, br.b, br.c, br.d = mN, pN, bb, cc, nil
	br.balance(nil)
	cl.e, cl.a = br.e, br.a
	cl.b, cl.c = make([]float64, n*m), cc[:p*n]
	for i := range n {
		copy(cl.b[i*m:(i+1)*m], bb[i*mN:i*mN+m])
		copy(cl.b2[i*N:(i+1)*N], bb[i*mN+m:(i+1)*mN])
	}
	copy(cl.c2, cc[p*n:])
	cl.ioDelayed = make([]bool, p*m)
	if delay := effectiveIODelayMatrix(sys, p, m, true); delay != nil {
		dr := delay.RawMatrix()
		for i := range p {
			for j := range m {
				cl.ioDelayed[i*m+j] = dr.Data[i*dr.Stride+j] != 0
			}
		}
	}
	cl.setStructure()
	ca := make([]complex128, 4*N+q*q+2*q*m+p*m)
	takeC := func(k int) []complex128 {
		v := ca[:k:k]
		ca = ca[k:]
		return v
	}
	cl.delta, cl.coefB2, cl.deltaLo, cl.coefB2Lo = takeC(N), takeC(N), takeC(N), takeC(N)
	cl.lu, cl.x, cl.r, cl.h = takeC(q*q), takeC(q*m), takeC(q*m), takeC(p*m)
	fa := make([]float64, 2*N+10*q+3*q*q+2*q*m+2*p*m)
	takeF := func(k int) []float64 {
		v := fa[:k:k]
		fa = fa[k:]
		return v
	}
	cl.dUp, cl.dLow = takeF(N), takeF(N)
	cl.rowScale, cl.rowW, cl.kW, cl.yb, cl.t2Shared = takeF(q), takeF(q), takeF(q), takeF(q), takeF(q)
	cl.absT, cl.absPd, cl.absLU, cl.absDiag = takeF(q*q), takeF(q*q), takeF(q*q), takeF(q)
	cl.s, cl.sAll, cl.t, cl.t2, cl.w = takeF(q*m), takeF(q), takeF(q), takeF(q), takeF(q)
	cl.xm, cl.hErr, cl.bar = takeF(q*m), takeF(p*m), takeF(p*m)
	cl.piv = make([]int, q)
	return cl
}

// setStructure sets the closed pencil's pattern and, per input j, the
// unknowns no path of the pattern reaches from b_j's nonzeros (undriven,
// as termsCert's undrivenStates): their rows hold no reached unknown and
// no right side, and P restricted to them is nonsingular wherever P is,
// so they are exactly 0, and an output reading none of the reached
// unknowns is exactly D, its δ 0.
func (cl *closedLFT) setStructure() {
	n, N, q, m, p := cl.n, cl.N, cl.q, cl.m, cl.p
	bools := make([]bool, q*q+q*m+p*m+q)
	pat, rest := bools[:q*q:q*q], bools[q*q:]
	cl.undriven, cl.exactD, rest = rest[:q*m:q*m], rest[q*m:q*m+p*m:q*m+p*m], rest[q*m+p*m:]
	reached := rest[:q:q]
	for i := range n {
		for j := range n {
			pat[i*q+j] = cl.a[i*n+j] != 0 || (cl.e != nil && cl.e[i*n+j] != 0) || (cl.e == nil && i == j)
		}
		for k := range N {
			pat[i*q+n+k] = cl.b2[i*N+k] != 0
		}
	}
	for k := range N {
		for j := range n {
			pat[(n+k)*q+j] = cl.c2[k*n+j] != 0
		}
		for l := range N {
			pat[(n+k)*q+n+l] = l == k || cl.d22[k*N+l] != 0
		}
	}
	cl.pattern = pat
	stack := make([]int, 0, q)
	for j := range m {
		clear(reached)
		stack = stack[:0]
		for i := range q {
			if cl.rhsReal(i, j) != 0 {
				reached[i] = true
				stack = append(stack, i)
			}
		}
		for len(stack) > 0 {
			k := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for i := range q {
				if !reached[i] && pat[i*q+k] {
					reached[i] = true
					stack = append(stack, i)
				}
			}
		}
		for i := range q {
			cl.undriven[i*m+j] = !reached[i]
		}
		for i := range p {
			exact := true
			for l := range n {
				exact = exact && (cl.c[i*n+l] == 0 || !reached[l])
			}
			for k := range N {
				exact = exact && (cl.d12[i*N+k] == 0 || !reached[n+k])
			}
			cl.exactD[i*m+j] = exact
		}
	}
	if N == 0 {
		cl.borderedZeros(pat)
	}
}

// borderedZeros marks exactD the entries (i, j) of a model without internal
// delay whose bordered pattern [[P, b_j], [c_i, 0]] has no perfect
// matching: its determinant is 0 for every value on the pattern, so
// c_i·P⁻¹·b_j = −det/det P = 0 wherever P is nonsingular and the entry is
// D exactly. From one maximum matching of P, the bordered pattern matches
// iff an alternating path runs from a column c_i reads to a row b_j
// drives; per j one backward search over the rows. Nothing is marked where
// P's pattern has no perfect matching, P singular at every point.
func (cl *closedLFT) borderedZeros(pat []bool) {
	n, m, p := cl.n, cl.m, cl.p
	ints := make([]int, 3*n)
	rowOf, colOf, stack := ints[:n:n], ints[n:2*n:2*n], ints[2*n:2*n:3*n]
	for k := range n {
		rowOf[k], colOf[k] = -1, -1
	}
	bools := make([]bool, 2*n)
	seen, back := bools[:n:n], bools[n:]
	var augment func(r int) bool
	augment = func(r int) bool {
		for k := range n {
			if !pat[r*n+k] || seen[k] {
				continue
			}
			seen[k] = true
			if rowOf[k] < 0 || augment(rowOf[k]) {
				rowOf[k], colOf[r] = r, k
				return true
			}
		}
		return false
	}
	for r := range n {
		clear(seen)
		if !augment(r) {
			return
		}
	}
	for j := range m {
		clear(back)
		stack = stack[:0]
		for r := range n {
			if cl.b[r*m+j] != 0 {
				back[r] = true
				stack = append(stack, r)
			}
		}
		for len(stack) > 0 {
			k := colOf[stack[len(stack)-1]]
			stack = stack[:len(stack)-1]
			for a := range n {
				if !back[a] && pat[a*n+k] {
					back[a] = true
					stack = append(stack, a)
				}
			}
		}
		for i := range p {
			if cl.exactD[i*m+j] {
				continue
			}
			matched := false
			for k, c := range cl.c[i*n : (i+1)*n] {
				if c != 0 && back[rowOf[k]] {
					matched = true
					break
				}
			}
			cl.exactD[i*m+j] = !matched
		}
	}
}

// rhsReal is entry (i, j) of b = [B; D21].
func (cl *closedLFT) rhsReal(i, j int) float64 {
	if i < cl.n {
		return cl.b[i*cl.m+j]
	}
	return cl.d21[(i-cl.n)*cl.m+j]
}

// zeroUndriven sets the unknowns of x̂ that their input cannot reach to
// their exact 0, removing the solve's roundoff fill.
func (cl *closedLFT) zeroUndriven() {
	for i, u := range cl.undriven {
		if u {
			cl.x[i] = 0
		}
	}
}

// closedDeltaErr sets the error bounds of the computed delay factors:
// deltaErr bounds |Δ̃ − Δ|/|Δ| of the factor the residuals and the output
// use, hiErr that of its rounded Δ̂ in the pencil, and coefErr that of the
// state rows' coefficient q·Δ̃. Continuous, Δ̃ = Δ̂ = delayFactor
// (delayFactorErr: 4ε on the axis, 5ε from |ωτ| = 2⁵³, 8ε off it); q·Δ̂
// is rounded, 2ε more. Discrete, Δ̃ is sampleDelayFactorDD's double-double
// z^{−k} (sampleDelayFactorDDErr), Δ̂ its rounding, ε more. A factor not
// formed so (a delay of 2⁵² samples or more, or z = 0 or not finite) is
// refused: deltaErr Inf; so is, in setPoint, a continuous Δ̂ whose
// modulus is subnormal or zero, where its relative error is unbounded.
func (cl *closedLFT) closedDeltaErr() {
	cl.coefErr = 2 * termsEps
	if cl.sys.IsContinuous() {
		cl.deltaErr = 0
		for _, tau := range cl.tau[:cl.N] {
			cl.deltaErr = max(cl.deltaErr, delayFactorErr(cl.pt.value(), tau))
		}
		cl.hiErr = cl.deltaErr
		return
	}
	kMax := 0.0
	for _, tau := range cl.tau[:cl.N] {
		k := math.Round(tau)
		if !(k >= 0 && k < 0x1p52) {
			cl.deltaErr, cl.hiErr = math.Inf(1), math.Inf(1)
			return
		}
		kMax = max(kMax, k)
	}
	if z := cl.pt.p; cl.pt.isPlain() && (z == 0 || cmplx.IsInf(z) || cmplx.IsNaN(z)) {
		cl.deltaErr, cl.hiErr = math.Inf(1), math.Inf(1)
		return
	}
	cl.deltaErr = sampleDelayFactorDDErr(kMax)
	cl.hiErr = termsEps + cl.deltaErr
	cl.coefErr = 64 * 0x1p-104
}

// sampleDelayFactorDD is z^{−d} at pt in double-double, as
// sampleDelayFactor forms it before rounding: conj(p)^{2k}/|conj(p)^{2k}|
// off the plain point, 1/zᵏ at it; ok is false where closedDeltaErr
// refuses the point.
func sampleDelayFactorDD(pt frequencyPoint, d float64) (ddComplex, bool) {
	k := math.Round(d)
	if !(k >= 0 && k < 0x1p52) {
		return ddComplex{}, false
	}
	if !pt.isPlain() {
		w := ddPowNearOne(cmplx.Conj(pt.p), uint64(2*k))
		r2 := w.re.mul(w.re).add(w.im.mul(w.im))
		h := math.Sqrt(r2.hi)
		if !(h > 0 && h <= math.MaxFloat64) {
			return ddComplex{}, false
		}
		r := dd{h, 0}.add(dd{(r2.add(ddProd(h, h).neg())).hi / (2 * h), 0})
		return ddComplex{w.re.div(r), w.im.div(r)}, true
	}
	z := pt.p
	if z == 0 || cmplx.IsInf(z) || cmplx.IsNaN(z) {
		return ddComplex{}, false
	}
	w, e := ddPowInt(z, uint64(k))
	inv := ddComplex{re: dd{1, 0}}.div(w)
	return ddComplex{inv.re.ldexp(-e), inv.im.ldexp(-e)}, true
}

// setPoint forms Δ̂ and the κ-form pencil at pt: state rows
// (pE + qA)·x + q·B2·Δ·w = −q·B, κ = −q, which is (λE − A)x − B2Δw = B
// times κ, and loop rows −C2·x + (I − D22Δ)w = D21; then factors it,
// rows scaled by powers of two. It reports false where Δ̂ or the pencil is
// not finite, or a pivot is exactly zero (factored false).
func (cl *closedLFT) setPoint(pt frequencyPoint) bool {
	cl.pt, cl.factored, cl.nonFinite, cl.ib = pt, false, true, nil
	n, N, q := cl.n, cl.N, cl.q
	s := pt.value()
	cont := cl.sys.IsContinuous()
	cl.kappa = -pt.q
	cl.closedDeltaErr()
	for k, tau := range cl.tau[:N] {
		var f, lo, c, clo complex128
		if k > 0 && tau == cl.tau[k-1] {
			f, lo, c, clo = cl.delta[k-1], cl.deltaLo[k-1], cl.coefB2[k-1], cl.coefB2Lo[k-1]
		} else if cont {
			f = delayFactor(s, tau)
			c = pt.q * f
		} else if w, ok := sampleDelayFactorDD(pt, tau); ok {
			f, lo = complex(w.re.hi, w.im.hi), complex(w.re.lo, w.im.lo)
			qw := ddComplex{re: dd{real(pt.q), 0}, im: dd{imag(pt.q), 0}}.mul(w)
			c, clo = complex(qw.re.hi, qw.im.hi), complex(qw.re.lo, qw.im.lo)
		} else {
			f = pt.sampleDelayFactor(tau)
			c = pt.q * f
		}
		if !finiteComplex(f) || !finiteComplex(lo) || !finiteComplex(c) || !finiteComplex(clo) {
			return false
		}
		cl.delta[k], cl.deltaLo[k], cl.coefB2[k], cl.coefB2Lo[k] = f, lo, c, clo
		mag := termsAbs(f)
		if cont && !(mag >= 0x1p-1022) {
			cl.deltaErr, cl.hiErr = math.Inf(1), math.Inf(1)
		}
		cl.dUp[k] = mag * (1 + cl.hiErr) * (1 + 2*termsEps)
		cl.dLow[k] = mag * (1 - cl.hiErr) * (1 - 2*termsEps)
	}
	pa, qa := cabs1(pt.p), cabs1(pt.q)
	kAbs := termsAbs(cl.kappa)
	cl.lamUp = termsAbs(pt.p) / kAbs * (1 + 4*termsEps)
	P, T, Pd := cl.lu, cl.absT, cl.absPd
	clear(P)
	clear(T)
	clear(Pd)
	for i := range n {
		row := P[i*q : (i+1)*q]
		for j := range n {
			av := cl.a[i*n+j]
			var ev float64
			if cl.e != nil {
				ev = cl.e[i*n+j]
			} else if i == j {
				ev = 1
			}
			row[j] = complex(math.FMA(real(pt.p), ev, real(pt.q)*av), math.FMA(imag(pt.p), ev, imag(pt.q)*av))
			T[i*q+j] = pa*math.Abs(ev) + qa*math.Abs(av)
			Pd[i*q+j] = math.Abs(av)
			if cl.e != nil {
				Pd[i*q+j] += cl.lamUp * math.Abs(ev)
			}
		}
		for k := range N {
			v := cl.b2[i*N+k]
			row[n+k] = cl.coefB2[k] * complex(v, 0)
			T[i*q+n+k] = qa * math.Abs(v) * cl.dUp[k]
			Pd[i*q+n+k] = math.Abs(v) * cl.dUp[k]
		}
	}
	for k := range N {
		r := n + k
		row := P[r*q : (r+1)*q]
		for j := range n {
			v := cl.c2[k*n+j]
			row[j] = complex(-v, 0)
			T[r*q+j] = math.Abs(v)
			Pd[r*q+j] = math.Abs(v)
		}
		for l := range N {
			v := cl.d22[k*N+l]
			dl := cl.delta[l]
			if l == k {
				row[n+l] = complex(math.FMA(-v, real(dl), 1), -v*imag(dl))
				T[r*q+n+l] = 1
			} else {
				row[n+l] = complex(-v, 0) * dl
			}
			T[r*q+n+l] += math.Abs(v) * cl.dUp[l]
			Pd[r*q+n+l] = math.Abs(v) * cl.dUp[l]
		}
	}
	for i := range q {
		mx := 0.0
		for _, v := range P[i*q : (i+1)*q] {
			mx = max(mx, cabs1(v))
		}
		if !(mx <= math.MaxFloat64) {
			return false
		}
		sc := 1.0
		if mx > 0 {
			_, e := math.Frexp(mx)
			sc = math.Ldexp(1, -e)
		}
		cl.rowScale[i] = sc
		cl.kW[i] = 1
		if i < n {
			cl.kW[i] = kAbs * (1 + 2*termsEps)
		}
		cl.rowW[i] = sc * cl.kW[i]
		for j := range q {
			P[i*q+j] *= complex(sc, 0)
		}
	}
	cl.nonFinite = false
	if !cLUFactor(P, cl.piv, q) {
		return false
	}
	cl.factored = true
	for i, v := range P {
		cl.absLU[i] = cabs1(v)
	}
	for i := range q {
		inv := crecip(P[i*q+i])
		cl.absLU[i*q+i] = cabs1(inv)
		cl.absDiag[i] = sqrt2 / cl.absLU[i*q+i]
	}
	return true
}

// rhs returns entry (i, j) of the κ-form right side: −q·B or D21.
func (cl *closedLFT) rhs(i, j int) complex128 {
	if i < cl.n {
		return -cl.pt.q * complex(cl.b[i*cl.m+j], 0)
	}
	return complex(cl.d21[(i-cl.n)*cl.m+j], 0)
}

// solve overwrites the unscaled κ-form q×m right side r with P̂⁻¹r.
func (cl *closedLFT) solve(r []complex128) {
	m := cl.m
	for i, sc := range cl.rowScale {
		for j := range m {
			r[i*m+j] *= complex(sc, 0)
		}
	}
	cLUSolve(cl.lu, cl.piv, r, cl.q, m)
}

// solveInto sets cl.x to the solution of the closed pencil at cl's point,
// refined where refine is set, and cl.h to its output, each entry
// rounded once. The corrections take the working-precision residual
// first; where that correction exceeds refineCondition·ε of the solution,
// as the explicit solvers decide, the pencil is ill-conditioned, as next
// to a pole of the delay loop, where a working-precision residual leaves
// ε/d, and the rest take the compensated residual against the exact Δ̃,
// up to maxRefineSteps and past it while each correction halves the last
// (refineEstimate's rule, up to closedEstimateSteps): a step cap does not
// decide a certified value. Otherwise the first correction stands; the
// certificate's row test refines further where it fails.
func (cl *closedLFT) solveInto(refine bool) {
	q, m := cl.q, cl.m
	for i := range q {
		for j := range m {
			cl.x[i*m+j] = cl.rhs(i, j)
		}
	}
	cl.solve(cl.x)
	cl.zeroUndriven()
	compensated := false
	prev := math.Inf(1)
	for step := 0; refine && step < closedEstimateSteps; step++ {
		d, x := cl.refineWith(compensated)
		if d <= termsEps*x {
			break
		}
		if step == 0 {
			if d <= refineCondition*termsEps*x {
				break
			}
			compensated = true
		} else if step >= maxRefineSteps && !(d < prev/2) {
			break
		}
		prev = d
	}
	cl.output()
}

// refineEstimate refines an uncertified solution further while the
// corrections contract, and reports whether they fell to refineCondition·ε
// of the solution: where they stall above it, as where the closed pencil's
// condition nears 1/ε, the solve has no correct digits to offer.
func (cl *closedLFT) refineEstimate() bool {
	prev := math.Inf(1)
	for range closedEstimateSteps {
		d, x := cl.refineStep()
		cl.output()
		if d <= termsEps*x {
			return true
		}
		if !(d < prev/2) {
			return d <= refineCondition*termsEps*x
		}
		prev = d
	}
	return false
}

// closedEstimateSteps bounds refineEstimate's corrections.
const closedEstimateSteps = 30

// refineStep applies one correction against the exact κ-form pencil,
// residual compensated, and returns its largest entry and the solution's.
func (cl *closedLFT) refineStep() (dMax, xMax float64) {
	return cl.refineWith(true)
}

// refineWith is refineStep with the residual compensated, or in working
// precision term by term (residualRowPlain) where compensated is false.
func (cl *closedLFT) refineWith(compensated bool) (dMax, xMax float64) {
	q, m := cl.q, cl.m
	for j := range m {
		for i := range q {
			switch {
			case compensated:
				cl.r[i*m+j], _ = cl.residualRow(i, j)
			case cl.N == 0:
				cl.r[i*m+j] = cl.residualStateRow(i, j)
			default:
				cl.r[i*m+j], _, _ = cl.residualRowPlain(i, cl.x, m, j, cl.rhs(i, j))
			}
		}
	}
	cl.solve(cl.r)
	for i, v := range cl.r {
		if cl.undriven[i] {
			continue
		}
		cl.x[i] += v
		dMax = max(dMax, cabs1(v))
		xMax = max(xMax, cabs1(cl.x[i]))
	}
	return dMax, xMax
}

// residualStateRow is residualRowPlain's residual at N = 0, without its
// magnitude sums.
func (cl *closedLFT) residualStateRow(i, j int) complex128 {
	n, m, x := cl.n, cl.m, cl.x
	var ex, ax complex128
	if cl.e == nil {
		ex = x[i*m+j]
	} else {
		for l, v := range cl.e[i*n : (i+1)*n] {
			if v != 0 {
				xv := x[l*m+j]
				ex += complex(v*real(xv), v*imag(xv))
			}
		}
	}
	for l, v := range cl.a[i*n : (i+1)*n] {
		if v != 0 {
			xv := x[l*m+j]
			ax += complex(v*real(xv), v*imag(xv))
		}
	}
	r := cl.rhs(i, j)
	r -= cl.pt.p * ex
	r -= cl.pt.q * ax
	return r
}

// residualRow returns row i, column j, of rhs − P̂x against the exact
// κ-form pencil with Δ̂, in compensated arithmetic, and e bounding the
// distance of that exact residual from the sums' unrounded s + c, as
// pencilResidualRow: each group's inner sum of real × complex products is
// within dot2Err(nnz) of its exact value, enters the outer sum through
// its coefficient (p, q, q·Δ̂_k or Δ̂_l), and the outer sum of at most
// 2 + 4G products per part adds dot2Err(2 + 4G) of their moduli; every
// rounding into the subnormal range at most 2⁻¹⁰⁷⁴ more. A row whose
// every term is zero has the exact residual 0.
func (cl *closedLFT) residualRow(i, j int) (r complex128, e float64) {
	return cl.residualRowOf(i, cl.x, cl.m, j, cl.rhs(i, j))
}

// residualRowOf is residualRow for column j of the q×m x (entry (l, j) at
// x[l*m+j]) with right side b.
func (cl *closedLFT) residualRowOf(i int, x []complex128, m, j int, b complex128) (r complex128, e float64) {
	n, N := cl.n, cl.N
	var acc closedRowSum
	acc.live = b != 0
	acc.res.re.add(real(b))
	acc.res.im.add(imag(b))
	acc.outer += cabs1(b)
	if i < n {
		var ex, ax compensatedComplex
		var emag, amag float64
		ek, ak := 0, 0
		if cl.e == nil {
			ex.re.s, ex.im.s = real(x[i*m+j]), imag(x[i*m+j])
			acc.live = acc.live || x[i*m+j] != 0
		} else {
			for l, v := range cl.e[i*n : (i+1)*n] {
				if v != 0 {
					ex.addProd(complex(v, 0), x[l*m+j])
					emag += math.Abs(v) * cabs1(x[l*m+j])
					ek++
				}
			}
		}
		for l, v := range cl.a[i*n : (i+1)*n] {
			if v != 0 {
				ax.addProd(complex(v, 0), x[l*m+j])
				amag += math.Abs(v) * cabs1(x[l*m+j])
				ak++
			}
		}
		acc.group(-cl.pt.p, &ex, emag, ek)
		acc.group(-cl.pt.q, &ax, amag, ak)
		for k := range N {
			v := cl.b2[i*N+k]
			if v == 0 {
				continue
			}
			var bw compensatedComplex
			bw.addProd(complex(v, 0), x[(n+k)*m+j])
			mag := math.Abs(v) * cabs1(x[(n+k)*m+j])
			acc.group(-cl.coefB2[k], &bw, mag, 1)
			if lo := cl.coefB2Lo[k]; lo != 0 {
				acc.group(-lo, &bw, mag, 1)
			}
		}
	} else {
		k := i - n
		var cx compensatedComplex
		var cmag float64
		ck := 0
		for l, v := range cl.c2[k*n : (k+1)*n] {
			if v != 0 {
				cx.addProd(complex(v, 0), x[l*m+j])
				cmag += math.Abs(v) * cabs1(x[l*m+j])
				ck++
			}
		}
		acc.group(1, &cx, cmag, ck)
		wk := x[i*m+j]
		acc.live = acc.live || wk != 0
		acc.res.re.add(-real(wk))
		acc.res.im.add(-imag(wk))
		acc.outer += cabs1(wk)
		for l := range N {
			v := cl.d22[k*N+l]
			if v == 0 {
				continue
			}
			var dw compensatedComplex
			dw.addProd(complex(v, 0), x[(n+l)*m+j])
			mag := math.Abs(v) * cabs1(x[(n+l)*m+j])
			acc.group(cl.delta[l], &dw, mag, 1)
			if lo := cl.deltaLo[l]; lo != 0 {
				acc.group(lo, &dw, mag, 1)
			}
		}
	}
	if !acc.live {
		return 0, 0
	}
	e = (dot2Err(3+4*acc.groups)*acc.outer+acc.innerErr)*(1+float64(acc.nnz+16)*termsEps) +
		(float64(4*acc.nnz)*max(acc.maxCoef, 1)+64)*0x1p-1074
	return complex(acc.res.re.value(), acc.res.im.value()), e
}

// residualRowPlain is residualRowOf in working precision: r = b − P̂x
// against the exact κ-form pencil with Δ̃, each group's inner sum of real
// × complex products formed plainly and scaled by its coefficient, with S
// the sum of the moduli (|·|₁) of every product and of b, and k the
// number of products and coefficient scalings. Each part of r is a sum of
// at most k + 2 rounded products and sums of those terms, so |r − r̂| ≤
// γ_{k+5}·S ≤ (k+5)(ε/2)·S (termsCert's tier: Higham's γ with u = ε/2,
// kε < 1 here), subnormal results aside, which rows' compensated retry
// covers.
func (cl *closedLFT) residualRowPlain(i int, x []complex128, m, j int, b complex128) (r complex128, S float64, k int) {
	n, N := cl.n, cl.N
	r = b
	S = cabs1(b)
	add := func(coef, inner complex128, mag float64, terms int) {
		r -= coef * inner
		S += cabs1(coef) * mag
		k += terms + 2
	}
	if i < n {
		var ex, ax complex128
		var emag, amag float64
		ek, ak := 0, 0
		if cl.e == nil {
			ex = x[i*m+j]
			emag = cabs1(ex)
		} else {
			for l, v := range cl.e[i*n : (i+1)*n] {
				if v != 0 {
					xv := x[l*m+j]
					ex += complex(v*real(xv), v*imag(xv))
					emag += math.Abs(v) * cabs1(xv)
					ek++
				}
			}
		}
		for l, v := range cl.a[i*n : (i+1)*n] {
			if v != 0 {
				xv := x[l*m+j]
				ax += complex(v*real(xv), v*imag(xv))
				amag += math.Abs(v) * cabs1(xv)
				ak++
			}
		}
		add(cl.pt.p, ex, emag, ek)
		add(cl.pt.q, ax, amag, ak)
		for kk := range N {
			v := cl.b2[i*N+kk]
			if v == 0 {
				continue
			}
			xv := x[(n+kk)*m+j]
			bw := complex(v*real(xv), v*imag(xv))
			mag := math.Abs(v) * cabs1(xv)
			add(cl.coefB2[kk], bw, mag, 1)
			if lo := cl.coefB2Lo[kk]; lo != 0 {
				add(lo, bw, mag, 1)
			}
		}
		return r, S, k
	}
	kk := i - n
	var cx complex128
	var cmag float64
	ck := 0
	for l, v := range cl.c2[kk*n : (kk+1)*n] {
		if v != 0 {
			xv := x[l*m+j]
			cx += complex(v*real(xv), v*imag(xv))
			cmag += math.Abs(v) * cabs1(xv)
			ck++
		}
	}
	add(-1, cx, cmag, ck)
	r -= x[i*m+j]
	S += cabs1(x[i*m+j])
	k++
	for l := range N {
		v := cl.d22[kk*N+l]
		if v == 0 {
			continue
		}
		xv := x[(n+l)*m+j]
		dw := complex(v*real(xv), v*imag(xv))
		mag := math.Abs(v) * cabs1(xv)
		add(-cl.delta[l], dw, mag, 1)
		if lo := cl.deltaLo[l]; lo != 0 {
			add(-lo, dw, mag, 1)
		}
	}
	return r, S, k
}

// closedRowSum accumulates residualRowOf's outer sum and its error terms.
type closedRowSum struct {
	res                      compensatedComplex
	outer, innerErr, maxCoef float64
	groups, nnz              int
	live                     bool
}

// group adds coef times the unrounded inner sum of k products of moduli
// summing to mag.
func (a *closedRowSum) group(coef complex128, inner *compensatedComplex, mag float64, k int) {
	a.live = a.live || mag != 0
	a.res.addScaled(coef, *inner)
	ca := cabs1(coef)
	a.outer += ca * (math.Abs(inner.re.s) + math.Abs(inner.re.c) + math.Abs(inner.im.s) + math.Abs(inner.im.c))
	a.innerErr += ca * dot2Err(k) * mag
	a.maxCoef = max(a.maxCoef, ca)
	a.groups++
	a.nnz += k
}

// output sets cl.h = c·x̂ + D with Δ̂, each entry rounded once, and
// cl.hErr to a bound on its distance from the exact sum with Δ̂: the
// compensated sum's own bound plus the final rounding, ε/2 per part.
func (cl *closedLFT) output() {
	for i := range cl.p {
		for j := range cl.m {
			v, e := cl.outputSum(i, j, 0)
			h := complex(v.re.value(), v.im.value())
			cl.h[i*cl.m+j] = h
			cl.hErr[i*cl.m+j] = e + termsEps/2*cabs1(h)*(1+2*termsEps)
		}
	}
}

// outputSum returns c_i·x̂_j + D_ij − h as an unrounded compensated sum
// and a bound on its distance from the exact value with Δ̂ (as
// residualRow).
func (cl *closedLFT) outputSum(i, j int, h complex128) (v compensatedComplex, e float64) {
	n, N, m := cl.n, cl.N, cl.m
	x := cl.x
	d := cl.d[i*m+j]
	v.re.add(d)
	v.re.add(-real(h))
	v.im.add(-imag(h))
	var cx compensatedComplex
	var cmag float64
	ck := 0
	for l, c := range cl.c[i*n : (i+1)*n] {
		if c != 0 {
			cx.addProd(complex(c, 0), x[l*m+j])
			cmag += math.Abs(c) * cabs1(x[l*m+j])
			ck++
		}
	}
	v.addScaled(1, cx)
	outer := math.Abs(d) + cabs1(h) + math.Abs(cx.re.s) + math.Abs(cx.re.c) + math.Abs(cx.im.s) + math.Abs(cx.im.c)
	innerErr := dot2Err(ck) * cmag
	groups, nnz := 1, ck
	live := d != 0 || h != 0 || cmag != 0
	for k := range N {
		c := cl.d12[i*N+k]
		if c == 0 {
			continue
		}
		var dw compensatedComplex
		dw.addProd(complex(c, 0), x[(n+k)*m+j])
		v.addScaled(cl.delta[k], dw)
		ca := cabs1(cl.delta[k])
		if lo := cl.deltaLo[k]; lo != 0 {
			v.addScaled(lo, dw)
			ca += cabs1(lo)
			groups++
		}
		outer += ca * (math.Abs(dw.re.s) + math.Abs(dw.re.c) + math.Abs(dw.im.s) + math.Abs(dw.im.c))
		innerErr += ca * dot2Err(1) * math.Abs(c) * cabs1(x[(n+k)*m+j])
		live = live || x[(n+k)*m+j] != 0
		groups++
		nnz++
	}
	if !live {
		return v, 0
	}
	e = (dot2Err(5+4*groups)*outer+innerErr)*(1+float64(nnz+16)*termsEps) +
		(float64(4*nnz)*max(cabs1Max(cl.delta), 1)+64)*0x1p-1074
	return v, e
}

// rawCopy returns the rows×cols src row-major, zeros for a nil or empty src.
func rawCopy(src *mat.Dense, rows, cols int) []float64 {
	dst := make([]float64, rows*cols)
	if src != nil && !src.IsEmpty() && rows > 0 && cols > 0 {
		r := src.RawMatrix()
		copyStrided(dst, cols, r.Data, r.Stride, rows, cols)
	}
	return dst
}

func cabs1Max(v []complex128) float64 {
	mx := 0.0
	for _, x := range v {
		mx = max(mx, cabs1(x))
	}
	return mx
}

// deltaCharge bounds, for row i (κ form) and column j, |P(Δ) − P(Δ̂)|·|x̂|:
// the computed coefficients q·Δ̂_k and Δ̂_l against the exact q·Δ_k, Δ_l.
func (cl *closedLFT) deltaCharge(i, j int) float64 {
	return cl.deltaChargeOf(i, cl.xm, cl.m, j)
}

// deltaChargeOf is deltaCharge for the moduli xm of column j of a q×m
// unknown.
func (cl *closedLFT) deltaChargeOf(i int, xm []float64, m, j int) float64 {
	n, N := cl.n, cl.N
	if N == 0 {
		return 0
	}
	var c float64
	if i < n {
		f := (cl.deltaErr + cl.coefErr) * cabs1(cl.pt.q)
		for k := range N {
			if v := cl.b2[i*N+k]; v != 0 {
				c += f * cl.dUp[k] * math.Abs(v) * xm[(n+k)*m+j]
			}
		}
	} else {
		k := i - n
		for l := range N {
			if v := cl.d22[k*N+l]; v != 0 {
				c += cl.deltaErr * cl.dUp[l] * math.Abs(v) * xm[(n+l)*m+j]
			}
		}
	}
	return c * (1 + 2*float64(N+2)*termsEps)
}

// rows reports whether column j passes termsCert's row test against the
// exact closed pencil, |rᵢ| ≤ θ'sᵢ with s = |P_d||x̂| + |b| (identities
// exact, no room), and returns θ' ≤ θ = u/2. A row passes first on its
// working-precision residual plus that residual's rounding bound
// (residualRowPlain); a row that fails it is formed again in compensated
// arithmetic (residualRow), as termsCert's rows. Δ̂ is charged
// (deltaCharge), and state rows are divided by |κ|.
func (cl *closedLFT) rows(j int) (ok bool, thetaR float64) {
	q, m := cl.q, cl.m
	theta := termsU(q) / 2
	for k := range q {
		cl.xm[k*m+j] = termsAbs(cl.x[k*m+j])
	}
	kLow := termsAbs(cl.kappa) * (1 - 2*termsEps)
	for i := range q {
		s := 0.0
		for l, a := range cl.absPd[i*q : (i+1)*q] {
			if a != 0 {
				s += a * cl.xm[l*m+j]
			}
		}
		if i < cl.n {
			s += math.Abs(cl.b[i*m+j])
		} else {
			s += math.Abs(cl.d21[(i-cl.n)*m+j])
		}
		s *= 1 + 2*float64(q+2)*termsEps
		cl.s[j*q+i] = s
		charge := cl.deltaCharge(i, j)
		rp, S, k := cl.residualRowPlain(i, cl.x, m, j, cl.rhs(i, j))
		rb := (termsAbs(rp)+float64(k+5)*termsEps/2*S)*(1+2*termsEps) + charge
		if i < cl.n {
			rb /= kLow
		}
		if !(rb <= theta*s) {
			rc, e := cl.residualRow(i, j)
			rb = termsAbs(rc)*(1+4*termsEps)*(1+2*termsEps) + e*(1+4*termsEps) + charge
			if i < cl.n {
				rb /= kLow
			}
		}
		if !(rb <= theta*s) {
			return false, 0
		}
		if rb > 0 {
			thetaR = max(thetaR, rb/s*(1+2*termsEps))
		}
	}
	return true, thetaR
}

// nsolve overwrites the nonnegative y with M(Û)⁻¹M(L̂)⁻¹Πy for the
// factors of the scaled κ-form pencil, an upper bound on |F⁻¹|y.
func (cl *closedLFT) nsolve(y []float64) {
	q, a := cl.q, cl.absLU
	for k, pk := range cl.piv {
		if pk != k {
			y[k], y[pk] = y[pk], y[k]
		}
	}
	for k := range q {
		yk := y[k]
		if yk == 0 {
			continue
		}
		for i := k + 1; i < q; i++ {
			y[i] += a[i*q+k] * yk
		}
	}
	for i := q - 1; i >= 0; i-- {
		row := a[i*q : (i+1)*q]
		v := y[i]
		for k := i + 1; k < q; k++ {
			v += row[k] * y[k]
		}
		y[i] = v * row[i]
	}
}

// factorError sets dst to an upper bound on |ΔF|y, F = Π⁻¹L̂Û = S·P + ΔF,
// P the exact κ-form pencil with Δ̂ and S the row scaling: complex GEPP's
// γ·Π⁻¹|L̂||Û|y, γ = (2q+4)ε, plus the entries' rounding and Δ̂'s error,
// at most (closedDeltaErr + 4ε) of their terms' moduli (absT) each.
func (cl *closedLFT) factorError(dst, y []float64) {
	q, a := cl.q, cl.absLU
	for i := range q {
		row := a[i*q : (i+1)*q]
		v := y[i] * cl.absDiag[i]
		for k := i + 1; k < q; k++ {
			v += row[k] * y[k]
		}
		dst[i] = v
	}
	for i := q - 1; i > 0; i-- {
		v := dst[i]
		for k, l := range a[i*q : i*q+i] {
			v += l * dst[k]
		}
		dst[i] = v
	}
	for k := q - 1; k >= 0; k-- {
		if pk := cl.piv[k]; pk != k {
			dst[k], dst[pk] = dst[pk], dst[k]
		}
	}
	g := float64(2*q+4) * termsEps
	f := (cl.hiErr + 4*termsEps) * (1 + 2*float64(q)*termsEps)
	for i := range q {
		var t float64
		for l, v := range cl.absT[i*q : (i+1)*q] {
			t += v * y[l]
		}
		dst[i] = dst[i]*g + f*cl.rowScale[i]*t
	}
}

// upper overwrites the nonnegative y with an upper bound on |M|y, M the
// exact closed pencil's inverse in κ-normalized rows, M = (S·P_κ)⁻¹·S·K:
// y ← S|K|y, then termsCert's comparison step (comparisonUpper); false
// where the q check fails.
func (cl *closedLFT) upper(y []float64) bool {
	for i, w := range cl.rowW {
		y[i] *= w
	}
	cl.nsolve(y)
	cl.factorError(cl.w, y)
	cl.nsolve(cl.w)
	qq := 0.0
	for i, v := range y {
		if cl.w[i] == 0 {
			continue
		}
		if !(v > 0) {
			return false
		}
		qq = max(qq, cl.w[i]/v)
	}
	qq *= 1 + 8*float64(cl.q)*termsEps
	if !(qq < 1) {
		return false
	}
	f := 1 / (1 - qq) * (1 + 2*termsEps)
	for i := range y {
		y[i] *= f
		if !(y[i] <= math.MaxFloat64) {
			return false
		}
	}
	return true
}

// tail sets cl.t2 to an upper bound on |M||P_d||M|sAll (termsCert step 2);
// certify retries a failing column with its own s alone.
func (cl *closedLFT) tail() bool {
	q := cl.q
	copy(cl.t, cl.sAll)
	if !cl.bound(cl.t) {
		return false
	}
	for i := range q {
		var v float64
		for k, a := range cl.absPd[i*q : (i+1)*q] {
			v += a * cl.t[k]
		}
		cl.t2[i] = v * (1 + float64(q)*termsEps)
	}
	return cl.bound(cl.t2)
}

// bound is upper, or with the approximate-inverse tier set the entrywise
// smaller of its bound and the tier's, |Y|(I − R̄)⁻¹|K|y (termsCert's
// minUpper).
func (cl *closedLFT) bound(y []float64) bool {
	if cl.ib == nil {
		return cl.upper(y)
	}
	yb := cl.yb
	for i, v := range y {
		yb[i] = v * cl.kW[i]
	}
	okA := cl.upper(y)
	if !cl.ib.upper(yb) {
		return okA
	}
	for i, v := range yb {
		if !okA || v < y[i] {
			y[i] = v
		}
	}
	return true
}

// inverseTier is termsCert's approximate-inverse tier (inverseBound) on
// the κ-form closed pencil P_κ at cl's point: Y ≈ P_κ⁻¹ from the factors,
// R̄ ≥ |I − P_κY| from each column's compensated residual against the
// exact pencil (residualRowOf), Δ̂ charged; nil where R̄v ≤ qv has no
// q < 1/2. The true M = P_κ⁻¹K, K = diag(κ on state rows, 1).
func (cl *closedLFT) inverseTier() *inverseBound {
	q := cl.q
	y := make([]complex128, q*q)
	for i := range q {
		y[i*q+i] = 1
	}
	for i, sc := range cl.rowScale {
		for j := range q {
			y[i*q+j] *= complex(sc, 0)
		}
	}
	cLUSolve(cl.lu, cl.piv, y, q, q)
	ib := &inverseBound{n: q, rbar: make([]float64, q*q), yUp: make([]float64, q*q), mLow: make([]float64, q*q),
		w: make([]float64, q), z: make([]float64, q), r1: make([]float64, q)}
	ym := make([]float64, q*q)
	for i, v := range y {
		ib.yUp[i] = cabs1(v)
		ym[i] = termsAbs(v)
		if !(ib.yUp[i] <= math.MaxFloat64) {
			return nil
		}
	}
	for l := range q {
		for i := range q {
			var b complex128
			if i == l {
				b = 1
			}
			rc, e := cl.residualRowOf(i, y, q, l, b)
			ib.rbar[i*q+l] = termsAbs(rc)*(1+4*termsEps)*(1+2*termsEps) + e*(1+4*termsEps) + cl.deltaChargeOf(i, ym, q, l)
		}
	}
	if !ib.weigh() {
		return nil
	}
	ib.setLow(y)
	return ib
}

// xLow is the inverse tier's lower bound on entry (i, j)'s X =
// |c_i||M||P_d||M||b_j| + |c_i||M||b_j|, Mlow·|K| for |M|, rounded down,
// |Δ| and |λ| taken low.
func (cl *closedLFT) xLow(i, j int) float64 {
	n, N, q := cl.n, cl.N, cl.q
	ib := cl.ib
	r1, w, z := ib.r1, ib.w, ib.z
	clear(r1)
	add := func(l int, c float64) {
		if c == 0 {
			return
		}
		for k, v := range ib.mLow[l*q : (l+1)*q] {
			r1[k] += c * v
		}
	}
	for l, c := range cl.c[i*n : (i+1)*n] {
		add(l, math.Abs(c))
	}
	for k := range N {
		add(n+k, math.Abs(cl.d12[i*N+k])*cl.dLow[k])
	}
	kLow := termsAbs(cl.kappa) * (1 - 2*termsEps)
	for k := range n {
		r1[k] *= kLow
	}
	clear(w)
	for k, v := range r1 {
		if v == 0 {
			continue
		}
		for l, a := range cl.absPd[k*q : (k+1)*q] {
			w[l] += v * a
		}
	}
	clear(z)
	for k, v := range w {
		if v == 0 {
			continue
		}
		for l, a := range ib.mLow[k*q : (k+1)*q] {
			z[l] += v * a
		}
	}
	var x float64
	for l := range q {
		zl := z[l]
		if l < n {
			zl *= kLow
		}
		x += (zl + r1[l]) * math.Abs(cl.rhsReal(l, j))
	}
	return x * (1 - 8*float64(q)*termsEps) * (1 - 2*cl.hiErr - 16*termsEps)
}

// outputOK reports whether entry (i, j) of cl.h passes termsCert's steps
// 4–5 with θ': o + T₂ ≤ (u − θ')·(L − T₂)/(1 + θ') + u|D|, o the output's
// own rounding plus Δ̂'s and an I/O factor's charge, |c| = [|C|, |D12||Δ|]
// rounded up in T₂ and down in L.
func (cl *closedLFT) outputOK(i, j int, theta float64) bool {
	n, N, m := cl.n, cl.N, cl.m
	u := termsU(cl.q)
	grow := 1 + 8*float64(cl.q)*termsEps
	h := cl.h[i*m+j]
	o := cl.hErr[i*m+j]
	var l, ct float64
	for k, c := range cl.c[i*n : (i+1)*n] {
		if c != 0 {
			ac := math.Abs(c)
			l += ac * cl.xm[k*m+j]
			ct += ac * cl.t2[k]
		}
	}
	for k := range N {
		c := math.Abs(cl.d12[i*N+k])
		if c == 0 {
			continue
		}
		l += c * cl.dLow[k] * cl.xm[(n+k)*m+j]
		ct += c * cl.dUp[k] * cl.t2[n+k]
		o += cl.deltaErr * c * cl.dUp[k] * cl.xm[(n+k)*m+j]
	}
	if cl.ioDelayed[i*m+j] {
		o += cl.ioCharge(cl.pt, i, j, h)
	}
	t2 := theta * theta * ct * grow
	if !(o <= math.MaxFloat64 && t2 <= math.MaxFloat64) {
		return false
	}
	d := math.Abs(cl.d[i*m+j])
	lo := max(l*(1-2*float64(cl.q)*termsEps)-t2, 0) / (1 + theta)
	if cl.ib != nil {
		lo = max(lo, cl.xLow(i, j))
	}
	bar := ((u-theta)*lo + u*d) * (1 - 4*termsEps)
	cl.bar[i*m+j] = bar
	return o+t2 <= bar
}

func (cl *closedLFT) ioCharge(pt frequencyPoint, i, j int, h complex128) float64 {
	if h == 0 {
		return 0
	}
	rel, abs := ioDelayCharge(cl.sys, pt, i, j)
	return rel*termsAbs(h) + abs
}

// Even a structurally exact feedthrough still uses a rounded delay factor.
// For a normal product the absolute rounding allowance fits 2ε.
// Products outside the normal range are checked separately.
func (cl *closedLFT) feedthroughOK(pt frequencyPoint, i, j int) bool {
	k := i*cl.m + j
	if !cl.ioDelayed[k] || cl.d[k] == 0 {
		return true
	}
	rel, _ := ioDelayCharge(cl.sys, pt, i, j)
	return rel+2*termsEps <= termsU(cl.q)*(1-4*termsEps)
}

// certify runs the closed-pencil certificate on cl.x and cl.h.
func (cl *closedLFT) certify() (rowsOK, ok bool) {
	q, m := cl.q, cl.m
	clear(cl.sAll)
	thetaR := 0.0
	for j := range m {
		ok, th := cl.rows(j)
		if !ok {
			return false, false
		}
		thetaR = max(thetaR, th)
		for i, v := range cl.s[j*q : (j+1)*q] {
			cl.sAll[i] += v
		}
	}
	shared := cl.tail()
	if shared {
		copy(cl.t2Shared, cl.t2)
	}
	for j := range m {
		if shared {
			copy(cl.t2, cl.t2Shared)
			if cl.columnOK(j, thetaR) {
				continue
			}
		}
		copy(cl.sAll, cl.s[j*q:(j+1)*q])
		if !cl.tail() || !cl.columnOK(j, thetaR) {
			return true, false
		}
	}
	return true, true
}

// columnOK reports whether every entry of column j passes outputOK with
// the tail formed. The row test having proved the pencil regular, an
// exactD entry needs only the charge for its I/O delay factor.
func (cl *closedLFT) columnOK(j int, theta float64) bool {
	for i := range cl.p {
		if cl.exactD[i*cl.m+j] {
			if !cl.feedthroughOK(cl.pt, i, j) {
				return false
			}
			cl.h[i*cl.m+j] = complex(cl.d[i*cl.m+j], 0)
			continue
		}
		if !cl.outputOK(i, j, theta) {
			return false
		}
	}
	return true
}

// certified solves and certifies the closed pencil at pt into dst,
// refining further where only the row test fails. It reports whether dst
// holds a value (the pencil formed and factored) and whether it is
// certified.
func (cl *closedLFT) certified(pt frequencyPoint, dst []complex128) (value, ok bool) {
	if !cl.setPoint(pt) {
		return false, false
	}
	cl.solveInto(true)
	copy(dst, cl.h)
	if !finiteComplexSlice(dst) {
		return true, false
	}
	rowsOK, ok := cl.certify()
	refined := false
	for step := 0; !rowsOK && step < maxRefineSteps; step++ {
		cl.refineStep()
		cl.output()
		rowsOK, ok = cl.certify()
		refined = true
	}
	if !ok && rowsOK {
		if cl.ib = cl.inverseTier(); cl.ib != nil {
			_, ok = cl.certify()
			if ok {
				closedInverseCount.Add(1)
			}
		}
	}
	copy(dst, cl.h)
	if ok && refined {
		closedRefinedCount.Add(1)
	}
	return true, ok
}

func finiteComplexSlice(v []complex128) bool {
	for _, x := range v {
		if !finiteComplex(x) {
			return false
		}
	}
	return true
}

// valueAt is the closed pencil's uncertified response at pt, for the pole
// limit's samples; it fails where the pencil is not finite or singular.
func (cl *closedLFT) valueAt(pt frequencyPoint, dst []complex128) error {
	if !cl.setPoint(pt) {
		return errSingularPencil
	}
	cl.solveInto(true)
	copy(dst, cl.h)
	return finiteResponse(dst)
}

// baseInto is the route FreqResponse took before PPXVDS, the open-loop
// H with the delays closed (pointEval), with the pole limit; it keeps that
// route's errors where Δ̂ is not finite, and gives the estimate where
// DCGain has none.
func (cl *closedLFT) baseInto(pt frequencyPoint, dst []complex128) error {
	if cl.base == nil {
		cl.base = newFrequencyEvaluator(cl.sys).pointEval()
	}
	return evalWithPoleLimit(cl.base, cl.sys, pt, dst)
}

// pointInto sets dst to the response at pt without I/O delays and reports
// whether it is DCGain's (to which no I/O factor applies, each being 1
// there). At DC (s = 0, z = 1) it is DCGain's value and error where DCGain
// returns a value; where DCGain returns ErrSingularTransform and no value
// (I − D22 singular), base's estimate with errClosedUnverified (user
// decision, PPXVDS); any other DCGain error is returned. Elsewhere it is
// the certified closed-pencil response, at N = 0 also where its
// double-double retry certifies it (ddCertified); at an exactly singular
// closed pencil (exactPoleAt) the pole limit (for a descriptor,
// errOffDCSingular asks descriptorPoint for it); otherwise, with errClosedUnverified,
// the closed pencil's value where its refinement converges
// (refineEstimate), else base's, else the closed pencil's. A point where Δ̂ or the pencil
// is not finite, or s is infinite, keeps base's value and error.
func (cl *closedLFT) pointInto(pt frequencyPoint, dst []complex128) (dc bool, err error) {
	cl.barSet = false
	if cl.m == 0 || cl.p == 0 {
		return false, nil
	}
	s := pt.value()
	if !finiteComplex(s) {
		closedBaseCount.Add(1)
		return false, cl.baseInto(pt, dst)
	}
	if s == dcPoint(cl.sys) {
		return true, cl.dcInto(pt, dst)
	}
	value, ok := cl.certified(pt, dst)
	if ok && !closedFloatCertOff {
		closedPassCount.Add(1)
		cl.barSet = true
		return false, nil
	}
	if cl.nonFinite {
		closedBaseCount.Add(1)
		return false, cl.baseInto(pt, dst)
	}
	if cl.ddCertified(pt, dst) {
		closedDDCount.Add(1)
		cl.barSet = true
		return false, nil
	}
	if cl.exactPoleAt(pt) {
		closedPoleCount.Add(1)
		if !cl.sys.HasInternalDelay() {
			return false, errOffDCSingular
		}
		return false, evalWithPoleLimit(func(at frequencyPoint, d []complex128) error {
			if at == pt {
				return errSingularPencil
			}
			return cl.valueAt(at, d)
		}, cl.sys, pt, dst)
	}
	closedUnverifiedCount.Add(1)
	if value && cl.refineEstimate() && finiteComplexSlice(cl.h) {
		copy(dst, cl.h)
		return false, cl.unverified()
	}
	if cl.baseInto(pt, dst) == nil {
		return false, cl.unverified()
	}
	for i := range dst {
		dst[i] = complex(math.NaN(), math.NaN())
		if value {
			dst[i] = cl.h[i]
		}
	}
	return false, cl.unverified()
}

// belowRange is belowRange for a delay-free descriptor's response dst,
// certified by pointInto: an exactD entry, written as D, is the exact
// response, an entry the certificate passed is proved under a normal bar,
// and a delayed entry is checked before its factor can amplify a rounding
// error. A small exact solve can prove a cancellation the pattern missed.
func (cl *closedLFT) belowRange(pt frequencyPoint, dst []complex128) bool {
	var proof tinyResponseProof
	for k, v := range dst {
		if !subnormalModulus(v) || cl.exactD[k] && v == complex(cl.d[k], 0) {
			continue
		}
		delayed := cl.ioDelayed[k]
		switch {
		case (v != 0 || !delayed) && cl.barSet && cl.bar[k] >= 0x1p-1022:
		case proof.matches(cl.sys, pt, k/cl.m, k%cl.m, v):
		default:
			return true
		}
	}
	return false
}

// unverified is pointInto's error at a point it does not certify.
func (cl *closedLFT) unverified() error {
	if cl.N == 0 {
		return errDescriptorUnverified
	}
	return errClosedUnverified
}

// dcInto is pointInto at DC.
func (cl *closedLFT) dcInto(pt frequencyPoint, dst []complex128) error {
	closedDCCount.Add(1)
	if !cl.dcDone {
		cl.dcDone = true
		g, err := cl.sys.DCGain()
		cl.dcErr = err
		if g != nil {
			cl.dcG = make([]complex128, cl.p*cl.m)
			raw := g.RawMatrix()
			for i := range cl.p {
				for j := range cl.m {
					cl.dcG[i*cl.m+j] = complex(raw.Data[i*raw.Stride+j], 0)
				}
			}
		}
	}
	if cl.dcG != nil {
		copy(dst, cl.dcG)
		return cl.dcErr
	}
	if !errors.Is(cl.dcErr, ErrSingularTransform) && !errors.Is(cl.dcErr, ErrAccuracyUnverified) {
		return cl.dcErr
	}
	if cl.baseInto(pt, dst) != nil {
		for i := range dst {
			dst[i] = complex(math.NaN(), math.NaN())
		}
	}
	return fmt.Errorf("at DC, where %v: %w", cl.dcErr, errClosedUnverified)
}

// exactPoleAt reports whether the closed pencil at pt is shown exactly
// singular: a diagonal block of its block-triangular form (tarjanBlocks of
// its pattern) that holds no delay channel, of order up to
// exactDetMaxOrder, whose pE + qA is exactly singular. A block holding a
// delay channel has a transcendental Δ (continuous) and is not decided;
// with float s and τ such a pencil is singular only where it is so
// identically in Δ (Lindemann–Weierstrass), which the delay-free blocks
// cover.
func (cl *closedLFT) exactPoleAt(pt frequencyPoint) bool {
	n, q := cl.n, cl.q
	if n == 0 {
		return false
	}
	pat := blas64.General{Rows: q, Cols: q, Stride: q, Data: make([]float64, q*q)}
	for i, nz := range cl.pattern {
		if nz {
			pat.Data[i] = 1
		}
	}
	for _, block := range tarjanBlocks(pat, q) {
		if len(block) > exactDetMaxOrder {
			continue
		}
		delay := false
		for _, v := range block {
			delay = delay || v >= n
		}
		if !delay && exactPencilBlockSingular(cl.e, cl.a, n, block, pt) {
			return true
		}
	}
	return false
}

// exactPencilBlockSingular reports whether pE + qA (E nil for the
// identity) restricted to rows and columns block is exactly singular: its
// real embedding [[Re, −Im], [Im, Re]], scaled to integers, has a zero
// determinant (bareissSolve), a nonzero one modulo a prime deciding
// nonsingular first (exactNonsingularModP).
func exactPencilBlockSingular(e, a []float64, n int, block []int, pt frequencyPoint) bool {
	k := len(block)
	ev := func(i, j int) float64 {
		if e != nil {
			return e[block[i]*n+block[j]]
		}
		if i == j {
			return 1
		}
		return 0
	}
	av := func(i, j int) float64 { return a[block[i]*n+block[j]] }
	minExp := func(vals ...float64) int {
		mn := math.MaxInt
		for _, v := range vals {
			if v != 0 {
				_, x := math.Frexp(v)
				mn = min(mn, x)
			}
		}
		return mn
	}
	var data []float64
	for i := range k {
		for j := range k {
			data = append(data, ev(i, j), av(i, j))
		}
	}
	ed := minExp(data...)
	ep := minExp(real(pt.p), imag(pt.p), real(pt.q), imag(pt.q))
	if ed == math.MaxInt || ep == math.MaxInt {
		return ed == math.MaxInt
	}
	toInt := func(v float64, e0 int) *big.Int {
		x := new(big.Int)
		if v == 0 {
			return x
		}
		f, e := math.Frexp(v)
		x.SetInt64(int64(math.Ldexp(f, 53)))
		return x.Lsh(x, uint(e-e0))
	}
	pr, pi := toInt(real(pt.p), ep), toInt(imag(pt.p), ep)
	qr, qi := toInt(real(pt.q), ep), toInt(imag(pt.q), ep)
	k2 := 2 * k
	emb := make([]*big.Int, k2*k2)
	for i := range emb {
		emb[i] = new(big.Int)
	}
	t := new(big.Int)
	for i := range k {
		for j := range k {
			ei, ai := toInt(ev(i, j), ed), toInt(av(i, j), ed)
			re := new(big.Int).Mul(pr, ei)
			re.Add(re, t.Mul(qr, ai))
			im := new(big.Int).Mul(pi, ei)
			im.Add(im, t.Mul(qi, ai))
			emb[i*k2+j].Set(re)
			emb[(k+i)*k2+k+j].Set(re)
			emb[i*k2+k+j].Neg(im)
			emb[(k+i)*k2+j].Set(im)
		}
	}
	if exactNonsingularModP(emb, k2, k2) {
		return false
	}
	_, ok := bareissSolve(emb, nil, k2, 0, t)
	return !ok
}

// lftResponse is FreqResponse of a model with internal delays: the
// core's where no delay channel reaches the response, else each
// ω by closedLFT.pointInto with the I/O delay factors, every point filled
// and the first unverified ω named, as sweepInto; any other error fails
// the sweep.
func (e frequencyEvaluator) lftResponse(ctx context.Context, omega []float64, pointwise bool) (*FreqResponseMatrix, error) {
	if core, ok := lftCore(e.sys); ok {
		ce := newFrequencyEvaluator(core)
		if pointwise {
			return ce.responsePointwise(omega)
		}
		return ce.response(ctx, omega)
	}
	pm := e.p * e.m
	data := make([]complex128, len(omega)*pm)
	delay := effectiveIODelayMatrix(e.sys, e.p, e.m, true)
	cl := newClosedLFT(e.sys)
	var unverified error
	for k, w := range omega {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pt := e.pointAt(w)
		dst := data[k*pm : (k+1)*pm]
		dc, err := cl.pointInto(pt, dst)
		if err != nil {
			if !errors.Is(err, ErrAccuracyUnverified) {
				return nil, atFrequency(w, err)
			}
			if unverified == nil {
				unverified = fmt.Errorf("at ω = %g: %w", w, err)
			}
		}
		if !dc && delay != nil {
			warning, derr := applyIODelayMatrixChecked(e.sys, pt, dst, e.p, e.m, delay)
			if derr != nil {
				return nil, atFrequency(w, derr)
			}
			if warning != nil && unverified == nil {
				unverified = sweepPointErr(w, warning)
			}
		}
	}
	return e.matrix(data, omega), unverified
}

// lftEval is EvalFr of a model with internal delays: lftResponse's point
// evaluation at s, the core's where no delay channel reaches the
// response; ErrAccuracyUnverified keeps the value.
func (e frequencyEvaluator) lftEval(s complex128) ([][]complex128, error) {
	if core, ok := lftCore(e.sys); ok {
		return newFrequencyEvaluator(core).eval(s)
	}
	return e.lftEvalAt(pointAt(s))
}

// lftEvalAt is lftEval at the point pt, as lftResponse evaluates it.
func (e frequencyEvaluator) lftEvalAt(pt frequencyPoint) ([][]complex128, error) {
	data := make([]complex128, e.p*e.m)
	dc, err := newClosedLFT(e.sys).pointInto(pt, data)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		if errors.Is(err, errStateUnderflow) || errors.Is(err, errPoleUnresolved) {
			err = fmt.Errorf("at s = %v: %w", pt.value(), err)
		}
		return nil, err
	}
	if !dc {
		warning, derr := applyIODelayChecked(e.sys, pt, data, e.p, e.m)
		if derr != nil {
			return nil, derr
		}
		if err == nil {
			err = warning
		}
	}
	return complexFlatToGrid(data, e.p, e.m), err
}
