package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
)

// balancedRealization is (E, A, B, C, D) after an exact power-of-two state
// scaling, the shared starting point of the frequency solvers. e is nil for
// explicit models.
type balancedRealization struct {
	n, m, p int
	e       []float64 // Ê = D⁻¹ED
	a       []float64 // Â = D⁻¹AD
	b       []float64 // B̂ = D⁻¹B
	c       []float64 // Ĉ = CD
	d       []float64
	dStride int
}

func newBalancedRealization(sys *System, n, m, p int) balancedRealization {
	br := newRealizationCopy(sys, n, m, p)
	br.balance(nil)
	return br
}

// ioWeights returns the powers of two with which |B| and |C| enter
// balance's row and column sums (ioBalanceWeights).
func (br *balancedRealization) ioWeights() (wB, wC float64) {
	n := br.n
	ref := 0.0
	for i := range n {
		for j := range n {
			if i == j {
				continue
			}
			ref = math.Max(ref, math.Abs(br.a[i*n+j]))
			if br.e != nil {
				ref = math.Max(ref, math.Abs(br.e[i*n+j]))
			}
		}
	}
	return ioBalanceWeights(ref, maxAbsSlice(br.b), maxAbsSlice(br.c))
}

func maxAbsSlice(v []float64) float64 {
	mx := 0.0
	for _, x := range v {
		mx = math.Max(mx, math.Abs(x))
	}
	return mx
}

// ioBalanceWeights returns 2^−kB and 2^−kC: kB ≥ 0 is the binary exponent
// of bMax = max|B| less that of ref, the largest off-diagonal |A| or |E|
// (the sums balancing skips the diagonal), floored at 0, kC likewise for
// cMax. Balancing [A B; C 0] is not invariant to the scale of B and C: with
// B or C far above A's scale, as after I/O or time scaling, their sums
// dominate, the scaling distorts Â, and the resolution ρ = nε‖Â‖ that
// Reduce's pole windows read is inflated (newReduceBalancedRealization). Weighing
// B and C down to A's scale makes the scaling invariant to scaling B or C
// up, or A down, by a power of two once they are at or above A's scale; a
// B or C below A's scale is never weighed up, so models with B and C in
// scale balance as before. B̂ and Ĉ keep their stored scale.
func ioBalanceWeights(ref, bMax, cMax float64) (wB, wC float64) {
	if ref == 0 || !isFinite(ref) {
		return 1, 1
	}
	_, eA := math.Frexp(ref)
	w := func(mx float64) float64 {
		if mx == 0 || !isFinite(mx) {
			return 1
		}
		_, ev := math.Frexp(mx)
		return math.Ldexp(1, -max(0, min(1022, ev-eA)))
	}
	return w(bMax), w(cMax)
}

// finite reports whether every realization entry is finite.
func (br *balancedRealization) finite() bool {
	if !finiteSlice(br.a) || !finiteSlice(br.b) || !finiteSlice(br.c) || br.e != nil && !finiteSlice(br.e) {
		return false
	}
	if br.d == nil {
		return true
	}
	for i := range br.p {
		if !finiteSlice(br.d[i*br.dStride : i*br.dStride+br.m]) {
			return false
		}
	}
	return true
}

// newRealizationCopy copies the realization into one fresh buffer, unscaled.
func newRealizationCopy(sys *System, n, m, p int) balancedRealization {
	f := make([]float64, n*n+n*m+p*n)
	br := balancedRealization{n: n, m: m, p: p, a: f[: n*n : n*n], b: f[n*n : n*n+n*m : n*n+n*m], c: f[n*n+n*m:]}
	if sys.D != nil {
		raw := sys.D.RawMatrix()
		br.d, br.dStride = raw.Data, raw.Stride
	}
	if n == 0 {
		return br
	}
	a := sys.A.RawMatrix()
	copyStrided(br.a, n, a.Data, a.Stride, n, n)
	if sys.E != nil {
		e := sys.E.RawMatrix()
		br.e = make([]float64, n*n)
		copyStrided(br.e, n, e.Data, e.Stride, n, n)
	}
	if m > 0 {
		b := sys.B.RawMatrix()
		copyStrided(br.b, m, b.Data, b.Stride, n, m)
	}
	if p > 0 {
		c := sys.C.RawMatrix()
		copyStrided(br.c, n, c.Data, c.Stride, p, n)
	}
	return br
}

// balancedDense evaluates each frequency by GEPP on sÊ-Â; per point it
// costs O(n³) and beats the Hessenberg sweep for small n. GEPP is
// componentwise backward stable relative to the pivoted rows, and the
// pencil entries are rounded: next to a lightly damped pole at distance d
// the slow mode keeps only about ε/d relative accuracy. A pivot below
// 1/refineCondition of the pencil scale flags such a point, and so does a
// response entry that elimination or back substitution may have lost to
// cancellation (outputCancels); refine reuses the LU factors and, unless the first
// correction against the exact pencil (pencilResidual) shows the solution
// already accurate, refines with them.
type balancedDense struct {
	balancedRealization
	lastA  []int // last structural nonzero column in each row of sÊ-Â
	last   []int
	pencil []complex128
	inv    []complex128
	x      []complex128   // row-major n×m
	piv    []int          // evalInto's row interchanges, for refine
	r      []complex128   // row-major n×m, refine's residual
	pt     frequencyPoint // the point evalInto last factored, for refine
	tol    float64
	// decoupled is decoupledPairs, on first use.
	decoupled []bool
	// nonFinite marks a NaN or Inf realization entry.
	nonFinite bool
}

// refineCondition is the error amplification, relative to ε, above which
// the frequency solvers refine against the exact pencil: balancedDense
// checks points whose smallest GEPP pivot is below 1/refineCondition of the
// pencil scale, and both solvers refine when the first correction exceeds
// refineCondition·ε relative.
const refineCondition = 1e3

func newBalancedDense(sys *System, n, m, p int) *balancedDense {
	return newBalancedDenseOf(newBalancedRealization(sys, n, m, p))
}

// newBalancedDenseOf takes ownership of the balanced realization br.
func newBalancedDenseOf(br balancedRealization) *balancedDense {
	n, m := br.n, br.m
	c := make([]complex128, n*n+n+2*n*m)
	bd := &balancedDense{
		balancedRealization: br,
		pencil:              c[: n*n : n*n],
		inv:                 c[n*n : n*n+n : n*n+n],
		x:                   c[n*n+n : n*n+n+n*m : n*n+n+n*m],
		r:                   c[n*n+n+n*m:],
	}
	idx := make([]int, 3*n)
	bd.lastA, bd.last, bd.piv = idx[:n:n], idx[n:2*n:2*n], idx[2*n:]
	for i := range n {
		last := n - 1
		for last > i && bd.a[i*n+last] == 0 && (bd.e == nil || bd.e[i*n+last] == 0) {
			last--
		}
		bd.lastA[i] = last
	}
	bd.nonFinite = !br.finite()
	return bd
}

// fillPencil sets bd.pencil to sÊ-Â and returns the scale of its entries.
func (bd *balancedDense) fillPencil(s complex128) float64 {
	a, n := bd.pencil, bd.n
	maxAbs, sScale := 0.0, cabs1(s)
	if bd.e == nil {
		for i, v := range bd.a {
			a[i] = complex(-v, 0)
			maxAbs = max(maxAbs, math.Abs(v))
		}
		for i := range n {
			a[i*n+i] += s
		}
		return maxAbs + sScale
	}
	maxE := 0.0
	for i, v := range bd.a {
		e := bd.e[i]
		// Fused: near a pole zÊ-Â is far smaller than zÊ, and a
		// rounded product would cost ε|zÊ|/|zÊ-Â| relative accuracy.
		a[i] = complex(math.FMA(real(s), e, -v), imag(s)*e)
		maxAbs = max(maxAbs, math.Abs(v))
		maxE = max(maxE, math.Abs(e))
	}
	return maxAbs + sScale*maxE
}

// fillPencilAt sets bd.pencil to a matrix M and returns the scale of its
// entries and c with (sÊ-Â)⁻¹ = c·M⁻¹: sI-Â with exact-point diagonal
// shifts for explicit models, and pÊ+qÂ, c = −q, for descriptor models.
func (bd *balancedDense) fillPencilAt(pt frequencyPoint) (float64, complex128) {
	a, n := bd.pencil, bd.n
	maxAbs := 0.0
	if bd.e == nil {
		for i, v := range bd.a {
			a[i] = complex(-v, 0)
			maxAbs = max(maxAbs, math.Abs(v))
		}
		for i := range n {
			a[i*n+i] = pt.shift(bd.a[i*n+i])
		}
		return maxAbs + cabs1(pt.p), 1
	}
	pr, pi := real(pt.p), imag(pt.p)
	maxE := 0.0
	for i, v := range bd.a {
		e := bd.e[i]
		// With q = −conj(p), pe+qa = pr(e−a) + j·pi(e+a): near a pole e−a
		// is small, and a rounded product qr·a would cost ε|a|/|e−a|
		// relative accuracy.
		a[i] = complex(pr*(e-v), pi*(e+v))
		maxAbs = max(maxAbs, math.Abs(v))
		maxE = max(maxE, math.Abs(e))
	}
	return cabs1(pt.q)*maxAbs + cabs1(pt.p)*maxE, pt.scale()
}

func (bd *balancedDense) evalInto(pt frequencyPoint, dst []complex128) error {
	n, m, p := bd.n, bd.m, bd.p
	if bd.nonFinite || cmplx.IsNaN(pt.value()) {
		return errNonFinitePencil
	}
	if n == 0 {
		copyRealMatrixToComplex(dst, bd.d, bd.dStride, p, m)
		return nil
	}
	a, x, inv := bd.pencil, bd.x, bd.inv
	scale, gs := 0.0, complex(1, 0)
	if pt.isPlain() {
		scale = bd.fillPencil(pt.value())
	} else {
		scale, gs = bd.fillPencilAt(pt)
	}
	for i, v := range bd.b {
		x[i] = complex(v, 0)
	}
	tol := float64(n) * scale * eps()
	if tol == 0 {
		tol = 1e-15
	}
	bd.pt, bd.tol = pt, tol
	refineBelow, refine := max(scale/refineCondition, tol), false

	// last[i] bounds the nonzeros of row i, so banded and block-triangular
	// models skip their structural zeros in elimination and substitution.
	last := bd.last
	copy(last, bd.lastA)
	for k := range n {
		piv, best := k, cabs1(a[k*n+k])
		for i := k + 1; i < n; i++ {
			if v := cabs1(a[i*n+k]); v > best {
				piv, best = i, v
			}
		}
		if best < refineBelow {
			if best < bd.tol {
				return errSingularPencil
			}
			refine = true
		}
		bd.piv[k] = piv
		if piv != k {
			rk, rp := a[k*n:(k+1)*n], a[piv*n:(piv+1)*n]
			for j := range rk {
				rk[j], rp[j] = rp[j], rk[j]
			}
			xk, xp := x[k*m:(k+1)*m], x[piv*m:(piv+1)*m]
			for j := range xk {
				xk[j], xp[j] = xp[j], xk[j]
			}
			last[k], last[piv] = last[piv], last[k]
		}
		ik := crecip(a[k*n+k])
		inv[k] = ik
		lk := last[k]
		rk := a[k*n+k+1 : k*n+lk+1]
		for i := k + 1; i < n; i++ {
			f := a[i*n+k] * ik
			if f == 0 {
				continue
			}
			a[i*n+k] = f
			ri := a[i*n+k+1 : i*n+lk+1]
			ri = ri[:len(rk)]
			for j, v := range rk {
				ri[j] -= f * v
			}
			for j := range m {
				x[i*m+j] -= f * x[k*m+j]
			}
			last[i] = max(last[i], lk)
		}
	}
	for i := n - 1; i >= 0; i-- {
		ui := a[i*n+i+1 : i*n+last[i]+1]
		for j := range m {
			xs := x[i*m+j:]
			var re, im float64
			for k, u := range ui {
				w := xs[(k+1)*m]
				re += real(u)*real(w) - imag(u)*imag(w)
				im += real(u)*imag(w) + imag(u)*real(w)
			}
			x[i*m+j] = (x[i*m+j] - complex(re, im)) * inv[i]
		}
	}
	refine = refine || bd.stateSpread() > 1e5
	// A correction carries the same normwise error as the solve, so states too
	// far below the largest do not converge by refinement.
	if refine && (!bd.refine() || bd.stateSpread()*refineCondition*eps() > 1 && !bd.outputsVerified()) {
		if bd.ddLoopResponseInto(pt, nil, dst) {
			return nil
		}
		return errSingularPencil
	}

	for row := range p {
		cr := bd.c[row*n : (row+1)*n]
		out := dst[row*m : (row+1)*m]
		for j := range out {
			var re, im float64
			for k, c := range cr {
				v := x[k*m+j]
				re += c * real(v)
				im += c * imag(v)
			}
			if gs != 1 {
				g := complex(re, im) * gs
				re, im = real(g), imag(g)
			}
			if bd.d != nil {
				re += bd.d[row*bd.dStride+j]
			}
			out[j] = complex(re, im)
		}
	}
	return finiteResponse(dst)
}

// stateSpread is the largest ratio, over the response entries, of the largest
// state of the column to those the entry reads, which the normwise error of
// GEPP may have swamped.
func (bd *balancedDense) stateSpread() float64 {
	n, m, x := bd.n, bd.m, bd.x
	spread := 0.0
	for j := range m {
		xMax := 0.0
		for k := range n {
			xMax = max(xMax, cabs1(x[k*m+j]))
		}
		for i := range bd.p {
			var w, cMax float64
			for k, c := range bd.c[i*n : (i+1)*n] {
				w += math.Abs(c) * cabs1(x[k*m+j])
				cMax = max(cMax, math.Abs(c))
			}
			switch {
			case w > 0:
				spread = max(spread, cMax*xMax/w)
			case cMax*xMax > 0:
				if bd.decoupled == nil {
					bd.decoupled = bd.decoupledPairs()
				}
				if !bd.decoupled[i*m+j] {
					return math.Inf(1)
				}
			}
		}
	}
	return spread
}

// refine improves bd.x against the exact pencil at pt, M = (pÊ + qÂ)/κ with
// κ = −q for the explicit sI − Â of a non-plain point and 1 otherwise, with
// the factors evalInto left in bd.pencil and bd.piv. It reports whether the
// last correction is within refineCondition·ε of every response entry.
func (bd *balancedDense) refine() bool {
	pt, n, m, x, r := bd.pt, bd.n, bd.m, bd.x, bd.r
	kappa := complex(1, 0)
	if !pt.isPlain() && bd.e == nil {
		kappa = pt.scale()
	}
	ik := crecip(kappa)
	for range maxRefineSteps {
		for j := range m {
			pencilResidual(r[j:], x[j:], m, bd.a, bd.e, n, bd.b[j:], m, n, pt.p, pt.q, kappa)
		}
		for i := range r {
			r[i] *= ik
		}
		cLUSolve(bd.pencil, bd.piv, r, n, m)
		done := outputConverged(bd.c, bd.c, r, x, nil, n, m, bd.p, m, 1, refineCondition*eps())
		for i, v := range r {
			x[i] += v
		}
		if done {
			return true
		}
	}
	return false
}

// outputsVerified reports whether the exact residual r of bd.x leaves every
// response entry within refineCondition·ε: the error of entry (i, j) is zᵢᵀrⱼ
// with Mᵀzᵢ = cᵢ, so its bound Σₖ|zₖᵢ||rₖⱼ| sees only the states that reach
// output i, unlike a correction M⁻¹r swamped by the largest state.
func (bd *balancedDense) outputsVerified() bool {
	pt, n, m, p, x, r := bd.pt, bd.n, bd.m, bd.p, bd.x, bd.r
	kappa := complex(1, 0)
	if !pt.isPlain() && bd.e == nil {
		kappa = pt.scale()
	}
	for j := range m {
		pencilResidual(r[j:], x[j:], m, bd.a, bd.e, n, bd.b[j:], m, n, pt.p, pt.q, kappa)
	}
	ik := crecip(kappa)
	z := make([]complex128, n)
	for i := range p {
		c := bd.c[i*n : (i+1)*n]
		for k, v := range c {
			z[k] = complex(v, 0)
		}
		for k := range n {
			z[k] *= bd.inv[k]
			caxpy(-z[k], bd.pencil[k*n+k+1:(k+1)*n], z[k+1:])
		}
		for k := n - 1; k > 0; k-- {
			caxpy(-z[k], bd.pencil[k*n:k*n+k], z[:k])
		}
		for k := n - 1; k >= 0; k-- {
			z[k], z[bd.piv[k]] = z[bd.piv[k]], z[k]
		}
		for j := range m {
			var e, w float64
			for k := range n {
				e += cabs1(z[k]) * cabs1(r[k*m+j]*ik)
				w += math.Abs(c[k]) * cabs1(x[k*m+j])
			}
			if w == 0 && bd.decoupled != nil && bd.decoupled[i*m+j] {
				continue
			}
			// Below 2^-900 a term of r may have underflowed.
			if w < 0x1p-900 || !(e <= refineCondition*eps()*w) {
				return false
			}
		}
	}
	return true
}

// outputConverged reports whether the correction d is within tol of x in
// every response entry, weighted by the output rows: Σₖ|cdᵢₖ||dₖⱼ| ≤
// tol·Σₖ|cxᵢₖ||xₖⱼ|. A normwise test would pass a correction that is tiny
// against ‖x‖ but not against the few states an output reads. cd and cx are
// row-major p×n; entry (k, j) of d and x is at k·ks + j·js. Entries that skip
// marks at i*m+j are not tested.
func outputConverged(cd, cx []float64, d, x []complex128, skip []bool, n, m, p, ks, js int, tol float64) bool {
	for j := range m {
		for i := range p {
			if skip != nil && skip[i*m+j] {
				continue
			}
			rd, rx := cd[i*n:(i+1)*n], cx[i*n:(i+1)*n]
			var wd, wx float64
			for k := range n {
				wd += math.Abs(rd[k]) * cabs1(d[k*ks+j*js])
				wx += math.Abs(rx[k]) * cabs1(x[k*ks+j*js])
			}
			if !(wd <= tol*wx) {
				return false
			}
		}
	}
	return true
}

// hessenbergSweep evaluates C(sI-A)^{-1}B + D over many frequencies after one
// orthogonal reduction Â = Q H Qᵀ of the balanced realization (Laub 1981).
// Each point costs an O(n²) Hessenberg factorization and O(n²m) solves. The
// reduction alone is only normwise backward stable: it mixes a slow decoupled
// mode's row with fast rows, so the slow pole is recovered only to ε‖Â‖.
// Iterative refinement against Â itself (Skeel) restores componentwise
// stability; one step normally suffices.
type hessenbergSweep struct {
	balancedRealization
	q    []float64
	h    []float64
	off  []float64 // Â with a zero diagonal
	work []float64 // 4n, for realMulCols
	bt   []float64 // QᵀB̂
	ct   []float64 // ĈQ
	// ctw bounds |ĈQ| with its reduction error, nε‖ĉᵢ‖₁ per row: a
	// normwise backward error that swamps the entries a graded Ĉ cancels in.
	ctw     []float64
	hMax    float64
	u       []complex128
	inv     []complex128
	shift   []complex128 // s-âᵢᵢ at the current point
	mult    []complex128
	swapped []bool
	y       []complex128 // column-major n×m, Hessenberg coordinates
	x       []complex128 // column-major n×m, balanced coordinates
	r       []complex128 // column-major n×m
	// decoupled marks at i*m+j an output i that reads no state input j drives.
	// Q mixes such exact zeros with the rest.
	decoupled []bool
	// nonFinite marks a NaN or Inf realization entry.
	nonFinite bool
	dense     *balancedDense // the retry of unconverged points, built on first use
}

func newHessenbergSweep(sys *System, n, m, p int) *hessenbergSweep {
	return newHessenbergSweepOf(newBalancedRealization(sys, n, m, p))
}

// newHessenbergSweepOf takes ownership of the explicit balanced realization br.
func newHessenbergSweepOf(br balancedRealization) *hessenbergSweep {
	n, m, p := br.n, br.m, br.p
	nn := n * n
	f := make([]float64, 3*nn+4*n+n*m+2*p*n)
	c := make([]complex128, nn+3*n+3*n*m)
	take := func(k int) []float64 {
		out := f[:k:k]
		f = f[k:]
		return out
	}
	ctake := func(k int) []complex128 {
		out := c[:k:k]
		c = c[k:]
		return out
	}
	hs := &hessenbergSweep{balancedRealization: br}
	hs.off, hs.work = take(nn), take(4*n)
	hs.q, hs.h, hs.bt, hs.ct, hs.ctw = take(nn), take(nn), take(n*m), take(p*n), take(p*n)
	hs.u, hs.inv, hs.mult, hs.shift = ctake(nn), ctake(n), ctake(n), ctake(n)
	hs.y, hs.x, hs.r = ctake(n*m), ctake(n*m), ctake(n*m)
	hs.swapped = make([]bool, n)
	hs.nonFinite = !hs.finite()
	if n == 0 || hs.nonFinite {
		return hs
	}
	copy(hs.h, hs.a)
	copy(hs.off, hs.a)
	for i := range n {
		hs.off[i*n+i] = 0
	}
	copy(hs.bt, hs.b)
	copy(hs.ct, hs.c)
	if n >= 3 {
		hs.reduce()
	} else {
		for i := range n {
			hs.q[i*n+i] = 1
		}
	}
	for _, v := range hs.h {
		hs.hMax = max(hs.hMax, math.Abs(v))
	}
	for i := range p {
		w := 0.0
		for _, v := range hs.c[i*n : (i+1)*n] {
			w += math.Abs(v)
		}
		w *= float64(n) * eps()
		for k, v := range hs.ct[i*n : (i+1)*n] {
			hs.ctw[i*n+k] = math.Abs(v) + w
		}
	}
	hs.decoupled = hs.decoupledPairs()
	return hs
}

// decoupledPairs reports at i*m+j whether no path leads from input j through
// the states to output i.
func (br *balancedRealization) decoupledPairs() []bool {
	n, m, p := br.n, br.m, br.p
	out := make([]bool, p*m)
	driven, queue := make([]bool, n), make([]int, 0, n)
	for j := range m {
		clear(driven)
		queue = queue[:0]
		for i := range n {
			if br.b[i*m+j] != 0 {
				driven[i] = true
				queue = append(queue, i)
			}
		}
		for len(queue) > 0 {
			k := queue[0]
			queue = queue[1:]
			for i := range n {
				if !driven[i] && (br.a[i*n+k] != 0 || br.e != nil && br.e[i*n+k] != 0) {
					driven[i] = true
					queue = append(queue, i)
				}
			}
		}
		for i := range p {
			out[i*m+j] = true
			for k, c := range br.c[i*n : (i+1)*n] {
				if c != 0 && driven[k] {
					out[i*m+j] = false
				}
			}
		}
	}
	return out
}

// reduce forms H = QᵀÂQ, QᵀB̂, ĈQ and the explicit Q used by refinement,
// with the minimal (unblocked) workspace; models here are small enough that
// blocking only costs memory.
func (hs *hessenbergSweep) reduce() {
	n, m, p := hs.n, hs.m, hs.p
	tau := make([]float64, n-1)
	work := make([]float64, max(1, n, m, p))
	lwork := len(work)
	impl.Dgehrd(n, 0, n-1, hs.h, n, tau, work, lwork)
	if m > 0 {
		impl.Dormhr(blas.Left, blas.Trans, n, m, 0, n-1, hs.h, n, tau, hs.bt, m, work, lwork)
	}
	if p > 0 {
		impl.Dormhr(blas.Right, blas.NoTrans, p, n, 0, n-1, hs.h, n, tau, hs.ct, n, work, lwork)
	}
	copy(hs.q, hs.h)
	impl.Dorghr(n, 0, n-1, hs.q, n, tau, work, lwork)
	for i := 2; i < n; i++ {
		clear(hs.h[i*n : i*n+i-1])
	}
}

// crecip skips runtime complex division's overflow scaling when |z|² is
// comfortably representable.
func crecip(z complex128) complex128 {
	re, im := real(z), imag(z)
	d := re*re + im*im
	if d < 0x1p-900 || d > 0x1p900 {
		return 1 / z
	}
	return complex(re/d, -im/d)
}

func cabs1(z complex128) float64 { return math.Abs(real(z)) + math.Abs(imag(z)) }

// factor computes the LU factorization of sI-H with adjacent-row pivoting,
// its diagonal shifted as pt.shift forms it,
// recording multipliers and swaps so it can be replayed on several
// right-hand sides. Row k of u holds the not-yet-pivoted row until step k
// settles it, so the pencil is never formed.
func (hs *hessenbergSweep) factor(pt frequencyPoint) error {
	s := pt.value()
	n := hs.n
	h, u, inv := hs.h, hs.u, hs.inv
	tol := float64(n) * (hs.hMax + cabs1(s)) * eps()
	if tol == 0 {
		tol = 1e-15
	}
	for j := range n {
		u[j] = complex(-h[j], 0)
	}
	if pt.isPlain() {
		u[0] += s
	} else {
		u[0] = pt.shift(h[0])
	}
	for k := range n - 1 {
		next := h[(k+1)*n : (k+2)*n]
		uk := u[k*n : (k+1)*n]
		un := u[(k+1)*n : (k+2)*n]
		sub := complex(-next[k], 0)
		diag := pt.shift(next[k+1])
		if cabs1(sub) > cabs1(uk[k]) {
			if cabs1(sub) < tol {
				return errSingularPencil
			}
			ik := crecip(sub)
			f := uk[k] * ik
			inv[k], hs.mult[k], hs.swapped[k] = ik, f, true
			un[k+1] = uk[k+1] - f*diag
			uk[k+1] = diag
			for j := k + 2; j < n; j++ {
				r := complex(-next[j], 0)
				un[j] = uk[j] - f*r
				uk[j] = r
			}
			continue
		}
		if cabs1(uk[k]) < tol {
			return errSingularPencil
		}
		ik := crecip(uk[k])
		f := sub * ik
		inv[k], hs.mult[k], hs.swapped[k] = ik, f, false
		un[k+1] = diag - f*uk[k+1]
		for j := k + 2; j < n; j++ {
			un[j] = complex(-next[j], 0) - f*uk[j]
		}
	}
	last := u[n*n-1]
	if cabs1(last) < tol {
		return errSingularPencil
	}
	inv[n-1] = crecip(last)
	return nil
}

// solve overwrites the column-major n×m b with (sI-H)⁻¹b.
func (hs *hessenbergSweep) solve(b []complex128) {
	n, u, inv := hs.n, hs.u, hs.inv
	for j := range hs.m {
		x := b[j*n : (j+1)*n]
		for k := range n - 1 {
			if hs.swapped[k] {
				x[k], x[k+1] = x[k+1], x[k]
			}
			x[k+1] -= hs.mult[k] * x[k]
		}
		backSubstitute(x, u, inv, n)
	}
}

// backSubstitute overwrites x with U⁻¹x for the row-major upper-triangular
// u whose reciprocal diagonal is inv.
func backSubstitute(x, u, inv []complex128, n int) {
	for i := n - 1; i >= 0; i-- {
		x[i] = (x[i] - cdotu(u[i*n+i+1:(i+1)*n], x[i+1:n])) * inv[i]
	}
}

// realMulCols sets dst[:,j] = A·src[:,j], or Aᵀ·src[:,j], for the real n×n
// row-major a and column-major n×m complex dst, src. The real and imaginary
// parts go through Dgemv separately; work holds at least 4n.
func realMulCols(dst, src []complex128, trans blas.Transpose, a []float64, n, m int, work []float64) {
	if n < kernelMin {
		realMulColsSmall(dst, src, trans, a, n, m)
		return
	}
	re, im, ore, oim := work[:n], work[n:2*n], work[2*n:3*n], work[3*n:4*n]
	for j := range m {
		for i, v := range src[j*n : (j+1)*n] {
			re[i], im[i] = real(v), imag(v)
		}
		blas64.Implementation().Dgemv(trans, n, n, 1, a, n, re, 1, 0, ore, 1)
		blas64.Implementation().Dgemv(trans, n, n, 1, a, n, im, 1, 0, oim, 1)
		out := dst[j*n : (j+1)*n]
		for i := range out {
			out[i] = complex(ore[i], oim[i])
		}
	}
}

func realMulColsSmall(dst, src []complex128, trans blas.Transpose, a []float64, n, m int) {
	for j := range m {
		in, out := src[j*n:(j+1)*n], dst[j*n:(j+1)*n]
		if trans == blas.NoTrans {
			for i := range out {
				var re, im float64
				for k, v := range a[i*n : (i+1)*n] {
					re += v * real(in[k])
					im += v * imag(in[k])
				}
				out[i] = complex(re, im)
			}
			continue
		}
		clear(out)
		for k, v := range in {
			re, im := real(v), imag(v)
			for i, w := range a[k*n : (k+1)*n] {
				out[i] += complex(w*re, w*im)
			}
		}
	}
}

// maxRefineSteps bounds refinement; each step contracts the error by
// roughly ε‖Â‖‖(sI-Â)⁻¹‖, so well-conditioned points stop after one.
const maxRefineSteps = 3

// residual sets r = B̂ - (sI-Â)x̂. The diagonal enters as s-âᵢᵢ, as GEPP
// forms it (hs.shift), and stays out of the off-diagonal sum, so a slow pole near s
// keeps its relative accuracy instead of cancelling against sx̂ᵢ. A
// working-precision residual makes one refinement step componentwise
// backward stable (Skeel 1980), the accuracy class of GEPP on sI-Â;
// a compensated residual would go further at ~2.5x the per-point cost.
func (hs *hessenbergSweep) residual() {
	n, m, x, r := hs.n, hs.m, hs.x, hs.r
	realMulCols(r, x, blas.NoTrans, hs.off, n, m, hs.work)
	for j := range m {
		xj, rj := x[j*n:(j+1)*n], r[j*n:(j+1)*n]
		for i, v := range rj {
			rj[i] = complex(hs.b[i*m+j]+real(v), imag(v)) - hs.shift[i]*xj[i]
		}
	}
}

// exactResidual sets r = B̂ - (sI-Â)x̂ against the exact point with
// pencilResidual. It replaces residual after the first step, when the
// correction shows a point near a pole: the rounded hs.shift and the
// working-precision sum would otherwise stop refinement at about ε/d
// relative accuracy at distance d from a lightly damped pole.
func (hs *hessenbergSweep) exactResidual(pt frequencyPoint) {
	n, m, r := hs.n, hs.m, hs.r
	kappa := pt.scale()
	for j := range m {
		pencilResidual(r[j*n:], hs.x[j*n:], 1, hs.a, nil, n, hs.b[j:], m, n, pt.p, pt.q, kappa)
	}
	if kappa != 1 {
		ik := crecip(kappa)
		for i := range r {
			r[i] *= ik
		}
	}
}

// solveRefined leaves (sI-Â)⁻¹B̂ in hs.x with its last correction, in
// Hessenberg coordinates, in hs.y. converged is false where refinement does not
// settle the outputs.
func (hs *hessenbergSweep) solveRefined(pt frequencyPoint) (converged bool, err error) {
	n, m, p := hs.n, hs.m, hs.p
	if err := hs.factor(pt); err != nil {
		return false, err
	}
	for i := range n {
		hs.shift[i] = pt.shift(hs.a[i*n+i])
	}
	y, x, r := hs.y, hs.x, hs.r
	for i := range n {
		for j := range m {
			y[j*n+i] = complex(hs.bt[i*m+j], 0)
		}
	}
	hs.solve(y)
	realMulCols(x, y, blas.NoTrans, hs.q, n, m, hs.work)

	// y ends as the last correction in Hessenberg coordinates, applied
	// through ĈQ.
	for step := range maxRefineSteps {
		if step == 0 {
			hs.residual()
		} else {
			realMulCols(r, y, blas.NoTrans, hs.q, n, m, hs.work)
			for i, v := range r {
				x[i] += v
			}
			hs.exactResidual(pt)
		}
		realMulCols(y, r, blas.Trans, hs.q, n, m, hs.work)
		hs.solve(y)
		if converged = outputConverged(hs.ctw, hs.c, y, x, hs.decoupled, n, m, p, 1, n, refineCondition*eps()); converged {
			break
		}
	}
	return converged, nil
}

// outputInto sets dst to the response for solveRefined's solution.
func (hs *hessenbergSweep) outputInto(dst []complex128) error {
	n, m, p, x, y := hs.n, hs.m, hs.p, hs.x, hs.y
	for row := range p {
		cr := hs.c[row*n : (row+1)*n]
		ct := hs.ct[row*n : (row+1)*n]
		out := dst[row*m : (row+1)*m]
		for j := range out {
			xj, dj := x[j*n:(j+1)*n], y[j*n:(j+1)*n]
			var re, im, dre, dim float64
			if !hs.decoupled[row*m+j] {
				for k, c := range cr {
					re += c * real(xj[k])
					im += c * imag(xj[k])
					dre += ct[k] * real(dj[k])
					dim += ct[k] * imag(dj[k])
				}
			}
			if hs.d != nil {
				re += hs.d[row*hs.dStride+j]
			}
			out[j] = complex(re+dre, im+dim)
		}
	}
	return finiteResponse(dst)
}

// sampleInto sets g to the response at s and terms to each entry's own terms
// Σ_l |C_il||X_lj|. It reports false where the point is singular or refinement
// does not settle it.
func (hs *hessenbergSweep) sampleInto(s complex128, g []complex128, terms []float64) bool {
	if hs.nonFinite || cmplx.IsNaN(s) {
		return false
	}
	if hs.n == 0 {
		clear(g)
		clear(terms)
		return true
	}
	if converged, err := hs.solveRefined(pointAt(s)); err != nil || !converged {
		return false
	}
	if hs.outputInto(g) != nil {
		return false
	}
	n, m := hs.n, hs.m
	for i := range hs.p {
		for j := range m {
			t := 0.0
			for l, c := range hs.c[i*n : (i+1)*n] {
				t += math.Abs(c) * cabs(hs.x[j*n+l])
			}
			terms[i*m+j] = t
		}
	}
	return true
}

func (hs *hessenbergSweep) evalInto(pt frequencyPoint, dst []complex128) error {
	n, m, p := hs.n, hs.m, hs.p
	if hs.nonFinite || cmplx.IsNaN(pt.value()) {
		return errNonFinitePencil
	}
	if n == 0 {
		copyRealMatrixToComplex(dst, hs.d, hs.dStride, p, m)
		return nil
	}
	converged, err := hs.solveRefined(pt)
	if err != nil {
		return err
	}
	if !converged {
		if hs.dense == nil {
			hs.dense = newBalancedDenseOf(hs.balancedRealization)
		}
		return hs.dense.evalInto(pt, dst)
	}
	return hs.outputInto(dst)
}

// evalUnrefined is evalInto without the refinement: normwise backward stable,
// for samples that only locate a peak.
func (hs *hessenbergSweep) evalUnrefined(pt frequencyPoint, dst []complex128) error {
	n, m, p := hs.n, hs.m, hs.p
	if hs.nonFinite || cmplx.IsNaN(pt.value()) {
		return errNonFinitePencil
	}
	if err := hs.factor(pt); err != nil {
		return err
	}
	y := hs.y
	for i := range n {
		for j := range m {
			y[j*n+i] = complex(hs.bt[i*m+j], 0)
		}
	}
	hs.solve(y)
	for row := range p {
		ct := hs.ct[row*n : (row+1)*n]
		for j := range m {
			var re, im float64
			for k, v := range y[j*n : (j+1)*n] {
				re += ct[k] * real(v)
				im += ct[k] * imag(v)
			}
			if hs.d != nil {
				re += hs.d[row*hs.dStride+j]
			}
			dst[row*m+j] = complex(re, im)
		}
	}
	return finiteResponse(dst)
}

// pencilResidual sets r = κ·b − p·E·x − q·A·x for one right-hand side in
// compensated arithmetic, as if in twice the working precision, with E = I
// when e is nil. p, q and the real A, E and b enter exactly, so refining
// against r converges to the solution of the exact pencil, not of its
// rounded entries. x and r have element stride inc, b stride bInc, and a, e
// row stride ld.
func pencilResidual(r, x []complex128, inc int, a, e []float64, ld int, b []float64, bInc, n int, p, q, kappa complex128) {
	pr, pi, qr, qi := real(p), imag(p), real(q), imag(q)
	for i := range n {
		var axr, axi compensatedSum
		for k, av := range a[i*ld : i*ld+n] {
			if av == 0 {
				continue
			}
			v := x[k*inc]
			axr.addProd(av, real(v))
			axi.addProd(av, imag(v))
		}
		var re, im compensatedSum
		if kappa == 1 {
			re.add(b[i*bInc])
		} else {
			re.addProd(real(kappa), b[i*bInc])
			im.addProd(imag(kappa), b[i*bInc])
		}
		if e == nil {
			xr, xi := real(x[i*inc]), imag(x[i*inc])
			re.addProd(-pr, xr)
			re.addProd(pi, xi)
			im.addProd(-pr, xi)
			im.addProd(-pi, xr)
		} else {
			var exr, exi compensatedSum
			for k, ev := range e[i*ld : i*ld+n] {
				if ev == 0 {
					continue
				}
				v := x[k*inc]
				exr.addProd(ev, real(v))
				exi.addProd(ev, imag(v))
			}
			re.addScaled(-pr, exr)
			re.addScaled(pi, exi)
			im.addScaled(-pr, exi)
			im.addScaled(-pi, exr)
		}
		re.addScaled(-qr, axr)
		re.addScaled(qi, axi)
		im.addScaled(-qr, axi)
		im.addScaled(-qi, axr)
		r[i*inc] = complex(re.value(), im.value())
	}
}

var errSingularPencil = fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)

// finiteResponse reports errSingularPencil for a non-finite response of a
// finite realization: the solve overflowed or underflowed, as next to a pole
// at extreme scale, so the pole limit's double-double fallback takes over.
func finiteResponse(dst []complex128) error {
	for _, v := range dst {
		if math.IsNaN(real(v)) || math.IsNaN(imag(v)) || math.IsInf(real(v), 0) || math.IsInf(imag(v), 0) {
			return errSingularPencil
		}
	}
	return nil
}

// errNonFinitePencil rejects a NaN point or non-finite realization: NaN
// comparisons defeat GEPP's pivot and structure bookkeeping.
var errNonFinitePencil = fmt.Errorf("non-finite complex matrix: %w", ErrInvalidArgument)

// balance applies an exact power-of-two state scaling x = D x̂ chosen to
// balance the rows and columns of [|A|+|E| B; C ·] (Osborne iteration as in
// SLICOT TB01ID; E enters as in MATLAB ssbal). When t is non-nil it is
// multiplied by D⁻¹. The orthogonal reduction is normwise backward stable in
// (A, B, C), so balancing A alone (Dgebal) is not enough: a slow
// input-driven mode with a near-empty A row is shrunk until B̂ and Ĉ span
// many decades and roundoff in QᵀB̂ swamps the response.
func (br *balancedRealization) balance(t []float64) {
	br.balanceWeighted(t, 1, 1)
}

// balanceWeighted is balance with |B| and |C| weighted by wB and wC in the
// row and column sums; the range limits read the stored entries.
func (br *balancedRealization) balanceWeighted(t []float64, wB, wC float64) {
	const (
		radix = 2.0
		maxIt = 100
	)
	n, m, p := br.n, br.m, br.p
	h, e, b, c := br.a, br.e, br.b, br.c
	var rowLo, rowHi, colLo, colHi float64
	addRow := func(v float64) float64 {
		if v = math.Abs(v); v != 0 {
			rowLo, rowHi = min(rowLo, v), max(rowHi, v)
		}
		return v
	}
	addCol := func(v float64) float64 {
		if v = math.Abs(v); v != 0 {
			colLo, colHi = min(colLo, v), max(colHi, v)
		}
		return v
	}
	for range maxIt {
		converged := true
		for i := range n {
			var col, row float64
			rowLo, rowHi, colLo, colHi = math.Inf(1), 0, math.Inf(1), 0
			for j := range n {
				if j != i {
					col += addCol(h[j*n+i])
					row += addRow(h[i*n+j])
				}
			}
			if e != nil {
				for j := range n {
					if j != i {
						col += addCol(e[j*n+i])
						row += addRow(e[i*n+j])
					}
				}
			}
			for k := range p {
				col += wC * addCol(c[k*n+i])
			}
			for k := range m {
				row += wB * addRow(b[i*m+k])
			}
			if col == 0 || row == 0 {
				continue
			}
			// Keep every scaled entry normal, so the scaling stays exact.
			fMax := min(0x1p500, rowLo/0x1p-1022, math.MaxFloat64/colHi)
			fMin := max(0x1p-500, 0x1p-1022/colLo, rowHi/math.MaxFloat64)
			f, sum := 1.0, col+row
			for col < row/radix && f*radix <= fMax {
				f *= radix
				col *= radix
				row /= radix
			}
			for col >= row*radix && f/radix >= fMin {
				f /= radix
				col /= radix
				row *= radix
			}
			if col+row >= 0.95*sum {
				continue
			}
			converged = false
			// The invariant diagonal is skipped: d/f·f can overflow.
			inv := 1 / f
			for j := range n {
				if j != i {
					h[i*n+j] *= inv
					h[j*n+i] *= f
				}
			}
			if e != nil {
				for j := range n {
					if j != i {
						e[i*n+j] *= inv
						e[j*n+i] *= f
					}
				}
			}
			if t != nil {
				t[i] *= inv
			}
			for k := range m {
				b[i*m+k] *= inv
			}
			for k := range p {
				c[k*n+i] *= f
			}
		}
		if converged {
			return
		}
	}
}
