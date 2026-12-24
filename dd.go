package controlsys

import (
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// dd is an unevaluated double-double sum hi + lo, |lo| ≤ ulp(hi)/2.
type dd struct{ hi, lo float64 }

func twoSum(a, b float64) (s, e float64) {
	s = a + b
	bb := s - a
	return s, (a - (s - bb)) + (b - bb)
}

func quickTwoSum(a, b float64) dd {
	s := a + b
	return dd{s, b - (s - a)}
}

func ddProd(a, b float64) dd {
	p := float64(a * b)
	return dd{p, math.FMA(a, b, -p)}
}

func (x dd) add(y dd) dd {
	s, e := twoSum(x.hi, y.hi)
	t, f := twoSum(x.lo, y.lo)
	r := quickTwoSum(s, e+t)
	return quickTwoSum(r.hi, r.lo+f)
}

func (x dd) neg() dd { return dd{-x.hi, -x.lo} }

func (x dd) mul(y dd) dd {
	p := ddProd(x.hi, y.hi)
	return quickTwoSum(p.hi, p.lo+(x.hi*y.lo+x.lo*y.hi))
}

func (x dd) div(y dd) dd {
	q1 := x.hi / y.hi
	r := x.add(y.mul(dd{q1, 0}).neg())
	q2 := r.hi / y.hi
	r = r.add(y.mul(dd{q2, 0}).neg())
	q3 := r.hi / y.hi
	s := quickTwoSum(q1, q2)
	return s.add(dd{q3, 0})
}

type ddComplex struct{ re, im dd }

func (x ddComplex) add(y ddComplex) ddComplex { return ddComplex{x.re.add(y.re), x.im.add(y.im)} }

func (x ddComplex) sub(y ddComplex) ddComplex {
	return ddComplex{x.re.add(y.re.neg()), x.im.add(y.im.neg())}
}

func (x ddComplex) mul(y ddComplex) ddComplex {
	return ddComplex{x.re.mul(y.re).add(x.im.mul(y.im).neg()), x.re.mul(y.im).add(x.im.mul(y.re))}
}

// ldexp returns x·2ᵏ.
func (x dd) ldexp(k int) dd { return dd{math.Ldexp(x.hi, k), math.Ldexp(x.lo, k)} }

// div returns x/y as x·ȳ/|y|² of y scaled by a power of two to unit size,
// so that neither x·ȳ nor |y|² underflows or overflows where x/y does not;
// the scaling is exact, so the result is that of the unscaled form wherever
// that stays in the normal range.
func (x ddComplex) div(y ddComplex) ddComplex {
	_, k := math.Frexp(max(math.Abs(y.re.hi), math.Abs(y.im.hi)))
	y = ddComplex{y.re.ldexp(-k), y.im.ldexp(-k)}
	n := y.re.mul(y.re).add(y.im.mul(y.im))
	t := x.mul(ddComplex{y.re, y.im.neg()})
	return ddComplex{t.re.div(n).ldexp(-k), t.im.div(n).ldexp(-k)}
}

func (x ddComplex) abs1() float64 { return math.Abs(x.re.hi) + math.Abs(x.im.hi) }

func (x ddComplex) complex128() complex128 { return complex(x.re.hi+x.re.lo, x.im.hi+x.im.lo) }

// ddPivotTol is the pivot, relative to the magnitudes it was formed from,
// below which double-double elimination leaves only cancellation noise.
const ddPivotTol = 0x1p-100

// ddResponseInto sets dst to the p×m response of sys at pt without its I/O
// delays by GEPP in double-double, for the points next to a pole or in a
// graded model that double precision does not resolve. It reports false,
// leaving dst unchanged, where the pencil is singular even so.
func ddResponseInto(sys *System, pt frequencyPoint, dst []complex128) bool {
	n, m, p := sys.Dims()
	if N := sys.internalDelayCount(); N > 0 {
		br := newLoopRealization(sys)
		return br.ddLoopResponseInto(pt, loopDelays(sys, pt), dst)
	}
	br := newBalancedRealization(sys, n, m, p)
	return br.ddLoopResponseInto(pt, nil, dst)
}

// loopDelays returns the factors of the internal delays at pt, those of a
// discrete model to double-double.
func loopDelays(sys *System, pt frequencyPoint) []ddComplex {
	out := make([]ddComplex, len(sys.LFT.Tau))
	for i, tau := range sys.LFT.Tau {
		k := math.Round(tau)
		if sys.IsContinuous() || !(k < 1<<40) {
			f := pt.delayFactor(tau)
			if sys.IsContinuous() {
				f = delayFactor(pt.value(), tau)
			}
			out[i] = ddComplex{dd{real(f), 0}, dd{imag(f), 0}}
			continue
		}
		v := ddComplex{re: dd{1, 0}}
		zinv := ddOfComplex(-pt.q).div(ddOfComplex(pt.p))
		for e := uint64(k); e > 0; e >>= 1 {
			if e&1 != 0 {
				v = v.mul(zinv)
			}
			zinv = zinv.mul(zinv)
		}
		out[i] = v
	}
	return out
}

func ddOfComplex(z complex128) ddComplex { return ddComplex{dd{real(z), 0}, dd{imag(z), 0}} }

// ddLoopResponseInto is ddResponseInto of br, whose last len(delta) inputs
// and outputs are closed by diag(delta). It solves for the states x and the
// loop outputs w,
//
//	(pE+qA)·x + q·B2·Δ·w = −q·B1·u,  −C2·x + (I − D22·Δ)·w = D21·u,
//
// which stays regular at the poles of the open loop that the loop moves.
func (br *balancedRealization) ddLoopResponseInto(pt frequencyPoint, delta []ddComplex, dst []complex128) bool {
	n, nd := br.n, len(delta)
	N, m, p := n+nd, br.m-nd, br.p-nd
	real1 := func(v float64) ddComplex { return ddComplex{re: dd{v, 0}} }
	d := func(i, j int) ddComplex {
		if br.d == nil {
			return ddComplex{}
		}
		return real1(br.d[i*br.dStride+j])
	}
	pp, q := ddOfComplex(pt.p), ddOfComplex(pt.q)
	mq := ddOfComplex(-pt.q)
	a, mag := make([]ddComplex, N*N), make([]float64, N*N)
	x := make([]ddComplex, N*m)
	for i := range n {
		for j := range n {
			t := q.mul(real1(br.a[i*n+j]))
			a[i*N+j], mag[i*N+j] = t, t.abs1()
			if br.e != nil || i == j {
				e := pp
				if br.e != nil {
					e = pp.mul(real1(br.e[i*n+j]))
				}
				a[i*N+j] = t.add(e)
				mag[i*N+j] += e.abs1()
			}
		}
		for k, f := range delta {
			t := q.mul(real1(br.b[i*br.m+m+k])).mul(f)
			a[i*N+n+k], mag[i*N+n+k] = t, t.abs1()
		}
		for j := range m {
			x[i*m+j] = mq.mul(real1(br.b[i*br.m+j]))
		}
	}
	for i := range nd {
		row := (n + i) * N
		for j := range n {
			a[row+j], mag[row+j] = real1(-br.c[(p+i)*n+j]), math.Abs(br.c[(p+i)*n+j])
		}
		for k, f := range delta {
			t := d(p+i, m+k).mul(f)
			a[row+n+k], mag[row+n+k] = ddComplex{t.re.neg(), t.im.neg()}, t.abs1()
			if i == k {
				a[row+n+k] = a[row+n+k].add(real1(1))
				mag[row+n+k]++
			}
		}
		for j := range m {
			x[(n+i)*m+j] = d(p+i, j)
		}
	}
	if !ddSolve(a, mag, x, N, m) {
		return false
	}
	g := make([]complex128, p*m)
	for i := range p {
		for j := range m {
			y := d(i, j)
			for k, c := range br.c[i*n : (i+1)*n] {
				y = y.add(real1(c).mul(x[k*m+j]))
			}
			for k, f := range delta {
				y = y.add(d(i, m+k).mul(f).mul(x[(n+k)*m+j]))
			}
			if g[i*m+j] = y.complex128(); !finiteComplex(g[i*m+j]) {
				return false
			}
		}
	}
	copy(dst, g)
	return true
}

// ddSolve overwrites the row-major n×m x with a⁻¹x by GEPP and refinement in
// double-double, mag holding the magnitudes the entries of a were formed
// from. It reports false where a pivot is rounding noise.
func ddSolve(a []ddComplex, mag []float64, x []ddComplex, n, m int) bool {
	lu, perm, rhs := slices.Clone(a), make([]int, n), slices.Clone(x)
	for k := range n {
		piv := k
		for i := k + 1; i < n; i++ {
			if lu[i*n+k].abs1() > lu[piv*n+k].abs1() {
				piv = i
			}
		}
		if !(lu[piv*n+k].abs1() > float64(n)*ddPivotTol*mag[piv*n+k]) {
			return false
		}
		perm[k] = piv
		if piv != k {
			for j := range n {
				lu[k*n+j], lu[piv*n+j] = lu[piv*n+j], lu[k*n+j]
				mag[k*n+j], mag[piv*n+j] = mag[piv*n+j], mag[k*n+j]
			}
		}
		for i := k + 1; i < n; i++ {
			if lu[i*n+k].abs1() == 0 {
				continue
			}
			f := lu[i*n+k].div(lu[k*n+k])
			lu[i*n+k] = f
			for j := k + 1; j < n; j++ {
				lu[i*n+j] = lu[i*n+j].sub(f.mul(lu[k*n+j]))
				mag[i*n+j] += f.abs1() * mag[k*n+j]
			}
		}
	}
	ddLUSolve(lu, perm, x, n, m)
	r := slices.Clone(rhs)
	for i := range n {
		for k, v := range a[i*n : (i+1)*n] {
			if v.abs1() != 0 {
				for j := range m {
					r[i*m+j] = r[i*m+j].sub(v.mul(x[k*m+j]))
				}
			}
		}
	}
	ddLUSolve(lu, perm, r, n, m)
	for i, v := range r {
		x[i] = x[i].add(v)
	}
	return true
}

// ddLUSolve overwrites the row-major n×m x with the solution of the system
// with GEPP factors lu, unit L below the diagonal, and row interchanges perm.
func ddLUSolve(lu []ddComplex, perm []int, x []ddComplex, n, m int) {
	for k, p := range perm {
		if p != k {
			for j := range m {
				x[k*m+j], x[p*m+j] = x[p*m+j], x[k*m+j]
			}
		}
	}
	for i := range n {
		for k, f := range lu[i*n : i*n+i] {
			if f.abs1() != 0 {
				for j := range m {
					x[i*m+j] = x[i*m+j].sub(f.mul(x[k*m+j]))
				}
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		for j := range m {
			v := x[i*m+j]
			for k := i + 1; k < n; k++ {
				v = v.sub(lu[i*n+k].mul(x[k*m+j]))
			}
			x[i*m+j] = v.div(lu[i*n+i])
		}
	}
}

// ddMatrix is a double-double matrix hi + lo.
type ddMatrix struct{ hi, lo blas64.General }

func newDDMatrix(r, c int) ddMatrix {
	g := func() blas64.General {
		return blas64.General{Rows: r, Cols: c, Stride: max(1, c), Data: make([]float64, r*c)}
	}
	return ddMatrix{g(), g()}
}

func ddOf(a blas64.General) ddMatrix { return ddMatrix{hi: a} }

// addMul adds alpha·A·B, alpha = ±1, with A and B transposed as asked.
func (d ddMatrix) addMul(alpha float64, a ddMatrix, ta bool, b ddMatrix, tb bool) {
	strides := func(g blas64.General, t bool) (outer, inner int) {
		if t {
			return 1, g.Stride
		}
		return g.Stride, 1
	}
	trans := func(t bool) blas.Transpose {
		if t {
			return blas.Trans
		}
		return blas.NoTrans
	}
	k := a.hi.Cols
	if ta {
		k = a.hi.Rows
	}
	ai, ap := strides(a.hi, ta)
	bp, bj := strides(b.hi, tb)
	ddMulAcc(d.hi.Rows, d.hi.Cols, k, alpha, a.hi.Data, ai, ap, b.hi.Data, bp, bj, d.hi.Data, d.lo.Data, d.hi.Stride)
	if a.lo.Data != nil {
		blas64.Gemm(trans(ta), trans(tb), alpha, a.lo, b.hi, 1, d.lo)
	}
	if b.lo.Data != nil {
		blas64.Gemm(trans(ta), trans(tb), alpha, a.hi, b.lo, 1, d.lo)
	}
}

func (d ddMatrix) normalize() { ddNormalize(d.hi.Data, d.lo.Data) }

// roundTo writes hi + lo to dst, of the same stride, and returns it.
func (d ddMatrix) roundTo(dst blas64.General) blas64.General {
	for i, h := range d.hi.Data {
		dst.Data[i] = h + d.lo.Data[i]
	}
	return dst
}

func (d ddMatrix) round() *mat.Dense {
	r := mat.NewDense(d.hi.Rows, d.hi.Cols, nil)
	d.roundTo(r.RawMatrix())
	return r
}

// ddMulAcc adds alpha·A·B to the double-double matrix (hi, lo) (r×c,
// stride ldc), with A r×k at a[i*ai + p*ap] and B k×c at b[p*bp + j*bj],
// alpha ±1. Products are exact (FMA) and sums compensated (TwoSum).
func ddMulAcc(r, c, k int, alpha float64, a []float64, ai, ap int, b []float64, bp, bj int, hi, lo []float64, ldc int) {
	for i := range r {
		h, l := hi[i*ldc:i*ldc+c], lo[i*ldc:i*ldc+c]
		for p := range k {
			x := alpha * a[i*ai+p*ap]
			if x == 0 {
				continue
			}
			bRow := b[p*bp:]
			for j := range h {
				y := bRow[j*bj]
				// The conversion stops Go fusing x*y into the sum
				// below (arm64 FMA), which would lose pe.
				pr := float64(x * y)
				pe := math.FMA(x, y, -pr)
				sh := h[j]
				s := sh + pr
				bb := s - sh
				l[j] += (sh - (s - bb)) + (pr - bb) + pe
				h[j] = s
			}
		}
	}
}

// ddAdd adds the double-double (h, l) to (*hi, *lo).
func ddAdd(hi, lo *float64, h, l float64) {
	s := *hi + h
	bb := s - *hi
	*lo += (*hi - (s - bb)) + (h - bb) + l
	*hi = s
}

// ddNormalize rounds each hi[i] + lo[i] to hi[i] and leaves the rest in
// lo[i].
func ddNormalize(hi, lo []float64) {
	for i, h := range hi {
		s := h + lo[i]
		lo[i] -= s - h
		hi[i] = s
	}
}
