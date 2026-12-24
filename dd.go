package controlsys

import (
	"math"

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

// ddResponseInto sets dst to the p×m response C(sE−A)⁻¹B + D of the
// delay-free sys at pt by GEPP in double-double, for the points next to a
// pole or in a graded model that double precision does not resolve. It
// reports false, leaving dst unchanged, where the pencil is singular even so.
func ddResponseInto(sys *System, pt frequencyPoint, dst []complex128) bool {
	n, m, p := sys.Dims()
	br := newBalancedRealization(sys, n, m, p)
	return br.ddResponseInto(pt, dst)
}

func (br *balancedRealization) ddResponseInto(pt frequencyPoint, dst []complex128) bool {
	n, m, p := br.n, br.m, br.p
	maxA, maxE := maxAbsSlice(br.a), 1.0
	if br.e != nil {
		maxE = maxAbsSlice(br.e)
	}
	// Powers of two bring the pencil, B and C to order one.
	_, sk := math.Frexp(max(cabs1(pt.q)*maxA, cabs1(pt.p)*maxE))
	_, bk := math.Frexp(maxAbsSlice(br.b))
	_, ck := math.Frexp(maxAbsSlice(br.c))
	half := -sk / 2
	pr, pi := math.Ldexp(real(pt.p), half), math.Ldexp(imag(pt.p), half)
	qr, qi := math.Ldexp(real(pt.q), half), math.Ldexp(imag(pt.q), half)
	entry := func(i, j int) (ddComplex, float64) {
		a, e := math.Ldexp(br.a[i*n+j], -sk-half), 0.0
		if br.e != nil {
			e = br.e[i*n+j]
		} else if i == j {
			e = 1
		}
		e = math.Ldexp(e, -sk-half)
		return ddComplex{ddProd(pr, e).add(ddProd(qr, a)), ddProd(pi, e).add(ddProd(qi, a))},
			(math.Abs(pr)+math.Abs(pi))*math.Abs(e) + (math.Abs(qr)+math.Abs(qi))*math.Abs(a)
	}
	lu, x, r := make([]ddComplex, n*n), make([]ddComplex, n*m), make([]ddComplex, n*m)
	mag, perm := make([]float64, n*n), make([]int, n)
	for i := range n {
		for j := range n {
			lu[i*n+j], mag[i*n+j] = entry(i, j)
		}
		for j := range m {
			x[i*m+j].re.hi = math.Ldexp(br.b[i*m+j], -bk)
		}
	}
	copy(r, x)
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
	for i := range n {
		for k := range n {
			if a, _ := entry(i, k); a.abs1() != 0 {
				for j := range m {
					r[i*m+j] = r[i*m+j].sub(a.mul(x[k*m+j]))
				}
			}
		}
	}
	ddLUSolve(lu, perm, r, n, m)
	for i, v := range r {
		x[i] = x[i].add(v)
	}
	g := make([]complex128, p*m)
	q := ddComplex{dd{-real(pt.q), 0}, dd{-imag(pt.q), 0}}
	for i := range p {
		for j := range m {
			var y ddComplex
			for k := range n {
				y = y.add(ddComplex{re: dd{math.Ldexp(br.c[i*n+k], -ck), 0}}.mul(x[k*m+j]))
			}
			y = y.mul(q)
			y = ddComplex{y.re.ldexp(bk + ck - sk), y.im.ldexp(bk + ck - sk)}
			if br.d != nil {
				y.re = y.re.add(dd{br.d[i*br.dStride+j], 0})
			}
			if g[i*m+j] = y.complex128(); !finiteComplex(g[i*m+j]) {
				return false
			}
		}
	}
	copy(dst, g)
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
