package controlsys

import (
	"math"
	"math/cmplx"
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

func (x ddComplex) abs() float64 { return math.Hypot(x.re.hi, x.im.hi) }

func (x ddComplex) complex128() complex128 { return complex(x.re.hi+x.re.lo, x.im.hi+x.im.lo) }

const (
	// ddOpErr bounds the relative error of one double-double operation,
	// ~16× above its 2⁻¹⁰⁴.
	ddOpErr = 0x1p-100
	// ddPivotMargin is the pivot-to-error ratio a pivot below the
	// normwise floor needs: 2⁹⁰, the relative accuracy solve assumes.
	ddPivotMargin = 0x1p90
)

// ddSISOResponse evaluates the SISO response C(sE−A)⁻¹B + D of sys at pt in
// double-double arithmetic, as (sE−A)⁻¹ = −q·(pE+qA)⁻¹, whose entries are
// formed from the double p and q without rounding. It is the fallback where
// the double solve is singular to working precision but the model is not,
// as next to a pole cluster k/(z+1)ⁿ split by coefficient rounding, where
// |L| still crosses 1. ok is false at a pivot below 2⁻¹⁰⁰ of the scale
// unless it exceeds 2⁹⁰ times its running forward-error bound: beside an
// integrator triple with sub-1e-6 real poles, det(sI−A) ~ 1e-31 at s = 1e-6j
// is far below the floor yet exact to ~2⁻¹⁰⁰, while at a pole to dd
// precision the pivot is within its bound.
func ddSISOResponse(sys *System, pt frequencyPoint) (h complex128, ok bool) {
	h, _, _, ok = ddSISOSolve(sys, pt, false)
	return h, ok
}

func ddSISOSolve(sys *System, pt frequencyPoint, withNoise bool) (h complex128, solve, coeffs float64, ok bool) {
	return ddSISOSolveNoise(sys, pt, withNoise, false)
}

func ddSISOSolveNoise(sys *System, pt frequencyPoint, withNoise, scaledNorms bool) (h complex128, solve, coeffs float64, ok bool) {
	n, _ := sys.A.Dims()
	d := sys.D.At(0, 0)
	if n == 0 {
		return complex(d, 0), 0x1p-90 * math.Abs(d), eps() * math.Abs(d), true
	}
	ar, br, cr := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	pr, pi, qr, qi := real(pt.p), imag(pt.p), real(pt.q), imag(pt.q)
	m := make([]ddComplex, n*n)
	mErr := make([]float64, n*n)
	x := make([]ddComplex, n)
	var mScale float64
	for i := range n {
		for j := range n {
			a := ar.Data[i*ar.Stride+j]
			var e float64
			if sys.E != nil {
				e = sys.E.At(i, j)
			} else if i == j {
				e = 1
			}
			m[i*n+j] = ddComplex{ddProd(pr, e).add(ddProd(qr, a)), ddProd(pi, e).add(ddProd(qi, a))}
			mScale = max(mScale, m[i*n+j].abs1())
			ae, aa := math.Abs(e), math.Abs(a)
			mErr[i*n+j] = ddOpErr * ((math.Abs(pr)+math.Abs(pi))*ae + (math.Abs(qr)+math.Abs(qi))*aa)
		}
		x[i] = ddComplex{re: dd{br.Data[i*br.Stride], 0}}
	}
	var mt []complex128
	if withNoise {
		mt = make([]complex128, n*n)
		for i := range n {
			for j := range n {
				mt[j*n+i] = m[i*n+j].complex128()
			}
		}
	}
	tol := float64(n) * mScale * 0x1p-100
	for k := range n {
		piv, best := k, m[k*n+k].abs1()
		for i := k + 1; i < n; i++ {
			if v := m[i*n+k].abs1(); v > best {
				piv, best = i, v
			}
		}
		if !(best > tol || best > ddPivotMargin*mErr[piv*n+k]) {
			return 0, 0, 0, false
		}
		if piv != k {
			for j := range n {
				m[k*n+j], m[piv*n+j] = m[piv*n+j], m[k*n+j]
				mErr[k*n+j], mErr[piv*n+j] = mErr[piv*n+j], mErr[k*n+j]
			}
			x[k], x[piv] = x[piv], x[k]
		}
		pivMod := m[k*n+k].abs()
		for i := k + 1; i < n; i++ {
			mik, eik := m[i*n+k].abs(), mErr[i*n+k]
			if mik == 0 && eik == 0 {
				continue
			}
			fa := mik / pivMod
			fErr := (eik+fa*mErr[k*n+k])/pivMod + ddOpErr*fa
			for j := k + 1; j < n; j++ {
				mkj := m[k*n+j].abs1()
				mErr[i*n+j] += fa*mErr[k*n+j] + fErr*mkj + ddOpErr*(m[i*n+j].abs1()+fa*mkj)
			}
			if mik == 0 {
				continue
			}
			f := m[i*n+k].div(m[k*n+k])
			for j := k + 1; j < n; j++ {
				m[i*n+j] = m[i*n+j].sub(f.mul(m[k*n+j]))
			}
			x[i] = x[i].sub(f.mul(x[k]))
		}
	}
	var tiny bool
	var y ddComplex
	for i := n - 1; i >= 0; i-- {
		s := x[i]
		for j := i + 1; j < n; j++ {
			s = s.sub(m[i*n+j].mul(x[j]))
		}
		x[i] = s.div(m[i*n+i])
		if max(math.Abs(x[i].re.hi), math.Abs(x[i].im.hi)) < 0x1p-1022 {
			tiny = true
		}
		y = y.add(ddComplex{re: dd{cr.Data[i], 0}}.mul(x[i]))
	}
	if tiny && ddSISOStateLost(sys, pt, x) {
		if bal := sisoBalancedIO(sys); bal != sys {
			return ddSISOSolveNoise(bal, pt, withNoise, scaledNorms)
		}
		return 0, 0, 0, false
	}
	q := ddComplex{dd{-qr, 0}, dd{-qi, 0}}
	h = y.mul(q).add(ddComplex{re: dd{d, 0}}).complex128()
	ap, aq := cmplx.Abs(pt.p), cmplx.Abs(pt.q)
	if scaledNorms {
		cv, xv := make([]float64, n), make([]float64, 2*n)
		for i := range n {
			xi := x[i].complex128()
			cv[i] = cr.Data[i]
			xv[2*i], xv[2*i+1] = real(xi), imag(xi)
		}
		solve = 0x1p-90*aq*blas64.Nrm2(blas64.Vector{N: n, Inc: 1, Data: cv})*blas64.Nrm2(blas64.Vector{N: 2 * n, Inc: 1, Data: xv}) + 0x1p-90*math.Abs(d)
	} else {
		var cNorm, xNorm float64
		for i := range n {
			xi := x[i].complex128()
			cNorm += cr.Data[i] * cr.Data[i]
			xNorm += real(xi)*real(xi) + imag(xi)*imag(xi)
		}
		solve = 0x1p-90 * (aq*math.Sqrt(cNorm*xNorm) + math.Abs(d))
	}
	coeffs = math.NaN()
	piv := make([]int, n)
	if withNoise && cLUFactor(mt, piv, n) {
		yt := make([]complex128, n)
		for i := range n {
			yt[i] = complex(cr.Data[i], 0)
		}
		cLUSolve(mt, piv, yt, n, 1)
		var sum float64
		for i := range n {
			yi := eps() * cmplx.Abs(yt[i])
			sum += eps()*math.Abs(cr.Data[i])*cmplx.Abs(x[i].complex128()) + yi*math.Abs(br.Data[i*br.Stride])
			for j := range n {
				var e float64
				if sys.E != nil {
					e = sys.E.At(i, j)
				} else if i == j {
					e = 1
				}
				sum += yi * (ap*math.Abs(e) + aq*math.Abs(ar.Data[i*ar.Stride+j])) * cmplx.Abs(x[j].complex128())
			}
		}
		coeffs = aq*sum + eps()*math.Abs(d)
	}
	if math.IsNaN(real(h)) || math.IsInf(real(h), 0) || math.IsNaN(imag(h)) || math.IsInf(imag(h), 0) || math.IsNaN(solve) {
		return 0, 0, 0, false
	}
	return h, solve, coeffs, true
}

// A lost state may feed another state even when its own C entry is zero.
func ddSISOStateLost(sys *System, pt frequencyPoint, x []ddComplex) bool {
	n := len(x)
	br := newRealizationCopy(sys, n, 1, 1)
	v := make([]complex128, n)
	for i, z := range x {
		v[i] = z.complex128()
	}
	sc := ddScaled{br: &br, pr: real(pt.p), pi: imag(pt.p), qr: real(pt.q), qi: imag(pt.q), sigma: 1, bExp: []int{0}, x: v}
	for i, z := range v {
		if max(math.Abs(real(z)), math.Abs(imag(z))) >= 0x1p-1022 || z == 0 && !br.drives(v, i, 0, 1, 1) {
			continue
		}
		if sc.columnFails(i, 0) {
			return true
		}
	}
	return false
}

// blockTriangularSystem is sys with its states permuted, exactly, so that
// the pattern of A and E is block upper triangular (Tarjan blocks in
// reverse topological order).
func blockTriangularSystem(sys *System) *System {
	n, m, p := sys.Dims()
	pat := blas64.General{Rows: n, Cols: n, Stride: n, Data: make([]float64, n*n)}
	for i := range n {
		for j := range n {
			if sys.A.At(i, j) != 0 || sys.E != nil && sys.E.At(i, j) != 0 {
				pat.Data[i*n+j] = 1
			}
		}
	}
	blocks := tarjanBlocks(pat, n)
	perm := make([]int, 0, n)
	for _, block := range slices.Backward(blocks) {
		perm = append(perm, block...)
	}
	ps := &System{A: mat.NewDense(n, n, nil), B: mat.NewDense(n, m, nil), C: mat.NewDense(p, n, nil), D: sys.D, Dt: sys.Dt}
	permuteSquare(ps.A, sys.A, perm)
	permuteRows(ps.B, sys.B, perm)
	permuteCols(ps.C, sys.C, perm)
	if sys.E != nil {
		ps.E = mat.NewDense(n, n, nil)
		permuteSquare(ps.E, sys.E, perm)
	}
	return ps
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
