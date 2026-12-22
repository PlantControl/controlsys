package controlsys

import (
	"math"
	"math/big"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

const zohWideLimit = 16
const zohWidePrec = 2304

// With a large state norm the direct Taylor sum is ill-conditioned.
// Use a separate augmented exponential for each occupied exponent band
// and add the contributions before rounding back to binary64.
func bandedHoldColumn(a, b *mat.Dense, j int, dt float64, order int) []big.Float {
	n, _ := a.Dims()
	ar, br := a.RawMatrix(), b.RawMatrix()
	aug := mat.NewDense(n+order, n+order, nil)
	if order == 2 {
		raw := aug.RawMatrix()
		raw.Data[n*raw.Stride+n+1] = 1
	}
	r := aug.RawMatrix()
	sum := make([]big.Float, n)
	for i := range n {
		sum[i].SetPrec(zohWidePrec)
		for k, x := range ar.Data[i*ar.Stride : i*ar.Stride+n] {
			r.Data[i*r.Stride+k] = x * dt
		}
	}
	var x big.Float
	x.SetPrec(zohWidePrec)
	f, e := math.Frexp(dt)
	var result mat.Dense
	for top := 1024; top > -1074; top -= 384 {
		present := false
		for i := range n {
			v := br.Data[i*br.Stride+j]
			idx := i*r.Stride + n
			r.Data[idx] = 0
			if v != 0 {
				k := math.Ilogb(v)
				if top-384 <= k && k < top {
					r.Data[idx] = math.Ldexp(v, -top) * f
					present = true
				}
			}
		}
		if !present {
			continue
		}
		expGuarded(&result, aug)
		out := result.RawMatrix()
		for i := range n {
			q := out.Data[i*out.Stride+n+order-1]
			if !isFinite(q) {
				return nil
			}
			x.SetFloat64(q)
			x.SetMantExp(&x, e+top)
			sum[i].Add(&sum[i], &x)
		}
	}
	return sum
}

// wideHoldColumn evaluates dt·φₖ(A·dt)·b, k=1,2, or exp(A·dt)·eⱼ at k=0.
// At ‖A·dt‖₁ ≤ 16 the Taylor tail is below 2⁻¹⁴⁰ after 132 terms.
// The additional n terms cover paths to remote outputs.
// Above the norm cutoff only take a terminating series.
func wideHoldColumn(a, b *mat.Dense, col int, dt float64, terminating bool, order int) []big.Float {
	const prec = zohWidePrec
	n, _ := a.Dims()
	ar := a.RawMatrix()
	v, w, sum := make([]big.Float, n), make([]big.Float, n), make([]big.Float, n)
	var h, coef, x big.Float
	h.SetPrec(prec).SetFloat64(dt)
	x.SetPrec(prec)
	coef.SetPrec(prec)
	for i := range n {
		v[i].SetPrec(prec)
		w[i].SetPrec(prec)
		sum[i].SetPrec(prec)
	}
	first := order + 1
	if order == 0 {
		v[col].SetInt64(1)
	} else {
		br := b.RawMatrix()
		for i := range n {
			v[i].SetFloat64(br.Data[i*br.Stride+col])
			v[i].Mul(&v[i], &h)
			if order == 2 {
				v[i].SetMantExp(&v[i], -1)
			}
		}
	}
	for i := range n {
		sum[i].Set(&v[i])
	}
	for k := first; k <= n+132; k++ {
		coef.SetInt64(int64(k))
		coef.Quo(&h, &coef)
		done := true
		for i := range n {
			w[i].SetInt64(0)
			for j, q := range ar.Data[i*ar.Stride : i*ar.Stride+n] {
				if q != 0 && v[j].Sign() != 0 {
					x.SetFloat64(q)
					w[i].Add(&w[i], x.Mul(&x, &v[j]))
				}
			}
			w[i].Mul(&w[i], &coef)
			done = done && w[i].Sign() == 0
			sum[i].Add(&sum[i], &w[i])
		}
		if done {
			break
		}
		if terminating && k >= n+first-1 {
			return nil
		}
		v, w = w, v
	}
	return sum
}

// A live coupling of Φ may vanish even when Γ and the first samples
// are correct. The DC test cannot see that loss at an integrator.
func lostZOHTransition(sys, out *System, dt float64) bool {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 || n != out.n() {
		return false
	}
	if !zohWideBudget(n, m) {
		target := zohScaleTarget(n, mat.Norm(sys.A, 1)*dt)
		_, e := math.Frexp(dt)
		path := zohPathFloor(sys.A, e)
		used := 0
		for j := range m {
			if _, risk := zohInputScale(sys.B, j, dt, target, path); risk {
				used++
				if !zohWideBudget(n, used) {
					return true
				}
			}
		}
	}
	if n < 2 {
		return false
	}
	ar, pr := sys.A.RawMatrix(), out.A.RawMatrix()
	risk := false
	for i := range n {
		for j, x := range ar.Data[i*ar.Stride : i*ar.Stride+n] {
			if i == j {
				continue
			}
			p := pr.Data[i*pr.Stride+j]
			if x != 0 && math.Abs(x*dt) < 0x1p-970 || p != 0 && math.Abs(p) < 0x1p-480 {
				risk = true
				break
			}
		}
		if risk {
			break
		}
	}
	if !risk {
		return false
	}
	live := structuralStates(sys, true, true)
	used := 0
	for _, j := range live {
		var ref []big.Float
		for _, i := range live {
			p := pr.Data[i*pr.Stride+j]
			if i == j || math.Abs(p) >= 0x1p-970 {
				continue
			}
			// Locate the first underflow along a longer path using two
			// shorter paths still present in the stored transition.
			x := ar.Data[i*ar.Stride+j]
			check := p != 0 || x != 0 && math.Abs(x*dt) < 0x1p-970
			if !check {
				for _, k := range live {
					l, r := pr.Data[i*pr.Stride+k], pr.Data[k*pr.Stride+j]
					if l != 0 && r != 0 && math.Abs(l*r) < 0x1p-970 {
						check = true
						break
					}
				}
			}
			if !check {
				continue
			}
			if ref == nil {
				used++
				if !zohWideBudget(n, used) || !(mat.Norm(sys.A, 1)*dt <= zohWideLimit) {
					return true
				}
				ref = wideHoldColumn(sys.A, nil, j, dt, false, 0)
			}
			var diff, tol big.Float
			diff.SetPrec(192).SetFloat64(p)
			diff.Sub(&diff, &ref[i])
			tol.Abs(&ref[i])
			tol.SetMantExp(&tol, -26)
			if diff.Abs(&diff).Cmp(&tol) > 0 {
				return true
			}
		}
	}
	return false
}

// Large dense holds can square away slow modes long before the fast
// transient decays. Carry a low part through the small-step Taylor sum
// and the doublings. Only the top block of the augmented matrix is kept.
func zohDenseHold(a, b *mat.Dense, dt, norm float64) (ad, bd *mat.Dense) {
	ar, br := a.RawMatrix(), b.RawMatrix()
	n, m := ar.Rows, br.Cols
	w := n + m
	steps := math.Ilogb(norm) + 4
	small := make([]dd, n*w)
	for i := range n {
		for j, v := range ar.Data[i*ar.Stride : i*ar.Stride+n] {
			small[i*w+j] = ddProd(v, dt).ldexp(-steps)
		}
		for j, v := range br.Data[i*br.Stride : i*br.Stride+m] {
			small[i*w+n+j] = ddProd(v, dt).ldexp(-steps)
		}
	}
	mul := func(dst, x, y []dd) {
		for i := range n {
			for j := range w {
				var v dd
				for k := range n {
					v = v.add(x[i*w+k].mul(y[k*w+j]))
				}
				dst[i*w+j] = v
			}
		}
	}
	term := slices.Clone(small)
	sum := slices.Clone(small)
	tmp := make([]dd, n*w)
	// At norm <= 1/8, the first omitted state term is below 2^-150.
	for k := 2; k <= 24; k++ {
		mul(tmp, small, term)
		for i, v := range tmp {
			term[i] = v.div(dd{hi: float64(k)})
			sum[i] = sum[i].add(term[i])
		}
	}
	for i := range n {
		sum[i*w+i] = sum[i*w+i].add(dd{hi: 1})
	}
	for range steps {
		mul(tmp, sum, sum)
		for i := range n {
			for j := i*w + n; j < (i+1)*w; j++ {
				tmp[j] = tmp[j].add(sum[j])
			}
		}
		tmp, sum = sum, tmp
	}
	phi, gamma := make([]float64, n*n), make([]float64, n*m)
	for i := range n {
		for j, v := range sum[i*w : i*w+w] {
			if !isFinite(v.hi) {
				return nil, nil
			}
			if j < n {
				phi[i*n+j] = v.hi
			} else {
				gamma[i*m+j-n] = v.hi
			}
		}
	}
	return mat.NewDense(n, n, phi), mat.NewDense(n, m, gamma)
}
