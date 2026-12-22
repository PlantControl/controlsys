package controlsys

import (
	"math"
	"math/big"
)

// Binary64 products are exact at 128 bits. Opposite rounding directions
// enclose the signed residual even when the leading terms cancel.
type splitResidualBound struct {
	x, y, prod, lo, hi big.Float
	valid              bool
}

func (b *splitResidualBound) start(v float64) {
	b.valid = isFinite(v)
	if !b.valid {
		return
	}
	b.lo.SetPrec(128).SetMode(big.ToNegativeInf).SetFloat64(v)
	b.hi.SetPrec(128).SetMode(big.ToPositiveInf).SetFloat64(v)
	b.prod.SetPrec(128)
}

func (b *splitResidualBound) add(x, y float64) {
	if !b.valid || !isFinite(x) || !isFinite(y) {
		b.valid = false
		return
	}
	b.prod.Mul(b.x.SetFloat64(x), b.y.SetFloat64(y))
	b.lo.Add(&b.lo, &b.prod)
	b.hi.Add(&b.hi, &b.prod)
}

func (b *splitResidualBound) bound(fallback float64) float64 {
	if !b.valid {
		return fallback
	}
	lo, _ := b.lo.Float64()
	hi, _ := b.hi.Float64()
	if b.lo.Sign() == 0 && b.hi.Sign() == 0 {
		return 0
	}
	return math.Nextafter(math.Max(math.Abs(lo), math.Abs(hi)), math.Inf(1))
}

func tightenSplitResidual(res, f, r, l []float64, n, n1 int) {
	n2 := n - n1
	var b splitResidualBound
	for i := range n1 {
		for j := range n2 {
			b.start(f[i*n+n1+j])
			for k := range n1 {
				b.add(f[i*n+k], r[k*n2+j])
			}
			for k := range n2 {
				b.add(-l[i*n2+k], f[(n1+k)*n+n1+j])
			}
			o := i*n2 + j
			res[o] = b.bound(res[o])
		}
	}
}

func tightenFoldResidual(res, t, x, target []float64, ldt, ldx, ld int, n, m int) {
	var b splitResidualBound
	for i := range n {
		for j := range m {
			b.start(-target[i*ld+j])
			for k := range n {
				b.add(t[i*ldt+k], x[k*ldx+j])
			}
			o := i*m + j
			res[o] = b.bound(res[o])
		}
	}
}

func tightenInputResidual(res, l, bq0, bq []float64, n1, n2, m int) {
	var b splitResidualBound
	for i := range n1 {
		for j := range m {
			q := i*m + j
			b.start(bq0[q])
			b.add(-1, bq[q])
			for k := range n2 {
				b.add(-l[i*n2+k], bq0[(n1+k)*m+j])
			}
			res[q] = b.bound(res[q])
		}
	}
}

func tightenOutputResidual(res, r, cz0, cz []float64, n1, n2, p int) {
	var b splitResidualBound
	n := n1 + n2
	for i := range p {
		for j := range n2 {
			q := i*n + n1 + j
			b.start(cz0[q])
			b.add(-1, cz[q])
			for k := range n1 {
				b.add(cz0[i*n+k], r[k*n2+j])
			}
			o := i*n2 + j
			res[o] = b.bound(res[o])
		}
	}
}

// Cancel the first fast column between the two rows at the cut.
// The rounded combination only chooses y. Test y on the original
// matrices so neither QZ nor the cancellation needs to be exact.
func splitDirectionTheta(sys *System, s, q []float64, n1 int) float64 {
	n, m, p := sys.Dims()
	if n1 <= 0 || n1 >= n || n > 16 || max(m, p) > 16 {
		return 1
	}
	a, b := s[n1*n+n1], s[(n1-1)*n+n1]
	scale := math.Max(math.Abs(a), math.Abs(b))
	if !(scale > 0) || !isFinite(scale) {
		return 1
	}
	a /= scale
	b /= scale
	var y [16]float64
	var peak float64
	for i := range n {
		y[i] = a*q[i*n+n1-1] - b*q[i*n+n1]
		peak = math.Max(peak, math.Abs(y[i]))
	}
	if !(peak > 0) || !isFinite(peak) {
		return 1
	}
	// ||yᵀX||₁/(||y||∞ max|Xᵢⱼ|) bounds ||yᵀX||₂/(||y||₂ ||X||F).
	ratio := func(x []float64, stride int) float64 {
		var sum, norm float64
		var r splitResidualBound
		for j := range n {
			r.start(0)
			for i := range n {
				v := x[i*stride+j]
				norm = math.Max(norm, math.Abs(v))
				r.add(y[i], v)
			}
			sum = math.Nextafter(sum+r.bound(math.Inf(1)), math.Inf(1))
		}
		if !(norm > 0) || !isFinite(norm) || !isFinite(sum) {
			return 1
		}
		v := math.Nextafter(sum/norm, math.Inf(1))
		return math.Nextafter(v/peak, math.Inf(1))
	}
	ar, er := sys.A.RawMatrix(), sys.E.RawMatrix()
	floor := 10 * (descriptorBar{n: n}).u() * eps()
	return math.Min(1, math.Max(floor, math.Max(ratio(ar.Data, ar.Stride), ratio(er.Data, er.Stride))))
}
