package controlsys

import "math"

func tfNearOrigin(den []float64) bool {
	return len(den) > 1 && math.Abs(den[len(den)-1]) <= math.Sqrt(eps())*maxAbsSlice(den)
}

// A staircase reduction can move a retained simple pole by O(eps*norm(A)).
// Locate that pole from the stored A when both polynomials are linear to
// response tolerance on a disk enclosing both estimates. A nearby zero
// or a second slow pole makes the identification ambiguous.
func (sys *System) refineOriginPole(tf *TransferFunc) {
	n := sys.n()
	if sys.Dt != 0 || n < 2 || n > 16 {
		return
	}
	var full Poly
	tol := math.Sqrt(eps())
	for i, den := range tf.Den {
		k := len(den) - 1
		if !tfNearOrigin(den) || den[k-1] == 0 {
			continue
		}
		old := den[k] / den[k-1]
		if !isFinite(old) || !tfOriginSeparated(den[:k], 2*math.Abs(old), tol) {
			continue
		}
		if full == nil {
			if den[k] == 0 && isolatedZeroEigs(sys.A) > 0 {
				continue
			}
			a := sys.A.RawMatrix()
			q := make([][]dyadic, n)
			for l := range n {
				q[l] = make([]dyadic, n)
				for j, v := range a.Data[l*a.Stride : l*a.Stride+n] {
					q[l][j] = newDyadic(v)
				}
			}
			ch := dyadicCharPoly(q)
			var ok bool
			full, ok = dyadicPolyFloat(ch)
			if !ok || full[n-1] == 0 {
				return
			}
			for j, v := range full {
				if math.Abs(v) < 0x1p-1022 && ch[j].m.Sign() != 0 {
					return
				}
			}
		}
		pole := full[n] / full[n-1]
		r := 2 * math.Max(math.Abs(old), math.Abs(pole))
		if !isFinite(r) || !tfOriginSeparated(den[:k], r, tol) || !tfOriginSeparated(full[:n], r, tol) {
			continue
		}
		safe := true
		for _, num := range tf.Num[i] {
			if !tfOriginSeparated(num, r, tol) {
				safe = false
				break
			}
		}
		if !safe {
			continue
		}
		// One fixed-point step sharpens -p(0)/p'(0) to working precision.
		loc := -full[n] / real(full[:n].Eval(complex(-pole, 0)))
		value := -loc * real(Poly(den[:k]).Eval(complex(loc, 0)))
		if !isFinite(value) || math.Abs(value) < 0x1p-1022 && full[n] != 0 {
			continue
		}
		if math.Abs(value-den[k]) > tol*math.Max(math.Abs(den[k]), math.Abs(value)) {
			den[k] = value
		}
	}
}

// Bound all nonconstant terms on |s|=r relative to the constant.
// For a denominator use (p-p(0))/s.
func tfOriginSeparated(c []float64, r, tol float64) bool {
	if len(c) < 2 || r == 0 {
		return true
	}
	t := len(c) - 1
	limit := tol * math.Abs(c[t])
	if limit < 0x1p-1022 {
		return maxAbsSlice(c[:t]) == 0
	}
	tail := 0.0
	for _, x := range c[:t] {
		tail = math.FMA(tail, r, math.Abs(x))
	}
	return tail*r <= limit
}
