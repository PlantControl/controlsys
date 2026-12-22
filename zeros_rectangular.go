package controlsys

import (
	"fmt"
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// zerosRectangular checks a reported zero rank when a single input or
// output makes one resolved entry enough to determine the rank.
func zerosRectangular(sys *System, res *ZerosResult, b *zerosBudget) (*ZerosResult, error) {
	n, m, p := sys.Dims()
	if res.Rank != 0 || min(m, p) != 1 || n < 1 {
		return res, nil
	}
	if allZeroDense(sys.D) && (allZeroDense(sys.B) || allZeroDense(sys.C)) {
		return res, nil
	}
	model := zerosPrescale(sys)
	if model != sys && !zerosScaleExact(sys, model) {
		model = sys
	}
	if !zerosNonzeroEntry(model, b) {
		return res, nil
	}
	if z, ok := zerosRankOneRoots(model, b); ok {
		return &ZerosResult{Zeros: z, Rank: 1}, nil
	}
	return &ZerosResult{Rank: 1, Zeros: res.Zeros}, fmt.Errorf("nonzero response establishes rank one, finite zeros unresolved: %w", ErrAccuracyUnverified)
}

// zerosPrescale uses only binary scalings. A nonzero entry that loses
// bits in the subnormal range cannot regain its original significand.
func zerosScaleExact(sys, zs *System) bool {
	equal := func(a, b *mat.Dense) bool {
		x, y := a.RawMatrix(), b.RawMatrix()
		for i := range x.Rows {
			for j := range x.Cols {
				u, _ := math.Frexp(x.Data[i*x.Stride+j])
				v, _ := math.Frexp(y.Data[i*y.Stride+j])
				if u != v {
					return false
				}
			}
		}
		return true
	}
	return equal(sys.A, zs.A) && equal(sys.B, zs.B) && equal(sys.C, zs.C) && equal(sys.D, zs.D)
}

func zerosNonzeroEntry(sys *System, b *zerosBudget) bool {
	if !allZeroDense(sys.D) {
		return true
	}
	n, m, p := sys.Dims()
	for i := range p {
		for j := range m {
			entry := &System{
				A:  sys.A,
				B:  sys.B.Slice(0, n, j, j+1).(*mat.Dense),
				C:  sys.C.Slice(i, i+1, 0, n).(*mat.Dense),
				D:  sys.D.Slice(i, i+1, j, j+1).(*mat.Dense),
				Dt: sys.Dt,
			}
			r := zerosCertifyB(entry, nil, zerosModeEntry0, b)
			if r.verdict == zerosCertRefuted {
				return true
			}
			if r.capped {
				return false
			}
		}
	}
	return false
}

// The finite invariant zeros are the common roots of all maximal minors.
// Using just the channel numerators would retain spurious cancellations
// when a minor can omit a state row (or a state column in the dual).
func zerosRankOneRoots(sys *System, b *zerosBudget) ([]complex128, bool) {
	n, m, p := sys.Dims()
	if n > exactPencilMaxStates {
		return nil, false
	}
	size := n + 1
	// The determinants have order n+1. Bound their bit length as for
	// a descriptor pencil, including when prescaling would lose a term.
	l, r, ok := zerosIntegerPencil(sys, exactPencilBitBudget/size-64)
	if !ok {
		return nil, false
	}
	limit := n + max(m, p)
	indices := make([]int, size)
	for i := range indices {
		indices[i] = i
	}
	a, c := make([]*big.Int, size*size), make([]*big.Int, size*size)
	w := zerosExactWords(sys)
	cost := int64(4*size*size*size*size*size)*w*w + 50000
	var g []*big.Rat
	for {
		if !b.spend(cost) {
			return nil, false
		}
		for i, k := range indices {
			for j := range size {
				ix := k*size + j
				if p == 1 {
					ix = j*limit + k
				}
				a[i*size+j], c[i*size+j] = l[ix], r[ix]
			}
		}
		d := exactDetPoly(a, c, size, n)
		if len(d) != 0 {
			if g == nil {
				g = d
			} else {
				g = zerosRatPolyGcd(g, d)
			}
			if len(g) == 1 {
				return nil, true
			}
		}
		k := size - 1
		for k >= 0 && indices[k] == limit-size+k {
			k--
		}
		if k < 0 {
			break
		}
		indices[k]++
		for j := k + 1; j < size; j++ {
			indices[j] = indices[j-1] + 1
		}
	}
	if len(g) == 0 || !b.spend(7200*int64(len(g)-1)*int64(len(g)-1)) {
		return nil, false
	}
	z, ok := verifiedIntegerRoots(integerDescending(g))
	if !ok {
		return nil, false
	}
	sortZeros(z)
	return z, true
}
