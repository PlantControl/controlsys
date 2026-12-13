package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

// pidTuningBalancedPlant returns plant under the power-of-two diagonal
// similarity that balances A (DGEBAL), when A's largest entry exceeds
// geevBignum and the similarity is exact in every entry of A, B, C (and
// the internal-delay B2, C2). The transfer function is then the stored
// one exactly, while the tuning's eigenvalue, zero and closed-loop
// computations see a balanced matrix, which xGEEV no longer pre-scales
// past its small entries unless A is uniformly beyond range. Otherwise
// plant is returned unchanged.
func pidTuningBalancedPlant(plant *System) *System {
	n, _, _ := plant.Dims()
	if n == 0 || plant.IsDescriptor() || !(maxAbsEntry(plant.A) > geevBignum) {
		return plant
	}
	a := mat.DenseCopyOf(plant.A)
	raw := a.RawMatrix()
	scale := make([]float64, n)
	gonum.Implementation{}.Dgebal(lapack.Scale, n, raw.Data, raw.Stride, scale)
	exp := make([]int, n)
	trivial := true
	for i, s := range scale {
		frac, e := math.Frexp(s)
		if frac != 0.5 {
			return plant
		}
		exp[i] = e - 1
		trivial = trivial && exp[i] == 0
	}
	if trivial {
		return plant
	}
	cp := plant.Copy()
	cp.E = nil
	ok := pidScaleExact(cp.A, plant.A, func(i, j int) int { return exp[j] - exp[i] }) &&
		pidScaleExact(cp.B, plant.B, func(i, _ int) int { return -exp[i] }) &&
		pidScaleExact(cp.C, plant.C, func(_, j int) int { return exp[j] })
	if ok && plant.LFT != nil {
		ok = pidScaleExact(cp.LFT.B2, plant.LFT.B2, func(i, _ int) int { return -exp[i] }) &&
			pidScaleExact(cp.LFT.C2, plant.LFT.C2, func(_, j int) int { return exp[j] })
	}
	if !ok {
		return plant
	}
	return cp
}

// pidScaleExact sets dst[i,j] = src[i,j]·2^e(i,j) and reports whether
// every entry is exact: finite and recovered by the inverse scaling.
func pidScaleExact(dst, src *mat.Dense, e func(i, j int) int) bool {
	if src == nil {
		return true
	}
	r, c := src.Dims()
	s, d := src.RawMatrix(), dst.RawMatrix()
	for i := range r {
		for j := range c {
			x := s.Data[i*s.Stride+j]
			y := math.Ldexp(x, e(i, j))
			if math.IsInf(y, 0) || math.Ldexp(y, -e(i, j)) != x {
				return false
			}
			d.Data[i*d.Stride+j] = y
		}
	}
	return true
}
