package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

func gramianIOExponents(sys *System) (eB, eC int) {
	_, eB = math.Frexp(maxAbsDense(sys.B))
	_, eC = math.Frexp(maxAbsDense(sys.C))
	return eB, eC
}

// normIOBasis retries a lossy common B or C scaling in exact state
// coordinates. Keep every mode of A: removing a disconnected input or
// output leaves the transfer unchanged, without changing which poles
// or Lyapunov equations are checked.
func normIOBasis(sys *System, exponents func(*System) (int, int)) (*System, int, int) {
	plan := func(s *System) (b, c int, ok bool) {
		b, c = exponents(s)
		return b, c, normScaleFits(s.B, b) && normScaleFits(s.C, c)
	}
	eB, eC, ok := plan(sys)
	if ok {
		return sys, eB, eC
	}

	n, m, p := sys.Dims()
	br := newRealizationCopy(sys, n, m, p)
	out := *sys
	out.A = mat.NewDense(n, n, br.a)
	out.B = mat.NewDense(n, m, br.b)
	out.C = mat.NewDense(p, n, br.c)
	if keep := structuralStates(sys, true, true); len(keep) < n {
		for i := range n {
			if len(keep) > 0 && keep[0] == i {
				keep = keep[1:]
				continue
			}
			clear(br.b[i*m : (i+1)*m])
			for j := range p {
				br.c[j*n+i] = 0
			}
		}
		b, c, ok := plan(&out)
		if ok {
			return &out, b, c
		}

		// A tiny live output may still underflow even after the input
		// scale is fixed. Keep the improvement if neither side loses
		// range, saving the maps before balance changes them in place.
		noWorse := func(m *mat.Dense, next, old int) bool {
			return next <= old && (next >= 0 || normScaleFits(m, next))
		}
		if (b < eB || c < eC) && noWorse(out.B, b, eB) && noWorse(out.C, c, eC) {
			masked := *sys
			masked.B, masked.C = mat.DenseCopyOf(out.B), mat.DenseCopyOf(out.C)
			sys, eB, eC = &masked, b, c
		}
	}

	// Both paths can be live, with the small input amplified by a large
	// output and vice versa. A diagonal similarity changes neither gain.
	br.balance(nil)
	if b, c, ok := plan(&out); ok {
		return &out, b, c
	}
	return sys, eB, eC
}

// normScaleFits checks M·2⁻ᵉ. Even an exact shift into the subnormal
// range can leave no room for the next product, e.g. η times 1/2.
func normScaleFits(M *mat.Dense, e int) bool {
	if e <= 0 {
		return e == 0 || isFinite(math.Ldexp(maxAbsDense(M), -e))
	}
	floor := math.Ldexp(0x1p-1022, e)
	raw := M.RawMatrix()
	for i := range raw.Rows {
		for _, x := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			if x != 0 && math.Abs(x) < floor {
				return false
			}
		}
	}
	return true
}
