package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// formMatchesResponse reports whether form, a transfer function or
// zero-pole-gain form of the delay-free sys with the given roots, of them poles,
// matches the response of sys at sampled points of the frequency axis: beside
// the roots, on a decade grid over them, and far above them. An entry must
// agree to √ε of the larger of its response and its own terms
// Σ_l |C_il||X_lj| + |D_ij|, beyond what rounding of the stored data moves it
// and 4096ε of its peak between the poles. Beside a root or a pair of them
// the bar also has what rounding of their coefficients moves, a pole within
// rounding of the origin counting as one there, beside a cancelled pair too.
func formMatchesResponse(sys *System, form func(complex128) [][]complex128, roots, poles []complex128) bool {
	match, _ := compareForm(sys, form, roots, poles, 1, math.Inf(1))
	return match
}

// compareForm is formMatchesResponse also reporting whether any entry was
// compared. With slack 0 only √ε of the entry itself and its roots' rounding
// are allowed, and half of the points must be comparable. The allowance for
// the peak is at most peakShare of the largest entry at the point.
func compareForm(sys *System, form func(complex128) [][]complex128, roots, poles []complex128, slack, peakShare float64) (match, compared bool) {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 {
		return true, true
	}
	explicit := !sys.IsDescriptor()
	if explicit {
		sys = identityPencil(sys)
	}
	pts := descriptorTFProbes(sys, roots, poles)
	if sys.IsContinuous() {
		_, hi := rootBand(sys, roots)
		if hi = 1e4 * math.Max(hi, 1); !math.IsInf(hi, 0) {
			pts = append(pts, complex(0, hi))
		}
	}
	pm := p * m
	r := newSampledResponse(sys, pts)
	resp := func(k, i, j int) complex128 { return r.g[k*pm+i*m+j] + complex(sys.D.At(i, j), 0) }

	dist := func(s complex128) float64 {
		if sys.IsDiscrete() {
			s--
		}
		return cmplx.Abs(s)
	}
	lo, hi := math.Inf(1), 0.0
	for _, z := range poles {
		hi = math.Max(hi, dist(z))
	}
	for _, z := range poles {
		if w := dist(z); w > math.Sqrt(eps())*hi {
			lo = math.Min(lo, w)
		}
	}
	if hi == 0 {
		lo = 0
	}
	peak := make([]float64, pm)
	for k, s := range pts {
		if w := dist(s); !r.ok[k] || w < lo/4 || w > 4*hi {
			continue
		}
		for e := range peak {
			peak[e] = math.Max(peak[e], cmplx.Abs(resp(k, e/m, e%m)))
		}
	}

	unit := mat.Norm(sys.A, 2) / mat.Norm(sys.E, 2)
	rounding := func(s complex128) float64 {
		d1, d2, near := math.Inf(1), math.Inf(1), 0.0
		for _, z := range roots {
			if d := cmplx.Abs(s - z); d < d1 {
				d1, d2, near = d, d1, cmplx.Abs(z)
			} else if d < d2 {
				d2 = d
			}
		}
		scale := math.Max(cmplx.Abs(s), near)
		one := scale
		if s != 0 && explicit {
			small, excess, next := 0, 0, math.Inf(1)
			for _, z := range roots {
				if w := cmplx.Abs(z); w <= 1e6*near {
					small++
					excess--
				} else {
					next = math.Min(next, w)
				}
			}
			for _, z := range poles {
				if cmplx.Abs(z) <= 1e6*near {
					excess += 2
				}
			}
			if math.IsInf(next, 0) {
				next = unit
			}
			if (small <= 2 || small == 3 && excess == 1) && near < 100*eps()*next && !math.IsInf(next, 0) {
				one = math.Max(scale, next)
			}
		}
		return 16 * eps() / d1 * math.Max(one, scale*(scale/d2))
	}
	// Rounding may have moved a pole here from the origin.
	var originErrs []float64
	if !explicit && slices.ContainsFunc(poles, func(z complex128) bool { return dist(z) <= 1e3*eps()*hi }) {
		originErrs = descriptorPoleErrors(sys.A, sys.E, poles)
		for i, z := range poles {
			if dist(z) > 1e3*eps()*hi {
				originErrs[i] = 0
			}
		}
	}
	count, reach := 0, 0.0
	for k, s := range pts {
		if !r.ok[k] {
			continue
		}
		rel := rounding(s)
		if w := dist(s); !(rel < 1) || w > 0 && w < 16*eps()*lo {
			continue
		}
		for i, e := range originErrs {
			if e > 0 {
				rel += e / cmplx.Abs(s-poles[i])
			}
		}
		f := form(s)
		if f == nil {
			continue
		}
		here := 0.0
		for e := range pm {
			here = math.Max(here, cmplx.Abs(resp(k, e/m, e%m)))
		}
		capped := math.Inf(1)
		if !math.IsInf(peakShare, 1) {
			capped = peakShare * here
		}
		for i := range p {
			for j := range m {
				e, g := k*pm+i*m+j, resp(k, i, j)
				bar := math.Sqrt(eps())*math.Max(slack*r.terms[e], cmplx.Abs(g)) + slack*(r.data[e]+math.Min(4096*eps()*peak[i*m+j], capped)) + rel*cmplx.Abs(g)
				if !(cmplx.Abs(g-f[i][j]) <= bar) && !(explicit && f[i][j] == complex(sys.D.At(i, j), 0) && staticChannel(sys, i, j)) {
					return false, true
				}
			}
		}
		count++
		reach = math.Max(reach, dist(s))
	}
	// A pole far above every determined point is one the data do not fix.
	if !explicit && count > 0 && hi > 1e3*reach && descriptorERankDeficient(sys.E) {
		return false, true
	}
	return count > 0 && (slack > 0 || 2*count >= len(pts)), count > 0
}

// staticChannel reports whether no state links input j to output i of the
// explicit sys in the sparsity pattern of A, B and C. The response is then
// exactly D_ij, where a sampled one can carry rounding from the other states.
func staticChannel(sys *System, i, j int) bool {
	row := outputRow(sys, i)
	row.B = mat.DenseCopyOf(sys.B.ColView(j))
	return len(structuralStates(row, true, true)) == 0
}

// tfMatchesResponse is formMatchesResponse of tf.
func tfMatchesResponse(sys *System, tf *TransferFunc) bool {
	poles, ok := distinctRoots(tf.Den)
	if !ok {
		return false
	}
	match, compared := compareForm(sys, tf.eval, poles, poles, 1, math.Inf(1))
	if match || compared {
		return match
	}
	// No point near the poles is determined: sample beside the zeros as well.
	roots := poles
	for _, num := range tf.Num {
		zeros, ok := distinctRoots(num)
		if !ok {
			return false
		}
		roots = slices.Concat(roots, zeros)
	}
	return formMatchesResponse(sys, tf.eval, roots, poles)
}

// zpkMatchesResponse is formMatchesResponse of z.
func zpkMatchesResponse(sys *System, z *ZPK) bool {
	match, _ := compareZPK(sys, z, 1)
	return match
}

// compareZPK is compareForm of z, which may lack the poles hidden.
func compareZPK(sys *System, z *ZPK, slack float64, hidden ...complex128) (match, compared bool) {
	poles, zeros := slices.Clone(hidden), []complex128(nil)
	for i := range z.Gain {
		for j := range z.Gain[i] {
			if !slices.ContainsFunc(z.Poles[i][:j], func(q []complex128) bool { return slices.Equal(q, z.Poles[i][j]) }) {
				poles = append(poles, z.Poles[i][j]...)
			}
			zeros = append(zeros, z.Zeros[i][j]...)
		}
	}
	return compareForm(sys, func(s complex128) [][]complex128 {
		out := make([][]complex128, len(z.Gain))
		for i := range out {
			out[i] = make([]complex128, len(z.Gain[i]))
			for j, k := range z.Gain[i] {
				if k != 0 {
					out[i][j] = complex(k, 0) * matchedRootRatio(z.Zeros[i][j], z.Poles[i][j], s)
				}
			}
		}
		return out
	}, slices.Concat(poles, zeros), poles, slack, math.Inf(1))
}

// identityPencil is the explicit sys as the descriptor (A, B, C, D, I),
// delays dropped.
func identityPencil(sys *System) *System {
	n, _, _ := sys.Dims()
	return &System{A: sys.A, B: sys.B, C: sys.C, D: sys.D, E: eyeDense(n), Dt: sys.Dt}
}
