package controlsys

import (
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// differenceBound bounds ‖(I − D22·Δ(s))⁻¹‖ over Re s ≥ 0 for the difference
// operator of a neutral delay loop, +Inf where no bound is known. unstable
// reports that the operator has zeros there, and the model then infinitely
// many unstable roots. Commensurate delays are decided by the eigenvalues of
// their lifted D22, others only when |D22| has spectral radius below 1 or a
// diagonal scaling brings D22 below 1 in norm: that is the strong stability of
// Hale, which small changes of the delays do not affect.
func differenceBound(d22 *mat.Dense, tau []float64) (bound float64, unstable bool) {
	if d22 == nil || d22.IsEmpty() || allZeroDense(d22) {
		return 1, false
	}
	if k := commensurateMultiples(tau); k != nil && tau[0] > 0 {
		lifted := liftD22(d22, k)
		var eig storedEigen
		if !eig.Factorize(lifted, mat.EigenNone) {
			return math.Inf(1), false
		}
		radius := 0.0
		for _, v := range eig.Values(nil) {
			radius = max(radius, cmplx.Abs(v))
		}
		switch {
		case radius > 1+1e-9:
			return math.Inf(1), true
		case radius < 1-1e-9:
			return powerBound(lifted), false
		}
		return math.Inf(1), false
	}
	// det(I − D22·Δ(σ)) → 1 as σ → ∞, so a negative value at 0 has a real zero.
	op := mat.DenseCopyOf(d22)
	op.Apply(func(i, j int, v float64) float64 {
		if i == j {
			return 1 - v
		}
		return -v
	}, op)
	if slices.Min(tau) > 0 && mat.Det(op) < -1e-9 {
		return math.Inf(1), true
	}
	abs := mat.DenseCopyOf(d22)
	abs.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, abs)
	if bound = powerBound(abs); math.IsInf(bound, 1) {
		bound = diagonalScalingBound(d22)
	}
	return bound, false
}

// powerBound bounds ‖(I − zM)⁻¹‖ over |z| ≤ 1 by Σ‖Mᵏ‖ ≤ (Σ_{k<q}‖Mᵏ‖)/(1 −
// ‖M^q‖) for a power q with a norm below 1/2. Past k = 1024 the powers are
// squared, with the factor 1 + ‖M^k‖ for each.
func powerBound(m *mat.Dense) float64 {
	pow, sum := mat.DenseCopyOf(m), 1.0
	var next mat.Dense
	for k := 1; sum < 1e12; k++ {
		norm := mat.Norm(pow, 2)
		if norm < 0.5 {
			return sum / (1 - norm)
		}
		if k < 1024 {
			sum += norm
			next.Mul(pow, m)
		} else {
			sum *= 1 + norm
			next.Mul(pow, pow)
		}
		pow.Copy(&next)
	}
	return math.Inf(1)
}

func equalDelays(tau []float64) bool {
	for _, t := range tau {
		if t != tau[0] {
			return false
		}
	}
	return true
}

// maxLiftedOrder caps Σk_i, the order of liftD22.
const maxLiftedOrder = 64

// commensurateTol is the relative gap |τ_i·l − τ_min·k_i| up to which
// commensurateMultiples takes τ_i/τ_min = k_i/l: a few ulps, covering
// fl(k·h) and decimal literals such as 0.1 and 0.3, while ratios p/q with
// q <= maxLiftedOrder stay at least 1/maxLiftedOrder² apart.
const commensurateTol = 8 * 0x1p-52

// commensurateMultiples returns integers k_i with τ_i = k_i·h for a common
// h > 0, up to floating-point rounding (commensurateTol), and
// Σk_i <= maxLiftedOrder; all ones for equal delays, nil otherwise. As in
// MATLAB, which evaluates the frequency response at the stored delays and
// never resolves the gap, delays that are integer multiples up to rounding
// are commensurate: the lifted model, its stability and its limit at
// ω = ∞ are those of the exact multiples, whose phases ω·τ_i differ from
// the stored ones by ω·|τ_i − k_i·h| <= ω·τ_i·commensurateTol, about 2e-9
// rad at ω·τ_i = 1e6, beyond the grids scanned. A ratio further from k_i/l
// is rejected: stability that is not strong is not robust to the delays.
func commensurateMultiples(tau []float64) []int {
	if len(tau) == 0 {
		return nil
	}
	if equalDelays(tau) {
		k := make([]int, len(tau))
		for i := range k {
			k[i] = 1
		}
		return k
	}
	tmin, tmax := slices.Min(tau), slices.Max(tau)
	if !(tmin >= 0x1p-900) || !(tmax <= 0x1p900) || tmax/tmin > maxLiftedOrder {
		return nil
	}
	for l := 1; l <= maxLiftedOrder; l++ {
		sum := 0
		for _, t := range tau {
			k := math.Round(t / tmin * float64(l))
			if !nearProductsEqual(t, float64(l), tmin, k) {
				sum = -1
				break
			}
			sum += int(k)
		}
		if sum > maxLiftedOrder {
			return nil
		}
		if sum > 0 {
			k := make([]int, len(tau))
			for i, t := range tau {
				k[i] = int(math.Round(t / tmin * float64(l)))
			}
			return k
		}
	}
	return nil
}

// commensurateClasses partitions the delays into classes of commensurate
// ones, τ_i = k_i·h_c up to rounding (see commensurateMultiples) for class
// c = grp[i], greedily in index order. dim is the number of classes.
func commensurateClasses(tau []float64) (grp, k []int, dim int) {
	nd := len(tau)
	grp, k = make([]int, nd), make([]int, nd)
	if mult := commensurateMultiples(tau); mult != nil {
		copy(k, mult)
		return grp, k, min(nd, 1)
	}
	buf := make([]float64, 0, nd)
	members := func(c, n int) []float64 {
		buf = buf[:0]
		for j, g := range grp[:n] {
			if g == c {
				buf = append(buf, tau[j])
			}
		}
		return buf
	}
	for i, t := range tau {
		grp[i] = dim
		for c := range dim {
			if commensurateMultiples(append(members(c, i), t)) != nil {
				grp[i] = c
				break
			}
		}
		if grp[i] == dim {
			dim++
		}
	}
	for c := range dim {
		mult := commensurateMultiples(members(c, nd))
		for j, i := 0, 0; i < nd; i++ {
			if grp[i] == c {
				k[i] = mult[j]
				j++
			}
		}
	}
	return grp, k, dim
}

// nearProductsEqual reports |a·b − c·d| <= commensurateTol·|c·d| for
// nonnegative normal products, a·b − fl(c·d) taken exactly by fma.
func nearProductsEqual(a, b, c, d float64) bool {
	q := c * d
	return math.Abs(math.FMA(a, b, -q)) <= commensurateTol*q
}

// liftD22 returns the companion lift M of order Σk_i with
// det(I − zM) = det(I − D22·diag(z^{k_i})), whose resolvent (I − zM)⁻¹ has
// (I − D22·diag(z^{k_i}))⁻¹ as its leading nd×nd block: state i holds x_i and
// the k_i − 1 delayed copies z^m·x_i, m < k_i, after it.
func liftD22(d22 *mat.Dense, k []int) *mat.Dense {
	nd := len(k)
	n, last := 0, make([]int, nd)
	for _, ki := range k {
		n += ki
	}
	m := mat.NewDense(n, n, nil)
	row := nd
	for j, kj := range k {
		last[j] = j
		for range kj - 1 {
			m.Set(row, last[j], 1)
			last[j] = row
			row++
		}
	}
	for i := range nd {
		for j := range nd {
			m.Set(i, last[j], d22.At(i, j))
		}
	}
	return m
}

// diagonalScalingBound returns κ(S)/(1 − ‖S⁻¹MS‖) for the positive diagonal
// S = diag(e^x) that minimizes ‖S⁻¹MS‖, a convex function of x, by Osborne
// balancing and coordinate golden-section descent.
func diagonalScalingBound(m *mat.Dense) float64 {
	n, _ := m.Dims()
	src := mat.DenseCopyOf(m).RawMatrix().Data
	t := mat.NewDense(n, n, nil)
	raw := t.RawMatrix().Data
	x := make([]float64, n)
	norm := func() float64 {
		for i := range n {
			for j := range n {
				raw[i*n+j] = src[i*n+j] * math.Exp(x[j]-x[i])
			}
		}
		return spectralNorm(t)
	}
	for range 20 {
		for i := range n {
			r, c := 0.0, 0.0
			for j := range n {
				if j != i {
					r += math.Pow(src[i*n+j]*math.Exp(x[j]-x[i]), 2)
					c += math.Pow(src[j*n+i]*math.Exp(x[i]-x[j]), 2)
				}
			}
			if r > 0 && c > 0 {
				x[i] = math.Max(-30, math.Min(30, x[i]+0.25*math.Log(r/c)))
			}
		}
	}
	best := norm()
	for range 30 {
		prev := best
		for i := range n {
			xi := x[i]
			at := func(v float64) float64 {
				x[i] = v
				return -norm()
			}
			v, g := goldenMax(max(xi-4, -30), min(xi+4, 30), xi, -best, at)
			x[i] = v
			best = -g
		}
		if prev-best <= 1e-9*prev {
			break
		}
	}
	best = norm()
	kappa := math.Exp(slices.Max(x) - slices.Min(x))
	if !(best*(1+1e-10) < 1) {
		return math.Inf(1)
	}
	return kappa / (1 - best)
}
