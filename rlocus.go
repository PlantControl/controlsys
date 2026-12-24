package controlsys

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"

	"plantcontrol.org/v1/gonum/mat"
)

// RootLocusResult holds the closed-loop pole trajectories of a SISO loop
// under negative feedback u = -K·y, together with the open-loop locus
// construction data.
type RootLocusResult struct {
	// Gains are the feedback gains K in ascending order.
	Gains []float64
	// Branches[b][k] is the b-th closed-loop pole at Gains[k]; branches are
	// ordered for continuity between consecutive gains.
	Branches [][]complex128
	// Breakaway lists the real break-away/break-in points of the K ≥ 0
	// locus in ascending order, each once; empty when the locus has none
	// (see RootLocus for how they are computed).
	Breakaway []complex128
	// AsymptoteAngles are the angles in radians of the asymptotes along
	// which branches leave to infinity; empty when the number of poles
	// equals the number of zeros.
	AsymptoteAngles []float64
	// DepartureAngles[i] is the departure angle in radians from the i-th
	// open-loop pole.
	DepartureAngles []float64
	// ArrivalAngles[k] is the arrival angle in radians at the k-th open-loop
	// zero.
	ArrivalAngles []float64

	centroid float64
}

// AsymptoteCentroid returns the real-axis point where the asymptotes meet.
// ok is false when the locus has no asymptotes.
func (r *RootLocusResult) AsymptoteCentroid() (centroid float64, ok bool) {
	if len(r.AsymptoteAngles) == 0 {
		return 0, false
	}
	return r.centroid, true
}

// RootLocus computes the closed-loop poles of the SISO model sys under
// negative feedback u = -K·y for each gain K, as MATLAB rlocus(sys, k). The
// closed-loop state matrix is A - B·K/(1+K·D)·C. A nil gains slice selects a
// default logarithmic grid from 1e-6 to 1e6 plus K = 0; an explicitly empty
// slice or a non-finite gain is ErrInvalidArgument. Descriptor models are
// converted with ToExplicit (singular E returns its error). Discrete delays
// are absorbed as extra states; continuous delays return ErrDelayUnsupported,
// as MATLAB requires a Pade approximation first. A model with no states
// returns ErrDimensionMismatch, and a gain with 1+K·D = 0 returns
// ErrAlgebraicLoop. When Zeros does not verify the zeros of the loop, the
// locus is returned with an error wrapping ErrAccuracyUnverified.
//
// A loop whose high-frequency gain is negative follows the 0° angle
// condition: its angles are those of the K > 0 locus of that sign.
//
// Breakaway follows python-control's root_locus break points: the real
// points of the K ≥ 0 locus where dG/ds = 0, with K = 0 at a multiple pole
// and K = ∞ at a multiple zero. MATLAB rlocus reports none.
//
// See https://www.mathworks.com/help/control/ref/dynamicsystem.rlocus.html.
func RootLocus(sys *System, gains []float64) (*RootLocusResult, error) {
	return RootLocusContext(context.Background(), sys, gains)
}

// RootLocusContext is like [RootLocus] with cancellation between gains.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func RootLocusContext(ctx context.Context, sys *System, gains []float64) (*RootLocusResult, error) {
	return runResponse(ctx, "RootLocus", func() (*RootLocusResult, error) {
		return rootLocus(ctx, sys, gains)
	})
}

func rootLocus(ctx context.Context, sys *System, gains []float64) (*RootLocusResult, error) {
	const op = "RootLocus"
	if err := requireFiniteSystem(op, sys); err != nil {
		return nil, err
	}
	if _, err := newSISOLoopModel(sys, op); err != nil {
		return nil, err
	}
	if gains != nil && len(gains) == 0 {
		return nil, fmt.Errorf("%s: gains is empty: %w", op, ErrInvalidArgument)
	}
	if err := requireFinite(op, "gains", gains...); err != nil {
		return nil, err
	}
	if gains == nil {
		gains = defaultGains()
	} else {
		gains = slices.Clone(gains)
		slices.Sort(gains)
	}
	if sys.HasDelay() {
		if sys.IsContinuous() {
			return nil, fmt.Errorf("%s: continuous model has time delays; use Pade first: %w", op, ErrDelayUnsupported)
		}
	}
	if sys.IsDescriptor() {
		exp, err := sys.storedExplicit()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op, err)
		}
		sys = exp
	}
	// The poles of an external delay are exactly 0 and it adds no zeros.
	plant, delay := sys, 0
	if sys.HasDelay() {
		if n, _, _ := sys.Dims(); n > 0 && sys.internalDelayCount() == 0 {
			delay = int(effectiveIODelayData(sys, 1, 1, true)[0])
			plant = sys.Copy()
			plant.Delay, plant.InputDelay, plant.OutputDelay = nil, nil, nil
		}
		abs, err := sys.absorbDelay()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op, err)
		}
		sys = abs
		if delay == 0 {
			plant = sys
		}
	}
	n, _, _ := sys.Dims()
	if n == 0 {
		return nil, fmt.Errorf("%s: system has no states: %w", op, ErrDimensionMismatch)
	}
	poles, err := plant.storedPencilPoles()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	poles = append(make([]complex128, delay), poles...)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	zeros, warn := plant.Zeros()
	if warn != nil && !errors.Is(warn, ErrAccuracyUnverified) {
		return nil, fmt.Errorf("%s: %w", op, warn)
	}
	eigs, loopWarn, err := locusPoles(ctx, sys, gains, poles)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	branches, err := makeBranches(ctx, eigs, n, len(gains))
	if err != nil {
		return nil, err
	}
	degree, negative := leadingGain(plant, n-delay-len(zeros))
	zeros = finiteZeros(zeros, n-delay-degree)
	breakaway, breakWarn := breakPoints(plant, delay, poles, zeros, negative)
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	phase0 := math.Pi
	if negative {
		phase0 = 0
	}
	res := &RootLocusResult{
		Gains:           gains,
		Branches:        branches,
		Breakaway:       breakaway,
		DepartureAngles: make([]float64, len(poles)),
		ArrivalAngles:   make([]float64, len(zeros)),
	}
	if diff := len(poles) - len(zeros); diff > 0 {
		res.AsymptoteAngles = make([]float64, diff)
		for k := range diff {
			res.AsymptoteAngles[k] = (float64(2*k)*math.Pi + phase0) / float64(diff)
		}
		for _, p := range poles {
			res.centroid += real(p)
		}
		for _, z := range zeros {
			res.centroid -= real(z)
		}
		res.centroid /= float64(diff)
	}
	for i, p := range poles {
		res.DepartureAngles[i] = phase0 - phaseSum(p, poles, i) + phaseSum(p, zeros, -1)
	}
	for k, z := range zeros {
		res.ArrivalAngles[k] = phase0 - phaseSum(z, zeros, k) + phaseSum(z, poles, -1)
	}
	for _, w := range []error{warn, loopWarn, breakWarn} {
		if w != nil {
			return res, fmt.Errorf("%s: %w", op, w)
		}
	}
	return res, nil
}

// phaseSum returns the sum of the phases of s − r over the roots but skip.
func phaseSum(s complex128, roots []complex128, skip int) float64 {
	sum := 0.0
	for i, r := range roots {
		if i != skip {
			sum += cmplx.Phase(s - r)
		}
	}
	return sum
}

// Forming A − κ·B·C loses the slow poles once κ·B·C exceeds the norm of A
// by strongFeedback, and keeping A and B·C apart in a pencil once by
// lostFeedback.
const (
	strongFeedback = 0x1p30
	lostFeedback   = 0x1p60
)

// locusPoles returns the poles at every gain. Those of a strong gain
// are those of the pencil [A−sI, √κ·B; √κ·C, 1], κ = K/(1+K·D).
func locusPoles(ctx context.Context, sys *System, gains []float64, poles []complex128) (eigs [][]complex128, warn, err error) {
	n, _, _ := sys.Dims()
	d := sys.D.At(0, 0)
	open, feedback := mat.Norm(sys.A, 1), mat.Norm(sys.B, 2)*mat.Norm(sys.C, 2)
	var bc mat.Dense
	bc.Mul(sys.B, sys.C)
	eigs = make([][]complex128, len(gains))
	for i, k := range gains {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if k == 0 {
			eigs[i] = poles
			continue
		}
		den := math.FMA(k, d, 1)
		if den == 0 {
			return nil, nil, fmt.Errorf("1+K·D = 0 at K=%g: %w", k, ErrAlgebraicLoop)
		}
		strength := math.Abs(k/den) * feedback
		if n > 1 && strength > strongFeedback*open {
			if z, ok := strongPoles(sys, k/den); ok {
				eigs[i] = z
				if strength > lostFeedback*open {
					warn = fmt.Errorf("closed-loop poles at K=%g: %w", k, ErrAccuracyUnverified)
				}
				continue
			}
			warn = fmt.Errorf("closed-loop poles at K=%g: %w", k, ErrAccuracyUnverified)
		}
		var m mat.Dense
		m.Scale(-k/den, &bc)
		m.Add(sys.A, &m)
		if !allFiniteDense(&m) {
			return nil, nil, fmt.Errorf("feedback matrix at K=%g: %w", k, ErrOverflow)
		}
		var eig storedEigen
		if !eig.Factorize(&m, mat.EigenNone) {
			return nil, nil, fmt.Errorf("eigenvalues of A-BKC at K=%g: %w", k, ErrSchurFailed)
		}
		eigs[i] = eig.Values(nil)
	}
	return eigs, warn, nil
}

func strongPoles(sys *System, k float64) ([]complex128, bool) {
	n, _, _ := sys.Dims()
	root := math.Sqrt(math.Abs(k))
	loop := &System{A: newDense(n+1, n+1), B: newDense(n+1, 1), C: newDense(1, n+1), D: newDense(1, 1), E: newDense(n+1, n+1), Dt: sys.Dt}
	setBlock(loop.A, 0, 0, sys.A)
	for i := range n {
		loop.E.Set(i, i, 1)
		loop.A.Set(i, n, math.Copysign(root, k)*sys.B.At(i, 0))
		loop.A.Set(n, i, root*sys.C.At(0, i))
	}
	loop.A.Set(n, n, 1)
	z, err := loop.Poles()
	return z, err == nil && len(z) == n
}

// leadingGain returns the relative degree r and whether lim s^r·G(s) is
// negative, from the first of D, C·B, C·A·B, … above rounding level. The
// computed zeros give the least degree; a rounded infinite zero lowers it.
func leadingGain(sys *System, degree int) (int, bool) {
	if d := sys.D.At(0, 0); d != 0 {
		return 0, d < 0
	}
	n, _, _ := sys.Dims()
	x, size := mat.VecDenseCopyOf(sys.B.ColView(0)), absOf(sys.B)
	a, c := absOf(sys.A), absOf(sys.C)
	fallback := false
	for k := 1; k <= n; k++ {
		h := mat.Dot(sys.C.RowView(0), x)
		if k >= degree && math.Abs(h) > 10*float64(k)*eps()*mat.Dot(c.RowView(0), size.ColView(0)) {
			return k, h < 0
		}
		if k == degree {
			fallback = h < 0
		}
		next, grown := mat.NewVecDense(n, nil), mat.NewDense(n, 1, nil)
		next.MulVec(sys.A, x)
		grown.Mul(a, size)
		x, size = next, grown
	}
	return max(degree, 0), fallback
}

// finiteZeros keeps the count smallest zeros: a zero beyond the relative
// degree is a rounded infinite one.
func finiteZeros(zeros []complex128, count int) []complex128 {
	if len(zeros) <= count {
		return zeros
	}
	zeros = slices.Clone(zeros)
	slices.SortStableFunc(zeros, func(x, y complex128) int { return cmp.Compare(cmplx.Abs(x), cmplx.Abs(y)) })
	return zeros[:max(count, 0)]
}

// breakPoints returns the real stationary points of z^−delay·G on the locus,
// the zeros of G′(s) = −C(sI−A)⁻²B, or with a delay those of
// delay·G(z) − z·G′(z) = delay·G(z) + C(zI−A)⁻¹z(zI−A)⁻¹B.
func breakPoints(sys *System, delay int, poles, zeros []complex128, negative bool) ([]complex128, error) {
	n, _, _ := sys.Dims()
	slope := &System{A: newDense(2*n, 2*n), B: newDense(2*n, 1), C: newDense(1, 2*n), D: newDense(1, 1), Dt: sys.Dt}
	setBlock(slope.A, 0, 0, sys.A)
	setBlock(slope.A, n, n, sys.A)
	setBlock(slope.B, n, 0, sys.B)
	setBlock(slope.C, 0, 0, sys.C)
	if delay == 0 {
		for i := range n {
			slope.A.Set(i, n+i, 1)
		}
	} else {
		setBlock(slope.A, 0, n, sys.A)
		for i := range n {
			slope.C.Set(0, n+i, float64(delay+1)*sys.C.At(0, i))
		}
		slope.D.Set(0, 0, float64(delay)*sys.D.At(0, 0))
	}
	balanced, _ := balancedStates(sys.A)
	norm := mat.Norm(balanced, 1)
	repeated := append(repeatedRoots(poles[delay:], norm), repeatedRoots(zeros, norm)...)
	if delay > 0 {
		repeated = append(repeated, repeatedRoot{0, 1e3 * eps() * norm})
	}
	points := []complex128{}
	add := func(s, reach float64) {
		if !slices.ContainsFunc(points, func(q complex128) bool { return math.Abs(real(q)-s) <= reach }) {
			points = append(points, complex(s, 0))
		}
	}
	for _, c := range repeated {
		if net := countNear(poles, c.at, c.reach) - countNear(zeros, c.at, c.reach); max(net, -net) >= 2 {
			add(c.at, c.reach)
		}
	}
	stationary, err := slope.zerosDetailOpt("breakaway points", false, false)
	if err != nil {
		return points, err
	}
	for _, r := range stationary.Zeros {
		near := slices.ContainsFunc(repeated, func(c repeatedRoot) bool { return cmplx.Abs(r-complex(c.at, 0)) <= c.reach })
		if !near && math.Abs(imag(r)) <= 1e-6*cmplx.Abs(r) && isOnRealAxisSegment(real(r), poles, zeros) != negative {
			add(real(r), 1e-6*cmplx.Abs(r))
		}
	}
	slices.SortFunc(points, func(x, y complex128) int { return cmp.Compare(real(x), real(y)) })
	return points, nil
}

// repeatedRoot is a real root whose computed copies lie within reach.
type repeatedRoot struct{ at, reach float64 }

// repeatedRoots returns the real multiple roots. A rounding error of ε·norm
// splits a root of multiplicity m by its m-th root.
func repeatedRoots(roots []complex128, norm float64) []repeatedRoot {
	var out []repeatedRoot
	left := slices.Clone(roots)
	for len(left) >= 2 {
		r := left[0]
		slices.SortFunc(left, func(x, y complex128) int { return cmp.Compare(cmplx.Abs(x-r), cmplx.Abs(y-r)) })
		taken := 1
		for m := len(left); m >= 2; m-- {
			var mean complex128
			for _, x := range left[:m] {
				mean += x / complex(float64(m), 0)
			}
			size := cmplx.Abs(mean)
			if size <= 1e3*eps()*norm {
				mean, size = 0, norm
			}
			reach := 2 * size * math.Pow(1e3*eps()*math.Max(1, norm/size), 1/float64(m))
			if math.Abs(imag(mean)) <= reach && !slices.ContainsFunc(left[:m], func(x complex128) bool { return cmplx.Abs(x-mean) > reach }) {
				out, taken = append(out, repeatedRoot{real(mean), reach}), m
				break
			}
		}
		left = left[taken:]
	}
	return out
}

func countNear(roots []complex128, at, reach float64) int {
	count := 0
	for _, r := range roots {
		if cmplx.Abs(r-complex(at, 0)) <= reach {
			count++
		}
	}
	return count
}

func defaultGains() []float64 {
	n := 200
	gains := make([]float64, n+1)
	gains[0] = 0
	for i := range n {
		exp := -6.0 + 12.0*float64(i)/float64(n-1)
		gains[i+1] = math.Pow(10, exp)
	}
	sort.Float64s(gains)
	return gains
}

func makeBranches(ctx context.Context, allEigs [][]complex128, nStates, nGains int) ([][]complex128, error) {
	if nStates == 0 || nGains == 0 {
		return nil, nil
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ordered := make([][]complex128, nGains)
	ordered[0] = make([]complex128, nStates)
	copy(ordered[0], allEigs[0])

	used := make([]bool, nStates)
	for gi := 1; gi < nGains; gi++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		cur := allEigs[gi]
		prev := ordered[gi-1]
		perm := make([]int, nStates)
		for i := range used {
			used[i] = false
		}

		for i := range nStates {
			bestJ := -1
			bestDist := math.Inf(1)
			for j := range nStates {
				if used[j] {
					continue
				}
				d := cmplx.Abs(prev[i] - cur[j])
				if bestJ < 0 || d < bestDist {
					bestDist = d
					bestJ = j
				}
			}
			perm[i] = bestJ
			used[bestJ] = true
		}
		row := make([]complex128, nStates)
		for i := range nStates {
			row[i] = cur[perm[i]]
		}
		ordered[gi] = row
	}

	branches := make([][]complex128, nStates)
	for b := range nStates {
		branches[b] = make([]complex128, nGains)
		for gi := range nGains {
			branches[b][gi] = ordered[gi][b]
		}
	}
	return branches, nil
}

func isOnRealAxisSegment(s float64, poles, zeros []complex128) bool {
	count := 0
	for _, r := range slices.Concat(poles, zeros) {
		if real(r) > s {
			count++
		}
	}
	return count%2 == 1
}
