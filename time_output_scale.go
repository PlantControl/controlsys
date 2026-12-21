package controlsys

import (
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// timeScaleSpan is the binary exponent beyond which a state or output
// scale, estimated from the stored B, C and x0, takes the time response
// into exact power-of-two coordinates (scaledTimeRun): half the float64
// exponent range, where products of the state with C or of Ad with the
// state can leave the normal range.
const timeScaleSpan = 512

// Each extra squaring of the augmented exponential can double its error.
// Keep a large B from adding 16 or more squarings to the time hold.
const timeHoldScaleMin = 16

// timeScale is the exponents of the coordinates x̃ = 2^-β·x, ỹ = 2^-(β+γ)·y
// in which scaledTimeRun simulates sys: B̃ = 2^-β·B, C̃ = 2^-γ·C,
// D̃ = 2^-(β+γ)·D, x̃0 = 2^-β·x0. 2^β is the state scale, that of B over
// that of A for a forced response and of x0 for a free one, and 2^γ the
// scale of C, each the largest entry's power of two. ok is false where
// state and output scales are within 2^±timeScaleSpan and B does not
// dominate the hold, and for internal delays and an A graded beyond
// geevBignum, which gradedTimeResponse takes into its own coordinates.
func timeScale(sys *System, x0 *mat.VecDense, forced bool) (beta, gamma int, ok bool) {
	if sys == nil || sys.A == nil || sys.LFT != nil {
		return 0, 0, false
	}
	n, m, p := sys.Dims()
	if n == 0 || p == 0 || (x0 != nil && x0.Len() != n) {
		return 0, 0, false
	}
	a, c := maxAbsDense(sys.A), maxAbsDense(sys.C)
	if !(a <= geevBignum) || c == 0 || !isFinite(c) {
		return 0, 0, false
	}
	eC := math.Ilogb(c)
	var b float64
	if forced && m > 0 {
		b = maxAbsDense(sys.B)
	}
	var ex int
	switch {
	case b != 0 && isFinite(b):
		ex = math.Ilogb(b)
		if a != 0 {
			ex -= math.Ilogb(a)
		}
	case x0 != nil:
		v := x0.RawVector()
		var peak float64
		for i := range n {
			peak = math.Max(peak, math.Abs(v.Data[i*v.Inc]))
		}
		if peak == 0 || !isFinite(peak) {
			return 0, 0, false
		}
		ex = math.Ilogb(peak)
	default:
		return 0, 0, false
	}
	largeHold := b != 0 && sys.IsContinuous() && ex >= timeHoldScaleMin
	if !largeHold && max(ex, -ex) <= timeScaleSpan && max(eC+ex, -eC-ex) <= timeScaleSpan {
		return 0, 0, false
	}
	return ex, eC, true
}

// scaledTimeRun runs the time response run of sys from x0 to tFinal, in
// the coordinates of timeScale where it applies: there state and output
// are of order one, and the output is mapped back by 2^(β+γ), which rounds
// only where y is subnormal. Stored, such a model forms the state or the
// products C·x in the subnormal range, or overflows them. The scales do
// not see the size of an input signal, so a scaled output whose peak is 0
// or itself fails the floor below runs sys as stored instead, as does a
// scaled run that returns no response. If mapping back overflows, a
// finite simulation in stored coordinates is returned unverified. If
// neither run fits, the response is unavailable. Where scaling rounds an
// entry, sys runs as stored and a nil error becomes ErrAccuracyUnverified.
// A response of a scaled sys whose output peak is 0 (unless the output is
// structurally zero) or so far in the subnormal range that (n+5)
// subnormal ulps exceed a quarter of the line 1e-7 of that peak comes
// with ErrAccuracyUnverified. Where shrinking a state or output can lose
// intermediate products, replay in stored coordinates. Only accept a
// resolved response reproduced to a quarter of the line.
func scaledTimeRun(op string, sys *System, x0 *mat.VecDense, tFinal float64, forced bool, u *mat.Dense, simulate timeRun) (*TimeResponse, error) {
	if op == "Lsim" && sys.IsDescriptor() && sys.IsDiscrete() && allZeroDense(u) {
		forced = false
	}
	driven := allInputs
	if !forced {
		driven = noInputs
	} else if op == "Lsim" {
		driven = lsimDriven(u)
	}
	beta, gamma, normalize := timeScale(sys, x0, forced)
	// A short horizon can put the whole integral below normal range
	// in steady-state coordinates. Keep B·dt resolved on the finest grid.
	if op == "Step" && tFinal > 0 && sys.n() > 0 && sys.IsContinuous() && !sys.IsDescriptor() && !sys.HasDelay() {
		lo, hi := foldExponents(sys.B)
		e := math.Ilogb(tFinal)
		if lo != math.MaxInt && lo+e-beta-math.Ilogb(autoMaxSamples) <= -1022 {
			if c := maxAbsDense(sys.C); c > 0 {
				beta, gamma, normalize = hi-min(timeScaleSpan, max(0, -e)), math.Ilogb(c), true
			}
		}
	}
	// Test products in the coordinates used for simulation. Grading
	// alone can make a balanced model look like it underflows.
	checked := func(model *System, from *mat.VecDense, tf float64) (*TimeResponse, error) {
		resp, err := simulate(model, from, tf)
		if err != nil || resp == nil || resp.Y == nil {
			return resp, err
		}
		// For a scaled-down state the stored replay below can recover
		// the weak path. Test its range in the larger coordinates.
		weak := (model == sys || beta <= 0) && (timeWeakUpdate(model, from, u, resp, forced) || forced && timeHoldResolution(model, u, resp))
		if (timeInputUnderflow(model, u, resp.T) || timeInitialUnderflow(model, from) || weak) && !structuralZeroOutput(model, from, driven) {
			return resp, fmt.Errorf("%s: a state contribution can underflow: %w", op, ErrAccuracyUnverified)
		}
		return resp, nil
	}
	run := func(model *System, from *mat.VecDense, tf float64) (*TimeResponse, error) {
		resp, err := gradedRun(op, model, from, tf, forced, checked)
		if err != nil || resp == nil || resp.Y == nil || !discreteReplayNeeded(model, len(resp.T)) || maxAbsDense(model.A) > geevBignum {
			return resp, err
		}
		if allZeroDense(resp.Y) && structuralZeroOutput(model, from, driven) {
			return resp, nil
		}
		g := gradedForm{sys: model, x0: from}
		if rerr := g.reproduced(resp, model, from, tf, simulate); rerr != nil {
			return resp, fmt.Errorf("%s: discrete recursion: %v: %w", op, rerr, ErrAccuracyUnverified)
		}
		return resp, nil
	}
	if !normalize {
		return run(sys, x0, tFinal)
	}
	n, m, p := sys.Dims()
	zeroTrace := func(resp *TimeResponse) bool {
		if sys.HasDelay() && (x0 == nil || allZeroVec(x0)) && len(resp.T) > 0 && m > 0 {
			end := resp.T[len(resp.T)-1] - resp.T[0]
			if sys.IsDiscrete() {
				end = float64(len(resp.T) - 1)
			}
			delays := effectiveIODelayData(sys, p, m, true)
			if slices.Min(delays) > end {
				return true
			}
		}
		if op == "Impulse" && sys.IsContinuous() {
			dynamics := *sys
			dynamics.D = newDense(p, m)
			return structuralZeroOutput(&dynamics, x0, driven)
		}
		return structuralZeroOutput(sys, x0, driven)
	}
	floor := func(resp *TimeResponse, err error) (*TimeResponse, error) {
		if err != nil || resp == nil || resp.Y == nil {
			return resp, err
		}
		if peak := maxAbsDense(resp.Y); subnormalPeak(peak, n) && !(peak == 0 && zeroTrace(resp)) {
			return resp, fmt.Errorf("%s: output peak %.3g is subnormal, held only to %d subnormal ulps: %w", op, peak, n+5, ErrAccuracyUnverified)
		}
		return resp, nil
	}
	scaled, sx0, ok := scaledTimeModel(sys, x0, beta, gamma)
	if !ok && !forced && requireFiniteSystem(op, sys) == nil &&
		(!sys.IsDescriptor() || sys.IsDiscrete() && !descriptorERankDeficient(sys.E)) {
		// B and D are dormant. Keep them for a singular-E reduction,
		// where they determine whether the model is proper.
		free := *sys
		free.B, free.D = newDense(n, m), newDense(p, m)
		scaled, sx0, ok = scaledTimeModel(&free, x0, beta, gamma)
	}
	if !ok {
		resp, err := floor(run(sys, x0, tFinal))
		if err == nil && resp != nil {
			err = fmt.Errorf("%s: B, C, D or x0 scaled by 2^%d (state scale 2^%d) would round an entry: %w", op, beta+gamma, beta, ErrAccuracyUnverified)
		}
		return resp, err
	}
	resp, err := run(scaled, sx0, tFinal)
	if resp == nil || resp.Y == nil || subnormalPeak(maxAbsDense(resp.Y), n) {
		stored, serr := floor(run(sys, x0, tFinal))
		if serr == nil && stored != nil && stored.Y != nil && !zeroTrace(stored) {
			return stored, fmt.Errorf("%s: scaled response unavailable at working precision: %w", op, ErrAccuracyUnverified)
		}
		return stored, serr
	}
	// A well-conditioned E can erase a normalized B in the solve.
	replay := err == nil && (sys.IsDescriptor() || (beta > 0 || beta+gamma > 0) && timeScaleReplay(scaled, sx0, u, resp))
	if !ldexpInPlace(resp.Y, beta+gamma) {
		stored, serr := run(sys, x0, tFinal)
		if stored != nil && stored.Y != nil && allFiniteDense(stored.Y) {
			if serr != nil {
				return stored, serr
			}
			return stored, fmt.Errorf("%s: scaled response exceeds float64 range, stored simulation unverified: %w", op, ErrAccuracyUnverified)
		}
		return nil, fmt.Errorf("%s: response exceeds float64 range: %w", op, ErrOverflow)
	}
	if replay {
		// A stored hold dominated by B can erase the same mode as an
		// underflowing product, so agreement would prove nothing.
		drivenHold := forced && !allZeroDense(sys.B)
		if drivenHold && sys.IsContinuous() && beta >= timeHoldScaleMin && !sys.IsDescriptor() {
			return resp, fmt.Errorf("%s: scaled products may underflow and B dominates the stored hold: %w", op, ErrAccuracyUnverified)
		}
		stored, serr := run(sys, x0, tFinal)
		if stored == nil || stored.Y == nil {
			return resp, fmt.Errorf("%s: cannot replay in stored coordinates: %w", op, ErrAccuracyUnverified)
		}
		if gap, ok := timeResponseGap(resp, stored); !ok || !(gap <= 0.25e-7) {
			if sys.IsDiscrete() || !drivenHold || sys.IsDescriptor() {
				if serr != nil {
					return stored, serr
				}
				resp = stored
			}
			return resp, fmt.Errorf("%s: response changes under scaling: %w", op, ErrAccuracyUnverified)
		}
		if serr != nil && (sys.IsDiscrete() || sys.IsDescriptor()) {
			return resp, fmt.Errorf("%s: stored replay unverified: %w", op, ErrAccuracyUnverified)
		}
	}
	return floor(resp, err)
}

// A weak path can disappear below the subnormal floor before a later
// mode amplifies it. Count the exponents of the drive and up to n−1
// couplings, including the hold interval, without forming the products.
func timeScaleReplay(sys *System, x0 *mat.VecDense, u *mat.Dense, resp *TimeResponse) bool {
	if sys.IsDiscrete() || maxAbsDense(resp.Y) < 0x1p-512 {
		return true
	}
	var initial, drive, input, path, dt int
	if len(resp.T) > 1 {
		dt = timePathStep(sys.A, resp.T[1]-resp.T[0])
	}
	if x0 != nil {
		x := x0.RawVector()
		for i := range x.N {
			if v := x.Data[i*x.Inc]; v != 0 {
				initial = min(initial, math.Ilogb(math.Abs(v)))
			}
		}
		if initial < -512 {
			return true
		}
	}
	for _, m := range []*mat.Dense{sys.A, sys.B, sys.C, sys.D, u} {
		if m == nil || m.IsEmpty() {
			continue
		}
		r := m.RawMatrix()
		lo, hi := math.Inf(1), 0.
		for i := range r.Rows {
			for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
				if v != 0 {
					x := math.Abs(v)
					lo, hi = math.Min(lo, x), math.Max(hi, x)
				}
			}
		}
		if hi == 0 {
			continue
		}
		if lo < 0x1p-512*hi || m == u && (lo < 0x1p-512 || hi >= 0x1p512) {
			return true
		}
		e := math.Ilogb(lo)
		switch m {
		case sys.A:
			path = min(0, e+dt) * (r.Rows - 1)
		case sys.B:
			drive = min(0, e, e+dt)
		case u:
			input = min(0, e)
		}
	}
	return path+min(initial, drive+input) < -1022
}

// structuralZeroOutput reports whether the output of sys is zero for any
// values of its nonzero entries: no state reached through the nonzero
// pattern of A and E from x0 or from the columns of B that driven marks is
// observed through C, and D is zero in those columns.
func structuralZeroOutput(sys *System, x0 *mat.VecDense, driven func(m int) []bool) bool {
	n, m, p := sys.Dims()
	in := driven(m)
	reached := make([]bool, n)
	var stack []int
	mark := func(i int) {
		if !reached[i] {
			reached[i] = true
			stack = append(stack, i)
		}
	}
	if x0 != nil {
		for i := range n {
			if x0.AtVec(i) != 0 {
				mark(i)
			}
		}
	}
	for j := range m {
		if !in[j] {
			continue
		}
		b, d := sys.B.RawMatrix(), sys.D.RawMatrix()
		for k := range p {
			if d.Data[k*d.Stride+j] != 0 {
				return false
			}
		}
		for i := range n {
			if b.Data[i*b.Stride+j] != 0 {
				mark(i)
			}
		}
	}
	a := sys.A.RawMatrix()
	e := a
	if sys.E != nil {
		e = sys.E.RawMatrix()
	}
	for len(stack) > 0 {
		j := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for i := range n {
			if a.Data[i*a.Stride+j] != 0 || e.Data[i*e.Stride+j] != 0 {
				mark(i)
			}
		}
	}
	c := sys.C.RawMatrix()
	for k := range p {
		for i := range n {
			if reached[i] && c.Data[k*c.Stride+i] != 0 {
				return false
			}
		}
	}
	return true
}

// allInputs marks every input driven: Step and Impulse.
func allInputs(m int) []bool {
	in := make([]bool, m)
	for j := range in {
		in[j] = true
	}
	return in
}

// noInputs marks no input driven: Initial.
func noInputs(m int) []bool { return make([]bool, m) }

// The same product can vanish in both replays while a second path
// leaves a nonzero output. Check the first state update directly.
func timeInitialUnderflow(sys *System, x0 *mat.VecDense) bool {
	if x0 == nil || sys.A == nil || !sys.IsDiscrete() || sys.IsDescriptor() || sys.LFT != nil {
		return false
	}
	a, x := sys.A.RawMatrix(), x0.RawVector()
	for j := range x.N {
		v := math.Abs(x.Data[j*x.Inc])
		if v == 0 || v >= 1 {
			continue
		}
		limit := 0x1p-1022 / v
		for i := range a.Rows {
			if e := a.Data[i*a.Stride+j]; e != 0 && math.Abs(e) < limit {
				return true
			}
		}
	}
	return false
}

// A later state update may vanish in both replays. Bound the product
// along a simple path and the effect a subnormal state can have on Y.
func timeWeakUpdate(sys *System, x0 *mat.VecDense, u *mat.Dense, resp *TimeResponse, forced bool) bool {
	if !sys.IsDiscrete() || sys.LFT != nil || sys.IsDescriptor() || len(resp.T) < 3 {
		return false
	}
	n, _, _ := sys.Dims()
	if n < 2 {
		return false
	}
	low := func(m *mat.Dense) int {
		if m == nil || m.IsEmpty() {
			return 0
		}
		a := m.RawMatrix()
		rows, cols := a.Rows, a.Cols
		if a.Stride == cols {
			rows, cols = 1, rows*cols
		}
		small := 1.
		for i := range rows {
			for _, v := range a.Data[i*a.Stride:][:cols] {
				if v = math.Abs(v); v > 0 && v < small {
					small = v
				}
			}
		}
		return math.Ilogb(small)
	}
	steps := len(resp.T) - 1
	path := low(sys.A)
	if path == 0 {
		return false
	}
	start := 0
	if x0 != nil {
		x := x0.RawVector()
		for j := range x.N {
			if v := x.Data[j*x.Inc]; v != 0 {
				start = min(start, math.Ilogb(math.Abs(v)))
			}
		}
	}
	if forced {
		start = min(start, low(sys.B)+low(u))
	}
	if start+min(n-1, steps)*path >= -1022 {
		return false
	}
	growth := float64(steps-1) * math.Log2(max(1, mat.Norm(sys.A, 1)))
	bound := -1022 + math.Log2(float64(n)*float64(n+5)*float64(steps)/0.25e-7) + math.Log2(maxAbsDense(sys.C)) + growth
	peak := maxAbsDense(resp.Y)
	if bound < math.Log2(peak) {
		return false
	}
	if peak == 0 || n > 128 || steps > 1_000_000/n/n {
		return true
	}
	// A single large entry need not repeat along a path. Propagate
	// a normal-range floor through |A| before refusing the response.
	a, c := sys.A.RawMatrix(), sys.C.RawMatrix()
	d := 0x1p-1022 * float64(n+5)
	v, w := make([]float64, n), make([]float64, n)
	for range steps {
		for i := range n {
			z := d
			for j, q := range a.Data[i*a.Stride : i*a.Stride+n] {
				z += math.Abs(q) * v[j]
			}
			w[i] = z
		}
		v, w = w, v
	}
	for i := range c.Rows {
		z := 0.
		for j, q := range c.Data[i*c.Stride : i*c.Stride+n] {
			z += math.Abs(q) * v[j]
		}
		if !(z < 0.25e-7*peak) {
			return true
		}
	}
	return false
}

// Even a well-scaled input column can leave a subnormal integral when
// the hold is mapped back. Compare a few ulps there, amplified by the
// signal and C, to the observed output.
func timeHoldResolution(sys *System, u *mat.Dense, resp *TimeResponse) bool {
	if !sys.IsContinuous() || len(resp.T) < 2 || sys.A == nil || sys.A.RawMatrix().Rows < 2 || sys.HasDelay() {
		return false
	}
	dt := resp.T[1] - resp.T[0]
	if !sys.IsDescriptor() && mat.Norm(sys.A, 1)*dt*qzLargeRatio < 1 {
		return false
	}
	drive := 1.
	if u != nil {
		drive = maxAbsDense(u)
		if drive == 0 {
			return false
		}
	}
	gain := maxAbsDense(sys.C)
	if gain == 0 || allZeroDense(sys.B) {
		return false
	}
	shift := 0
	// A folded or rotated slow block can shrink B before integration.
	// Direct triangular holds check this loss on the block itself.
	if sys.IsDescriptor() || !upperQuasiTriangular(sys.A) {
		if b := maxAbsDense(sys.B); b > 0 {
			shift = max(0, math.Ilogb(b)+math.Ilogb(dt)+1)
		}
	}
	// The rescaling is monotone, so any resolved sample suffices.
	n := sys.A.RawMatrix().Rows
	y := resp.Y.RawMatrix()
	peak := 0.
	for i := range y.Rows {
		for _, v := range y.Data[i*y.Stride:][:y.Cols] {
			if v = math.Abs(v); v <= peak {
				continue
			}
			peak = v
			if !subnormalPeak(math.Ldexp(peak/gain/drive, -shift), n) {
				return false
			}
		}
	}
	return true
}

// An input can be lost before a later state or C amplifies it.
// Repeating the same underflow in both coordinate systems is no check.
func timeInputUnderflow(sys *System, u *mat.Dense, t []float64) bool {
	if u == nil || u.IsEmpty() || sys.B == nil || sys.B.IsEmpty() || len(t) < 2 || sys.IsDescriptor() || sys.LFT != nil {
		return false
	}
	b, signal := sys.B.RawMatrix(), u.RawMatrix()
	if signal.Cols != b.Cols {
		return false
	}
	dt := 1.
	if sys.IsContinuous() {
		dt = t[1] - t[0]
	}
	for j := range b.Cols {
		small := math.Inf(1)
		for i := range b.Rows {
			if v := b.Data[i*b.Stride+j]; v != 0 {
				small = math.Min(small, math.Abs(v))
			}
		}
		if math.IsInf(small, 1) {
			continue
		}
		limit := (float64(b.Rows+5) * 0x1p-1074 / 0.25e-7) / (small * dt)
		for i := 0; i+1 < signal.Rows; i++ {
			if v := signal.Data[i*signal.Stride+j]; v != 0 && (limit > 1 || math.Abs(v) < limit) {
				return true
			}
		}
	}
	return false
}

// Move a tiny signal's exponent into B and C, leaving the hold near
// the scale of A. With a nonzero initial condition only B and D can
// take the factor without changing the free response.
func timeLsimInput(sys *System, u *mat.Dense, x0 *mat.VecDense) (*System, *mat.Dense) {
	if u == nil || u.IsEmpty() || sys == nil || sys.A == nil || sys.LFT != nil || sys.IsDescriptor() {
		return sys, u
	}
	signal := u.RawMatrix()
	var peak float64
	for i := range signal.Rows {
		for _, x := range signal.Data[i*signal.Stride : i*signal.Stride+signal.Cols] {
			if math.Abs(x) >= 0x1p-512 {
				return sys, u
			}
			peak = math.Max(peak, math.Abs(x))
		}
	}
	if !(peak > 0) || maxAbsDense(sys.A) > geevBignum {
		return sys, u
	}
	beta, _, _ := timeScale(sys, x0, true)
	shift := -math.Ilogb(peak)
	beta = min(shift, max(0, beta))
	if x0 != nil && !allZeroVec(x0) {
		beta = shift
	}
	scaled, _, ok := scaledTimeModel(sys, nil, beta, shift-beta)
	if !ok && beta != shift {
		scaled, _, ok = scaledTimeModel(sys, nil, shift, 0)
	}
	if !ok {
		return sys, u
	}
	up, ok := ldexpDenseExact(u, shift)
	if !ok {
		return sys, u
	}
	return scaled, up
}

// lsimDriven marks the inputs u drives: the columns with a nonzero entry;
// every input where u is not of m columns.
func lsimDriven(u *mat.Dense) func(m int) []bool {
	return func(m int) []bool {
		if u == nil || u.IsEmpty() {
			return noInputs(m)
		}
		r, c := u.Dims()
		if c != m {
			return allInputs(m)
		}
		in := make([]bool, m)
		raw := u.RawMatrix()
		for i := range r {
			for j, v := range raw.Data[i*raw.Stride : i*raw.Stride+c] {
				in[j] = in[j] || v != 0
			}
		}
		return in
	}
}

// subnormalPeak reports an output peak of 0, or one so far in the
// subnormal range that (n+5) subnormal ulps, the rounding of its products
// there, exceed a quarter of the line 1e-7 of it.
func subnormalPeak(peak float64, n int) bool {
	return peak == 0 || float64(n+5)*0x1p-1074 > 0.25e-7*peak
}

// scaledTimeModel is sys and x0 in the coordinates of exponents β and γ;
// ok is false where a scaling would round an entry.
func scaledTimeModel(sys *System, x0 *mat.VecDense, beta, gamma int) (*System, *mat.VecDense, bool) {
	out := *sys
	var ok bool
	if out.B, ok = ldexpDenseExact(sys.B, -beta); !ok {
		return nil, nil, false
	}
	if out.C, ok = ldexpDenseExact(sys.C, -gamma); !ok {
		return nil, nil, false
	}
	if out.D, ok = ldexpDenseExact(sys.D, -beta-gamma); !ok {
		return nil, nil, false
	}
	if x0 == nil {
		return &out, nil, true
	}
	n := x0.Len()
	sx0 := mat.NewVecDense(n, nil)
	for i := range n {
		v := x0.AtVec(i)
		w := math.Ldexp(v, -beta)
		if !normalScaled(v, w) {
			return nil, nil, false
		}
		sx0.SetVec(i, w)
	}
	return &out, sx0, true
}
