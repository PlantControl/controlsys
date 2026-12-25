package controlsys

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

const (
	delayChainTruncTol = 1e-20
	delayChainMaxExpm  = 512
	delayChainMaxWork  = 5e9
	delayChainRefine   = 100
	delayChainGrowth   = 18
	delayChainTaylor   = 18
)

// delayChain samples continuous responses of models whose internal delays
// all equal τ, exactly at t = k·dt (method of steps). With zero history,
// w(t) = Σ_{j≥1} D22^{j−1}·(C2·x + D21·u)(t − jτ), so ξ_i(t) = [x; u](t − iτ)
// obeys ξ_i' = M0·ξ_i + Σ_j Mj·ξ_{i+j}, a block upper-triangular Toeplitz
// ODE whose exponential F_j(δ) propagates the chain between samples, and
// y = Σ_i O_i·ξ_i with out = [O_0 O_1 …]. Jumps of x or of the ZOH input at
// time θ enter block i at θ + iτ.
type delayChain struct {
	na, p, blocks, order int
	tau, dt              float64
	steps                int
	gen                  []*mat.Dense
	out                  *mat.Dense
	prop                 []*mat.Dense
	expCache             map[float64][]*mat.Dense
	// A positive refine divides dt into steps h with τ = lag·h and all source
	// shifts on that grid.
	refine, lag int
	// A positive span is a step τ/lag of the history grid of a single jump,
	// from which samples off the grid are expanded.
	span float64
}

// chainSource is a train of jumps amp[k]·dir at shift + k·dt in the
// augmented chain coordinates [x; u].
type chainSource struct {
	shift float64
	dir   []float64
	amp   []float64
}

// commonInternalDelay returns the length of the internal delays of the
// explicit sys when it is a continuous model the chain samples exactly.
func commonInternalDelay(sys *System) (float64, bool) {
	if !sys.IsContinuous() || !sys.HasInternalDelay() {
		return 0, false
	}
	tau := sys.LFT.Tau[0]
	for _, v := range sys.LFT.Tau {
		if v <= 0 || math.IsInf(v, 0) || math.Abs(v-tau) > 1e-12*tau {
			return 0, false
		}
	}
	return tau, true
}

// approximateDelayHold reports that the zero-order hold of the delayed signals
// stood in for the delay chain of a model beyond its size limits.
func approximateDelayHold(sys *System) error {
	if _, ok := commonInternalDelay(sys); !ok {
		return nil
	}
	return fmt.Errorf("internal delay too short for the time span to sample exactly: %w", ErrAccuracyUnverified)
}

// newDelayChain builds the chain for the given input columns and source
// shifts. ok is false when it would exceed delayChainMaxExpm or
// delayChainMaxWork, checked in float64 before sizing so a delay far below dt
// cannot overflow the block count, or when the rounding of the block chain
// would grow by more than e^delayChainGrowth; callers then fall back to the
// approximate ZOH discretization. single is the number of sources when each
// has one jump, else 0.
func newDelayChain(sys *System, tau float64, inputs []int, dt float64, steps int, shifts []float64, single int) (*delayChain, bool) {
	n, _, p := sys.Dims()
	q := len(sys.LFT.Tau)
	k := len(inputs)
	na := n + k
	if na == 0 {
		return nil, false
	}
	blocks := math.Floor(float64(steps-1)*dt/tau+gridTol) + 1
	if blocks > delayChainMaxWork/float64(steps) {
		return nil, false
	}
	K := max(int(blocks)-1, 0)
	c := &delayChain{na: na, p: p, blocks: K + 1, tau: tau, dt: dt, steps: steps, expCache: make(map[float64][]*mat.Dense)}
	c.refine = commonGrid(dt, append(slices.Clone(shifts), tau))
	step := dt
	if c.refine > 0 {
		step = dt / float64(c.refine)
		c.lag = gridIndex(tau / step)
	}
	order := min(K, 4)

	left := mat.NewDense(q, na, nil)
	top := mat.NewDense(p, na, nil)
	gen0 := mat.NewDense(na, na, nil)
	for i := range q {
		for s := range n {
			left.Set(i, s, sys.LFT.C2.At(i, s))
		}
		for j, in := range inputs {
			left.Set(i, n+j, sys.LFT.D21.At(i, in))
		}
	}
	for i := range p {
		for s := range n {
			top.Set(i, s, sys.C.At(i, s))
		}
		for j, in := range inputs {
			top.Set(i, n+j, sys.D.At(i, in))
		}
	}
	for r := range n {
		for s := range n {
			gen0.Set(r, s, sys.A.At(r, s))
		}
		for j, in := range inputs {
			gen0.Set(r, n+j, sys.B.At(r, in))
		}
	}

	c.gen = make([]*mat.Dense, K+1)
	c.out = mat.NewDense(p, (K+1)*na, nil)
	c.gen[0] = gen0
	setBlock(c.out, 0, 0, top)
	pow := mat.NewDense(q, na, nil)
	pow.Copy(left)
	for j := 1; j <= K; j++ {
		if j > 1 {
			var next mat.Dense
			next.Mul(sys.LFT.D22, pow)
			pow.Copy(&next)
		}
		if allZeroDense(pow) {
			break
		}
		if n > 0 {
			g := mat.NewDense(na, na, nil)
			g.Slice(0, n, 0, na).(*mat.Dense).Mul(sys.LFT.B2, pow)
			c.gen[j] = g
		}
		mulBlock(c.out, 0, j*na, sys.LFT.D12, pow)
	}

	coupling := 0.0
	if K > 0 && n > 0 {
		var loop mat.Dense
		loop.Mul(absOf(sys.LFT.C2), absOf(sys.LFT.B2))
		coupling = mat.Norm(&loop, 1)
	}
	if c.refine == 0 && single > 0 && c.alignHistory(max(len(shifts), single)) {
		step = c.span
	} else if c.refine == 0 && K > 0 && n > 0 {
		if rate, ok := delayChainRate(sys); !ok || rate*float64(steps-1)*dt > delayChainGrowth {
			return nil, false
		}
	}
	// The blocks F_j may grow with j until the coupling over a step is spent.
	least := 2 * step * coupling
	for {
		if (order+1)*na > delayChainMaxExpm || c.work(order, len(shifts)) > delayChainMaxWork {
			return nil, false
		}
		c.order = order
		c.prop = c.expBlocks(step)
		if order == K || float64(order) >= least && maxAbsDense(c.prop[order]) <= delayChainTruncTol*math.Max(1, maxAbsDense(c.prop[0])) {
			return c, true
		}
		order = min(2*order, K)
	}
}

// delayChainRate returns the rate at which rounding grows along the blocks of
// the chain. Σ_i ξ_i·z^i obeys x' = (A + z·B2·(I − z·D22)⁻¹·C2)·x for every
// |z| <= 1, so it is the largest real part of an eigenvalue over the unit
// circle: that of the loop with the worst phase in place of its delay, which
// may grow where the loop itself is stable.
func delayChainRate(sys *System) (float64, bool) {
	n, _, _ := sys.Dims()
	q := len(sys.LFT.Tau)
	const points = 16
	rate := math.Inf(-1)
	m := mat.NewDense(2*n, 2*n, nil)
	for i := range points + 1 {
		im, re := math.Sincos(math.Pi * float64(i) / points)
		// Complex matrices as [Re −Im; Im Re].
		lhs, rhs := mat.NewDense(2*q, 2*q, nil), mat.NewDense(2*q, 2*n, nil)
		for r := range q {
			lhs.Set(r, r, 1)
			lhs.Set(q+r, q+r, 1)
			for c := range q {
				d := sys.LFT.D22.At(r, c)
				lhs.Set(r, c, lhs.At(r, c)-re*d)
				lhs.Set(q+r, q+c, lhs.At(q+r, q+c)-re*d)
				lhs.Set(r, q+c, im*d)
				lhs.Set(q+r, c, -im*d)
			}
			for c := range n {
				v := sys.LFT.C2.At(r, c)
				rhs.Set(r, c, re*v)
				rhs.Set(q+r, n+c, re*v)
				rhs.Set(r, n+c, -im*v)
				rhs.Set(q+r, c, im*v)
			}
		}
		var w mat.Dense
		if err := w.Solve(lhs, rhs); err != nil {
			return 0, false
		}
		for h := range 2 {
			block := m.Slice(h*n, (h+1)*n, 0, 2*n).(*mat.Dense)
			block.Mul(sys.LFT.B2, w.Slice(h*q, (h+1)*q, 0, 2*n))
			for r := range n {
				for c := range n {
					block.Set(r, h*n+c, block.At(r, h*n+c)+sys.A.At(r, c))
				}
			}
		}
		var eig mat.Eigen
		if !eig.Factorize(m, mat.EigenNone) {
			return 0, false
		}
		for _, l := range eig.Values(nil) {
			rate = math.Max(rate, real(l))
		}
	}
	return rate, true
}

// work estimates the operations of a run that keeps order blocks of the
// propagator, with one exponential per block for each source shift.
func (c *delayChain) work(order, shifts int) float64 {
	steps, na, size := float64(c.steps), float64(c.na), float64((order+1)*c.na)
	if c.span > 0 {
		return (steps*c.dt/c.span*size*na + steps*c.expansionWork()) * float64(shifts)
	}
	if c.refine > 0 {
		return steps*float64(c.refine)*size*na*float64(shifts) + 30*size*size*size
	}
	blocks := float64(c.blocks)
	return blocks*steps*size*(na+float64(shifts)) + float64(shifts*c.offsets())*30*size*size*size
}

// commonGrid returns the least number of steps into which dt divides so that
// every delay is a whole number of them, or 0 when it takes more than
// delayChainRefine.
func commonGrid(dt float64, delays []float64) int {
	for k := 1; k <= delayChainRefine; k++ {
		if !slices.ContainsFunc(delays, func(d float64) bool {
			r := d / dt * float64(k)
			return math.Abs(r-math.Round(r)) > gridTol*math.Max(1, r) || d > 0 && r < 0.5
		}) {
			return k
		}
	}
	return 0
}

// gridIndex rounds x to an index, capped beyond every grid that fits in
// memory: converting a larger float64 to int depends on the platform.
func gridIndex(x float64) int {
	return int(math.Round(math.Min(x, 1<<40)))
}

// offsets counts the distinct distances of the jumps at i·τ to the next sample.
func (c *delayChain) offsets() int {
	for i := 1; i < c.blocks; i++ {
		r := float64(i) * c.tau / c.dt
		if math.Abs(r-math.Round(r)) < gridTol {
			return i
		}
	}
	return c.blocks
}

func maxAbsDense(m *mat.Dense) float64 {
	raw := m.RawMatrix()
	v := 0.0
	for i := range raw.Rows {
		for _, x := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			v = math.Max(v, math.Abs(x))
		}
	}
	return v
}

// expBlocks returns F_0..F_order(δ), the first block row of exp(M·δ).
func (c *delayChain) expBlocks(delta float64) []*mat.Dense {
	na, J := c.na, c.order
	size := (J + 1) * na
	big := mat.NewDense(size, size, nil)
	for r := 0; r <= J; r++ {
		for j := 0; r+j <= J; j++ {
			if c.gen[j] == nil {
				continue
			}
			var blk mat.Dense
			blk.Scale(delta, c.gen[j])
			big.Slice(r*na, (r+1)*na, (r+j)*na, (r+j+1)*na).(*mat.Dense).Copy(&blk)
		}
	}
	e := expm(big, 1)
	out := make([]*mat.Dense, J+1)
	for j := range out {
		out[j] = mat.DenseCopyOf(e.Slice(0, na, j*na, (j+1)*na))
	}
	return out
}

func (c *delayChain) expAt(delta float64) []*mat.Dense {
	if f, ok := c.expCache[delta]; ok {
		return f
	}
	var f []*mat.Dense
	if delta == 0 {
		id := mat.NewDense(c.na, c.na, nil)
		for i := range c.na {
			id.Set(i, i, 1)
		}
		f = []*mat.Dense{id}
	} else {
		f = c.expBlocks(delta)
	}
	c.expCache[delta] = f
	return f
}

type chainInjection struct {
	start, block int
	vec          []float64
	amp          []float64
}

func (c *delayChain) injections(ctx context.Context, sources []chainSource) ([]chainInjection, error) {
	var out []chainInjection
	for _, s := range sources {
		if !slices.ContainsFunc(s.amp, func(a float64) bool { return a != 0 }) {
			continue
		}
		dir := mat.NewVecDense(c.na, s.dir)
		for i := range c.blocks {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			phi := s.shift + float64(i)*c.tau
			first := math.Ceil(phi/c.dt - gridTol)
			if first >= float64(c.steps) {
				break
			}
			m0 := max(int(first), 0)
			delta := float64(m0)*c.dt - phi
			if delta < gridTol*c.dt {
				delta = 0
			}
			f := c.expAt(delta)
			top := min(i, len(f)-1)
			vec := make([]float64, (top+1)*c.na)
			for j := 0; j <= top; j++ {
				seg := mat.NewVecDense(c.na, vec[(top-j)*c.na:(top-j+1)*c.na])
				seg.MulVec(f[j], dir)
			}
			out = append(out, chainInjection{start: m0, block: i - top, vec: vec, amp: s.amp})
		}
	}
	return out, nil
}

// usedBlocks counts the leading blocks that reach the outputs.
func (c *delayChain) usedBlocks() int {
	used := c.blocks
	for used > 1 && allZeroDense(c.out.Slice(0, c.p, (used-1)*c.na, used*c.na).(*mat.Dense)) {
		used--
	}
	return used
}

func (c *delayChain) generators() int {
	count := 1
	for _, g := range c.gen[1:] {
		if g != nil {
			count++
		}
	}
	return count
}

func (c *delayChain) expansionWork() float64 {
	depth := float64(delayChainTaylor + c.usedBlocks())
	return depth * depth / 2 * float64(c.generators()*c.na*c.na)
}

// alignHistory sets span so that the generator over it is of norm one at
// most and the expansion between the history samples converges at once.
func (c *delayChain) alignHistory(runs int) bool {
	norm := 0.0
	for _, g := range c.gen {
		if g != nil {
			norm += mat.Norm(g, 1)
		}
	}
	lag := math.Ceil(c.tau * math.Max(1/c.dt, norm))
	span := c.tau / lag
	c.span = span
	if c.work(min(c.blocks-1, 4), runs) > delayChainMaxWork {
		c.span = 0
		return false
	}
	c.lag = gridIndex(lag)
	return true
}

// simulateAligned is simulate for one jump, on a history grid that starts at
// the jump and divides τ.
func (c *delayChain) simulateAligned(ctx context.Context, src chainSource) (*mat.Dense, error) {
	na := c.na
	Y := mat.NewDense(c.p, c.steps, nil)
	jump := slices.IndexFunc(src.amp, func(a float64) bool { return a != 0 })
	if jump < 0 {
		return Y, nil
	}
	src.shift += float64(jump) * c.dt
	end := float64(c.steps-1)*c.dt - src.shift
	if end < -gridTol*c.dt {
		return Y, nil
	}
	count := int(math.Floor(math.Max(end, 0)/c.span+gridTol)) + 1
	z := make([]float64, count*na)
	state := func(m int) blas64.Vector {
		return blas64.Vector{N: na, Inc: 1, Data: z[m*na : (m+1)*na]}
	}
	blas64.Axpy(src.amp[jump], blas64.Vector{N: na, Inc: 1, Data: src.dir}, state(0))
	for m := 1; m < count; m++ {
		if err := sampleContextErr(ctx, m); err != nil {
			return nil, err
		}
		for j := 0; j <= c.order && m-1-j*c.lag >= 0; j++ {
			blas64.Gemv(blas.NoTrans, 1, c.prop[j].RawMatrix(), state(m-1-j*c.lag), 1, state(m))
		}
	}
	used := c.usedBlocks()
	depth := used + delayChainTaylor
	term, sum, y := make([]float64, depth*na), make([]float64, used*na), make([]float64, c.p)
	next := make([]float64, na)
	block := func(data []float64, i int) blas64.Vector {
		return blas64.Vector{N: na, Inc: 1, Data: data[i*na : (i+1)*na]}
	}
	for k := range c.steps {
		if err := sampleContextErr(ctx, k); err != nil {
			return nil, err
		}
		t := float64(k)*c.dt - src.shift
		if t < -gridTol*c.dt {
			continue
		}
		m := min(int(math.Floor(math.Max(t, 0)/c.span+gridTol)), count-1)
		delta := math.Max(t-float64(m)*c.span, 0)
		// term[i] holds the l-th Taylor term of z(t − iτ).
		blocks := min(depth, m/c.lag+1)
		clear(term)
		for i := range blocks {
			copy(term[i*na:(i+1)*na], z[(m-i*c.lag)*na:])
		}
		copy(sum, term)
		for l := 1; l <= delayChainTaylor && delta > gridTol*c.span; l++ {
			for i := range min(blocks, depth-l) {
				clear(next)
				for j := 0; j < len(c.gen) && i+j < blocks; j++ {
					if c.gen[j] != nil {
						blas64.Gemv(blas.NoTrans, delta/float64(l), c.gen[j].RawMatrix(), block(term, i+j), 1, blas64.Vector{N: na, Inc: 1, Data: next})
					}
				}
				copy(term[i*na:(i+1)*na], next)
			}
			for i := range sum {
				sum[i] += term[i]
			}
			if maxAbsSlice(term[:min(blocks, depth-l)*na]) <= 1e-17*maxAbsSlice(sum) {
				break
			}
		}
		blas64.Gemv(blas.NoTrans, 1, c.out.Slice(0, c.p, 0, used*na).(*mat.Dense).RawMatrix(), blas64.Vector{N: used * na, Inc: 1, Data: sum}, 0, blas64.Vector{N: c.p, Inc: 1, Data: y})
		Y.SetCol(k, y)
	}
	return Y, nil
}

// simulateHistory is simulate on the common grid, where every delayed state
// is a stored one: z(t+h) = Σ_j F_j(h)·z(t−jτ).
func (c *delayChain) simulateHistory(ctx context.Context, sources []chainSource) (*mat.Dense, error) {
	na, count := c.na, (c.steps-1)*c.refine+1
	Y := mat.NewDense(c.p, c.steps, nil)
	z := make([]float64, count*na)
	first := count
	for _, s := range sources {
		at := gridIndex(s.shift / c.dt * float64(c.refine))
		for k, a := range s.amp {
			m := at + k*c.refine
			if m >= count {
				break
			}
			if a == 0 {
				continue
			}
			first = min(first, m)
			blas64.Axpy(a, blas64.Vector{N: na, Inc: 1, Data: s.dir}, blas64.Vector{N: na, Inc: 1, Data: z[m*na : (m+1)*na]})
		}
	}
	state := func(m int) blas64.Vector {
		return blas64.Vector{N: na, Inc: 1, Data: z[m*na : (m+1)*na]}
	}
	y := make([]float64, c.p)
	out := c.out.RawMatrix()
	used := c.usedBlocks()
	for m := first; m < count; m++ {
		if err := sampleContextErr(ctx, m); err != nil {
			return nil, err
		}
		if m > first {
			for j := 0; j <= c.order && m-1-j*c.lag >= first; j++ {
				blas64.Gemv(blas.NoTrans, 1, c.prop[j].RawMatrix(), state(m-1-j*c.lag), 1, state(m))
			}
		}
		if m%c.refine != 0 {
			continue
		}
		clear(y)
		for i := 0; i < used && m-i*c.lag >= first; i++ {
			block := blas64.General{Rows: c.p, Cols: na, Stride: out.Stride, Data: out.Data[i*na:]}
			blas64.Gemv(blas.NoTrans, 1, block, state(m-i*c.lag), 1, blas64.Vector{N: c.p, Inc: 1, Data: y})
		}
		Y.SetCol(m/c.refine, y)
	}
	return Y, nil
}

// simulate returns the p×steps output sampled at k·dt.
func (c *delayChain) simulate(ctx context.Context, sources []chainSource) (*mat.Dense, error) {
	if c.span > 0 {
		Y := mat.NewDense(c.p, c.steps, nil)
		for _, src := range sources {
			part, err := c.simulateAligned(ctx, src)
			if err != nil {
				return nil, err
			}
			Y.Add(Y, part)
		}
		return Y, nil
	}
	if c.refine > 0 {
		return c.simulateHistory(ctx, sources)
	}
	na := c.na
	Y := mat.NewDense(c.p, c.steps, nil)
	injections, err := c.injections(ctx, sources)
	if err != nil || len(injections) == 0 {
		return Y, err
	}
	// Row i of xi is the block ξ_i; rows past hi are zero.
	xi, next := make([]float64, c.blocks*na), make([]float64, c.blocks*na)
	blocks := func(data []float64, from, to int) blas64.General {
		return blas64.General{Rows: to - from, Cols: na, Stride: na, Data: data[from*na : to*na]}
	}
	out, y := c.out.RawMatrix(), make([]float64, c.p)
	hi := -1
	for m := range c.steps {
		if err := sampleContextErr(ctx, m); err != nil {
			return nil, err
		}
		if m > 0 && hi >= 0 {
			beta := 0.0
			for j := 0; j <= min(c.order, hi); j++ {
				blas64.Gemm(blas.NoTrans, blas.Trans, 1, blocks(xi, j, hi+1), c.prop[j].RawMatrix(), beta, blocks(next, 0, hi+1-j))
				beta = 1
			}
			xi, next = next, xi
		}
		for _, inj := range injections {
			k := m - inj.start
			if k < 0 || k >= len(inj.amp) || inj.amp[k] == 0 {
				continue
			}
			base := inj.block * na
			for idx, v := range inj.vec {
				xi[base+idx] += inj.amp[k] * v
			}
			hi = max(hi, inj.block+len(inj.vec)/na-1)
		}
		if hi >= 0 {
			cols := (hi + 1) * na
			blas64.Gemv(blas.NoTrans, 1, blas64.General{Rows: c.p, Cols: cols, Stride: out.Stride, Data: out.Data}, blas64.Vector{N: cols, Inc: 1, Data: xi[:cols]}, 0, blas64.Vector{N: c.p, Inc: 1, Data: y})
			Y.SetCol(m, y)
		}
	}
	return Y, nil
}

// response runs the chain once per group of outputs sharing source shifts
// (external input/output delays) and fills rows rowOffset+r of Y.
func (c *delayChain) response(ctx context.Context, Y *mat.Dense, rowOffset int, sourcesFor func(r int) []chainSource) error {
	groups := make(map[string][]int)
	var keys []string
	sources := make(map[string][]chainSource)
	for r := range c.p {
		src := sourcesFor(r)
		var key strings.Builder
		for _, s := range src {
			fmt.Fprintf(&key, "%v,", s.shift)
		}
		if _, ok := groups[key.String()]; !ok {
			keys = append(keys, key.String())
			sources[key.String()] = src
		}
		groups[key.String()] = append(groups[key.String()], r)
	}
	yRaw := Y.RawMatrix()
	for _, key := range keys {
		out, err := c.simulate(ctx, sources[key])
		if err != nil {
			return err
		}
		for _, r := range groups[key] {
			copy(yRaw.Data[(rowOffset+r)*yRaw.Stride:(rowOffset+r)*yRaw.Stride+c.steps], out.RawRowView(r))
		}
	}
	return nil
}

func outputDelayAt(sys *System, r int) float64 {
	if sys.OutputDelay == nil {
		return 0
	}
	return sys.OutputDelay[r]
}

func inputShiftAt(sys *System, r, c int) float64 {
	s := outputDelayAt(sys, r)
	if sys.InputDelay != nil {
		s += sys.InputDelay[c]
	}
	if sys.Delay != nil {
		s += sys.Delay.At(r, c)
	}
	return s
}

// delayShifts returns the distinct source shifts of the outputs.
func delayShifts(sys *System) []float64 {
	_, m, p := sys.Dims()
	var out []float64
	for r := range p {
		out = append(out, outputDelayAt(sys, r))
		for c := range m {
			out = append(out, inputShiftAt(sys, r, c))
		}
	}
	slices.Sort(out)
	return slices.Compact(out)
}

// delayChainStandardResponse samples the step or impulse response of the
// explicit continuous sys with one common internal delay exactly. ok is false
// when the model is outside that class or too large for the chain.
func delayChainStandardResponse(ctx context.Context, sys *System, steps int, dt float64, kind standardInputResponse) (*mat.Dense, bool, error) {
	tau, ok := commonInternalDelay(sys)
	if !ok {
		return nil, false, nil
	}
	n, m, p := sys.Dims()
	Y := mat.NewDense(p*m, steps, nil)
	var c *delayChain
	for in := range m {
		var inputs []int
		dir := make([]float64, n)
		if kind == stepResponse {
			inputs, dir = []int{in}, append(dir, 1)
		} else if n > 0 {
			mat.Col(dir, in, sys.B)
		}
		if c == nil || kind == stepResponse {
			if c, ok = newDelayChain(sys, tau, inputs, dt, steps, delayShifts(sys), 1); !ok {
				return nil, false, nil
			}
		}
		if err := c.response(ctx, Y, in*p, func(r int) []chainSource {
			return []chainSource{{shift: inputShiftAt(sys, r, in), dir: dir, amp: []float64{1}}}
		}); err != nil {
			return nil, false, err
		}
	}
	return Y, true, nil
}

// delayChainForcedResponse samples the response to x0 and the ZOH input u
// (m×steps) exactly, either of them nil; input delays do not act on x0.
func delayChainForcedResponse(ctx context.Context, sys *System, x0 *mat.VecDense, u *mat.Dense, dt float64, steps int) (*mat.Dense, bool, error) {
	tau, ok := commonInternalDelay(sys)
	if !ok {
		return nil, false, nil
	}
	n, m, p := sys.Dims()
	var inputs []int
	if u != nil {
		inputs = rangeInts(m)
	}
	na := n + len(inputs)
	drive := make([]chainSource, len(inputs))
	single := len(inputs) + 1
	for in := range inputs {
		jumps := 0
		drive[in] = chainSource{dir: make([]float64, na), amp: make([]float64, steps)}
		drive[in].dir[n+in] = 1
		prev := 0.0
		for k := range steps {
			drive[in].amp[k] = u.At(in, k) - prev
			prev = u.At(in, k)
			if drive[in].amp[k] != 0 {
				jumps++
			}
		}
		if jumps > 1 {
			single = 0
		}
	}
	c, ok := newDelayChain(sys, tau, inputs, dt, steps, delayShifts(sys), single)
	if !ok {
		return nil, false, nil
	}
	var free []float64
	if x0 != nil {
		free = make([]float64, na)
		for i := range n {
			free[i] = x0.AtVec(i)
		}
	}
	Y := mat.NewDense(p, steps, nil)
	err := c.response(ctx, Y, 0, func(r int) []chainSource {
		src := make([]chainSource, 0, len(drive)+1)
		if free != nil {
			src = append(src, chainSource{shift: outputDelayAt(sys, r), dir: free, amp: []float64{1}})
		}
		for in, d := range drive {
			d.shift = inputShiftAt(sys, r, in)
			src = append(src, d)
		}
		return src
	})
	return Y, err == nil, err
}
