package controlsys

import (
	"context"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// When all delays are equal and D22=0, only one delayed block enters
// the differential and output equations. A short row of the exponential
// can be reused at earlier samples instead of advancing a block for every
// delay in the horizon.
func responseChain(sys, explicit *System, tau float64, inputs []int, dt float64, steps int, x0 *mat.VecDense, drive *mat.Dense) (*delayChain, bool) {
	shifts := delayShiftCount(sys)
	c, ok := newDelayChain(explicit, tau, inputs, dt, steps, shifts)
	if ok && c.order == c.blocks-1 {
		return c, true
	}
	if !allZeroDense(explicit.LFT.D22) || delayMatrixHasNonzero(sys.Delay) || delaySliceHasNonzero(sys.InputDelay) || delaySliceHasNonzero(sys.OutputDelay) {
		return c, ok
	}
	amplitude := 1.
	if x0 != nil {
		amplitude = max(amplitude, mat.Norm(x0, math.Inf(1)))
	}
	if drive != nil {
		amplitude = max(amplitude, maxAbsDense(drive))
	}
	if ok {
		bound := c.historyBound()
		if bound.b == 0 || bound.order(dt, c.order, amplitude) != 0 {
			return c, true
		}
	}
	if h, valid := historyChain(explicit, tau, inputs, dt, steps, amplitude); valid {
		return h, true
	}
	// A small last block can stop the search before the norm bound
	// certifies its tail. A complete chain has no omitted terms.
	if !ok || c.blocks > delayChainMaxExpm/c.na {
		return nil, false
	}
	// Earlier trials double the order. Their cubic setup costs together
	// are bounded by twice the cost of the last trial.
	spent := 2 * delayChainWork(1, 0, float64(c.order), float64(c.na), 1)
	order := c.blocks - 1
	if spent+delayChainWork(float64(c.blocks), float64(steps), float64(order), float64(c.na), float64(shifts)) > delayChainMaxWork {
		return nil, false
	}
	c.order = order
	c.prop = c.expBlocks(dt)
	return c, true
}

// With D22=0 the only generator blocks are M0=[A B; 0 0] and
// M1=[F G; 0 0]. B and G can enter a product only on the right.
// Collecting terms with j delayed factors in the exponential gives
// ||F_j||∞ ≤ exp(h a) h^j ||F||^(j−1) (||M1||+h||F|| ||B||)/j!,
// where a is the nonnegative part of the logarithmic infinity norm of A.
// Bound the tail geometrically once the ratio falls below one. A small
// computed block by itself can precede the peak of this series.
type historyLimit struct{ a, b, g, drive, output float64 }

func (c *delayChain) historyBound() historyLimit {
	if c.gen[1] == nil {
		return historyLimit{}
	}
	norm := func(m *mat.Dense) float64 { return mat.Norm(m, math.Inf(1)) }
	gain := norm(c.out[0])
	if c.out[1] != nil {
		gain += norm(c.out[1])
	}
	block := func(m *mat.Dense, lo, hi int) float64 {
		var v float64
		for i := range c.n {
			var sum float64
			for _, x := range m.RawRowView(i)[lo:hi] {
				sum += math.Abs(x)
			}
			v = max(v, sum)
		}
		return v
	}
	var a float64
	for i := range c.n {
		row := c.gen[0].RawRowView(i)[:c.n]
		var off float64
		for j, x := range row {
			if i != j && x != 0 {
				off = math.Nextafter(off+math.Abs(x), math.Inf(1))
			}
		}
		a = max(a, math.Nextafter(row[i]+off, math.Inf(1)))
	}
	return historyLimit{
		a:      a,
		b:      block(c.gen[1], 0, c.n),
		g:      norm(c.gen[1]),
		drive:  block(c.gen[0], c.n, c.na),
		output: max(1., gain),
	}
}

func (u historyLimit) order(h float64, limit int, amplitude float64) int {
	x := u.b * h
	if !(x < float64(limit+2) && u.a*h < 700 && h > 0) {
		return 0
	}
	// Include both the excitation and the readout. Weak couplings can be
	// the only path from a large initial condition to the output.
	lh := math.Log2(h)
	step := math.Log2(u.b) + lh
	gain := math.Log2(u.g)
	if u.drive > 0 {
		gain = 1 + max(gain, step+math.Log2(u.drive))
	}
	logTail := u.a*h*math.Log2E + gain + lh + math.Log2(u.output) + math.Log2(max(1., amplitude))
	for j := 1; j <= limit; j++ {
		logTail += step - math.Log2(float64(j+1))
		if ratio := x / float64(j+2); ratio < 1 && logTail <= math.Log2(delayChainTruncTol*(1-ratio)) {
			return j
		}
	}
	return 0
}

func historyChain(sys *System, tau float64, inputs []int, dt float64, steps int, amplitude float64) (*delayChain, bool) {
	n, _, _ := sys.Dims()
	na := n + len(inputs)
	if n == 0 || na > delayChainMaxExpm/2 || !allZeroDense(sys.LFT.D22) || !(dt > 0 && tau/dt > gridTol && tau/dt <= float64(steps-1)) {
		return nil, false
	}
	c := delayBlocks(sys, tau, inputs, dt, steps, 1)
	u := c.historyBound()
	if !(u.b > 0) {
		return nil, false
	}
	// Try powers of two and every subdivision aligning the delayed jumps.
	// On an aligned grid only row zero needs an exponential.
	for sub := 1; sub <= 4096; sub++ {
		count := float64(steps-1)*float64(sub) + 1
		if count*float64(na*na) > delayChainMaxWork {
			break
		}
		h := dt / float64(sub)
		if !(h > 0) {
			break
		}
		delay := tau / h
		if math.IsInf(delay, 1) {
			break
		}
		aligned := math.Round(delay) == delay
		if !aligned && sub&(sub-1) != 0 {
			continue
		}
		j := u.order(h, delayChainMaxExpm/na-1, amplitude)
		// Zero history removes every block whose delay exceeds the horizon.
		for j > 0 && float64(j)*delay-gridTol > count-1 {
			j--
		}
		if j == 0 {
			continue
		}
		size := float64((j + 1) * na)
		work := size * size * (count + float64(2*j+1)*30*size)
		if aligned {
			work = size * (count*float64(na+1) + 30*size*size)
		}
		span := math.Ceil(float64(j)*delay-gridTol) + 1
		storage := min(span, count) * size
		if aligned {
			storage = (span + 1) * float64(na)
		}
		if work > delayChainMaxWork || storage > 1<<22 {
			continue
		}
		c.gen = append(c.gen, make([]*mat.Dense, j-1)...)
		c.order, c.dt, c.steps, c.substeps = j, h, int(count), sub
		c.prop = c.expBlocks(h)
		return c, true
	}
	return nil, false
}

type historyJump struct {
	lag      int
	vec, amp []float64
}
type historyRow struct {
	lag   int
	exp   []*mat.Dense
	jumps []historyJump
}

// Row i at sample m is z(m·dt−iτ), z=[x;u]. Start at the last grid
// point before that time and propagate by the fractional remainder.
// Row zero starts one full step back. A jump delayed by jτ is added
// only if it falls after that grid point.
func (c *delayChain) historyRows(sources []chainSource) ([]historyRow, int) {
	lag := make([]int, 2*c.order+1)
	rem := make([]float64, len(lag))
	for j := range lag {
		t := float64(j) * (c.tau / c.dt)
		lag[j] = int(min(float64(c.steps), math.Ceil(t-gridTol)))
		if lag[j] >= c.steps {
			continue
		}
		delta := (float64(lag[j]) - t) * c.dt
		if delta > gridTol*c.dt {
			rem[j] = delta
		}
	}
	rows := make([]historyRow, 0, c.order+1)
	span := 2
	for i := 0; i <= c.order && lag[i] < c.steps; i++ {
		r := historyRow{lag: lag[i]}
		if i == 0 {
			r.lag, r.exp = 1, c.prop
		} else if rem[i] > 0 {
			r.exp = c.expAt(rem[i])
		}
		span = max(span, 1+r.lag)
		for j := 0; j <= c.order; j++ {
			if lag[i+j] >= c.steps || lag[i+j]-r.lag >= lag[j] {
				continue
			}
			exp := c.expAt(rem[i+j])
			if j >= len(exp) {
				continue
			}
			for _, s := range sources {
				var v mat.VecDense
				v.MulVec(exp[j], mat.NewVecDense(c.na, s.dir))
				r.jumps = append(r.jumps, historyJump{lag[i+j], v.RawVector().Data, s.amp})
			}
		}
		rows = append(rows, r)
	}
	return rows, span
}

func (c *delayChain) simulateHistory(ctx context.Context, sources []chainSource, Y *mat.Dense, rowOffset int, outputs []int) error {
	rows, span := c.historyRows(sources)
	limit := len(rows)
	delay := c.tau / c.dt
	if delay == math.Round(delay) {
		// Each delayed row already exists in the sampled history.
		// Reserve one more slot for propagation from one step back.
		rows = rows[:1]
		span++
	}
	width := len(rows) * c.na
	buf := make([]float64, span*width)
	sample := func(m int) []float64 { off := m % span * width; return buf[off : off+width] }
	read := func(m, j int) []float64 {
		if len(rows) == 1 {
			m -= j * int(delay)
			j = 0
		}
		if m < 0 {
			return nil
		}
		return sample(m)[j*c.na : (j+1)*c.na]
	}
	y := Y.RawMatrix()
	for m := range c.steps {
		if err := sampleContextErr(ctx, m); err != nil {
			return err
		}
		z := sample(m)
		clear(z)
		for i, r := range rows {
			dst := z[i*c.na : (i+1)*c.na]
			if m >= r.lag {
				if r.exp == nil {
					copy(dst, sample(m-r.lag))
				} else {
					for j, f := range r.exp[:min(len(r.exp), limit)] {
						x := read(m-r.lag, j)
						if x == nil {
							break
						}
						for k := range c.na {
							var sum float64
							for l, a := range f.RawRowView(k) {
								sum += a * x[l]
							}
							dst[k] += sum
						}
					}
				}
			}
			for _, v := range r.jumps {
				k := m - v.lag
				if k < 0 || k%c.substeps != 0 {
					continue
				}
				k /= c.substeps
				if k >= len(v.amp) || v.amp[k] == 0 {
					continue
				}
				for l, a := range v.vec {
					dst[l] += a * v.amp[k]
				}
			}
		}
		if m%c.substeps != 0 {
			continue
		}
		for _, r := range outputs {
			var sum float64
			for j, o := range c.out[:min(2, limit)] {
				if o == nil {
					continue
				}
				x := read(m, j)
				if x == nil {
					continue
				}
				for l, a := range o.RawRowView(r) {
					sum += a * x[l]
				}
			}
			y.Data[(rowOffset+r)*y.Stride+m/c.substeps] = sum
		}
	}
	return nil
}
