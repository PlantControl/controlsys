package controlsys

import (
	"context"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

const (
	delayOrderLow  = 16
	delayOrderHigh = 20
)

// The delayed signal is known throughout a cell, including its jump at
// the left endpoint. Comparing two orders checks convergence without
// giving a bound on the continuous solution.
func delayCollocation(ctx context.Context, sys, ex *System, tau, dt float64, steps int, x0 *mat.VecDense) (*mat.Dense, bool) {
	n, m, p := ex.Dims()
	if n == 0 || n > delayChainMaxExpm/delayOrderHigh || m == 0 || p == 0 || !activeDelayFeedback(ex) || ex.internalDelayCount() != 1 || !allZeroDense(ex.LFT.D22) {
		return nil, false
	}
	if !(dt > 0 && tau > dt && tau/dt < float64(steps-1)) {
		return nil, false
	}
	if m == 1 && p == 1 && !delayMatrixHasNonzero(sys.Delay) && !delaySliceHasNonzero(sys.InputDelay) && !delaySliceHasNonzero(sys.OutputDelay) {
		if count := uniformDelayCells(ex, tau, dt, steps); count > 0 {
			return checkDelayOrders(func(r int) (*mat.Dense, bool) {
				return collocateDelay(ctx, ex, tau, dt, steps, count, r, x0)
			})
		}
	}
	return gradedDelayCollocation(ctx, sys, ex, tau, dt, steps, x0)
}

func checkDelayOrders(solve func(int) (*mat.Dense, bool)) (*mat.Dense, bool) {
	a, ok := solve(delayOrderLow)
	if !ok {
		return nil, false
	}
	b, ok := solve(delayOrderHigh)
	if !ok {
		return nil, false
	}
	for j := range b.RawMatrix().Rows {
		peak, delta := 0., 0.
		x, y := a.RawRowView(j), b.RawRowView(j)
		for i, v := range y {
			peak = math.Max(peak, math.Abs(v))
			delta = math.Max(delta, math.Abs(v-x[i]))
		}
		if !(delta <= math.Sqrt(eps())*peak) {
			return nil, false
		}
	}
	return b, true
}

func uniformDelayCells(ex *System, tau, dt float64, steps int) int {
	n := ex.n()
	// Resolve the delay and limit the size of the instantaneous generator
	// per cell. A fast mode can otherwise defeat both collocation orders.
	perDelay := math.Ceil(math.Max(tau/dt, tau*(mat.Norm(ex.A, math.Inf(1))/delayOrderLow)))
	if !(perDelay >= 1 && perDelay*(delayOrderHigh+1) <= 1<<22) {
		return 0
	}
	cells := math.Ceil(float64(steps-1)*(dt/tau)*perDelay) + 1
	work := func(r float64) float64 {
		size := float64(n) * r
		width := float64(n) + r + 2
		return 2*size*size*size + width*(width-1)*cells + (r+1)*(width+6)*float64(steps)
	}
	if !(work(delayOrderLow)+work(delayOrderHigh) <= delayChainMaxWork) {
		return 0
	}
	return int(perDelay)
}

func collocateDelay(ctx context.Context, ex *System, tau, dt float64, steps, count, r int, x0 *mat.VecDense) (*mat.Dense, bool) {
	n := ex.n()
	h := tau / float64(count)
	if !(h > 0) {
		return nil, false
	}
	width := n + r + 2
	transition, ok := delayCollocationMap(ex, h, r, false)
	if !ok {
		return nil, false
	}
	tm := transition.RawMatrix()
	history := make([]float64, (r+1)*count)
	z := make([]float64, width)
	next := make([]float64, n+r+1)
	coef := make([]float64, r+1)
	if x0 == nil {
		z[n] = 1
	} else {
		for i := range n {
			z[i] = x0.AtVec(i)
		}
	}
	out := mat.NewDense(1, steps, nil)
	y := out.RawRowView(0)
	delayStep := dt / tau
	sample := func(k int) (int, float64) {
		t := float64(k) * delayStep
		near := math.Round(t)
		if math.Abs(near-t) <= gridTol*delayStep {
			return int(near) * count, 0
		}
		j := int(t)
		a := (t - float64(j)) * float64(count)
		return j*count + int(a), a - float64(int(a))
	}
	s := 0
	ix, pos := sample(0)
	dot := func(row []float64) float64 {
		v := 0.
		for j, q := range row {
			v += q * z[j]
		}
		return v
	}
	var delayed float64
	for cell := 0; s < steps; cell++ {
		if sampleContextErr(ctx, cell) != nil {
			return nil, false
		}
		if ix < cell {
			return nil, false
		}
		// Use the right limit at a jump. State interpolation here could
		// hide a small feedthrough term behind a large transient.
		atJump := 0.
		if cell%count == 0 {
			atJump = dot(ex.C.RawRowView(0)) + ex.D.At(0, 0)*z[n] + ex.LFT.D12.At(0, 0)*delayed
			delayed = dot(ex.LFT.C2.RawRowView(0)) + ex.LFT.D21.At(0, 0)*z[n]
		}
		offset := cell % count * (r + 1)
		copy(z[n+1:], history[offset:offset+r+1])
		delayRows(next, tm.Data, tm.Stride, z)
		if ix == cell {
			delayRows(coef, tm.Data[len(next)*tm.Stride:], tm.Stride, z)
			for ix == cell && s < steps {
				if pos == 0 && cell%count == 0 {
					y[s] = atJump
				} else {
					y[s] = delayLegendre(coef, pos)
				}
				s++
				ix, pos = sample(s)
			}
		}
		copy(z[:n], next[:n])
		copy(history[offset:offset+r+1], next[n:])
	}
	return out, allFiniteDense(out)
}

func delayRows(dst, a []float64, stride int, x []float64) {
	i := 0
	for ; i+4 <= len(dst); i += 4 {
		dst[i], dst[i+1], dst[i+2], dst[i+3] = delayDot4(a[i*stride:], stride, x)
	}
	for ; i < len(dst); i++ {
		row := a[i*stride : i*stride+len(x)]
		v := 0.
		for j, t := range x {
			v += row[j] * t
		}
		dst[i] = v
	}
}

// The unknown coefficients are those of h times the state derivative.
// Integrating shifted Legendre P_j contributes to P_(j±1) only for j>0.
// At Gauss nodes P_r vanishes. At right Radau nodes P_r equals P_(r-1),
// so the final row also sees the degree-r terms of the state and history.
// The output needs the full polynomial in both cases.
func delayCollocationMap(s *System, h float64, r int, radau bool) (*mat.Dense, bool) {
	n, m, p := s.Dims()
	width := n + m + r + 1
	K := mat.NewDense(r*n, r*n, nil)
	R := mat.NewDense(r*n, width, nil)
	for j := range r {
		for i := range n {
			row := j*n + i
			lhs, rhs := K.RawRowView(row), R.RawRowView(row)
			lhs[row] = 1
			for l, a := range s.A.RawRowView(i) {
				if j == 0 {
					lhs[l] -= .5 * h * a
					rhs[l] = h * a
				} else {
					lhs[(j-1)*n+l] -= h * a / float64(4*j-2)
				}
				if j+1 < r {
					lhs[(j+1)*n+l] += h * a / float64(4*j+6)
				} else if radau {
					lhs[j*n+l] -= h * a / float64(4*r-2)
				}
			}
			if j == 0 {
				for u := range m {
					rhs[n+u] = h * s.B.At(i, u)
				}
			}
			rhs[n+m+j] = h * s.LFT.B2.At(i, 0)
			if radau && j == r-1 {
				rhs[n+m+r] = rhs[n+m+j]
			}
			if radau {
				scale := 1.
				for _, z := range lhs {
					scale = math.Max(scale, math.Abs(z))
				}
				for l := range lhs {
					lhs[l] /= scale
				}
				for l := range rhs {
					rhs[l] /= scale
				}
			}
		}
	}
	var solution mat.Dense
	if err := solution.Solve(K, R); err != nil || !allFiniteDense(&solution) {
		return nil, false
	}
	v := mat.NewDense(n+(p+1)*(r+1), width, nil)
	for i := range n {
		row := v.RawRowView(i)
		copy(row, solution.RawRowView(i))
		row[i]++
	}
	// The delay channel goes first so it can be copied into the history.
	for row := -1; row < p; row++ {
		c, d := s.LFT.C2.RawRowView(0), s.LFT.D21.RawRowView(0)
		if row >= 0 {
			c, d = s.C.RawRowView(row), s.D.RawRowView(row)
		}
		for j := 0; j <= r; j++ {
			out := v.RawRowView(n + (row+1)*(r+1) + j)
			for i := range n {
				col := solution.RawRowView(max(0, j-1)*n + i)
				var higher []float64
				if j+1 < r {
					higher = solution.RawRowView((j+1)*n + i)
				}
				for l := range width {
					x := 0.
					if j == 0 {
						x = .5 * col[l]
						if l == i {
							x++
						}
					} else {
						x = col[l] / float64(4*j-2)
					}
					if j+1 < r {
						x -= higher[l] / float64(4*j+6)
					}
					out[l] += x * c[i]
				}
			}
			if j == 0 {
				for u, a := range d {
					out[n+u] += a
				}
			}
			if row >= 0 {
				out[n+m+j] += s.LFT.D12.At(row, 0)
			}
		}
	}
	return v, allFiniteDense(v)
}

func delayLegendre(c []float64, x float64) float64 {
	z := 2*x - 1
	a, b := 1., z
	y := c[0] + b*c[1]
	for j := 2; j < len(c); j++ {
		a, b = b, ((2*float64(j)-1)*z*b-float64(j-1)*a)/float64(j)
		y += b * c[j]
	}
	return y
}
