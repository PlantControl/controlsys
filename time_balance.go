package controlsys

import (
	"context"
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// gradedForm is the model a time response simulates in place of a graded
// sys: x̃ = 2^-β·T·x with T = diag(2^sᵢ), Ã = T·A·T⁻¹, B̃ = 2^-β·T·B,
// C̃ = C·T⁻¹, D̃ = 2^-β·D, so y = 2^scale·ỹ with scale = β, and every entry
// is the stored one times a power of two.
type gradedForm struct {
	sys        *System
	x0         *mat.VecDense
	s          []int
	scale      int
	graded     bool
	unverified bool
	why        string
}

// gradedTimeResponse prepares sys and x0 for a time response. A model whose
// A has an entry above geevBignum is simulated in exact power-of-two
// coordinates (gradedForm): T balances A without regard to B and C, and a
// B̃ larger than the balanced A is scaled down to its size, so that neither
// the grading of A nor the size of B reaches the discretization's norm.
// Descriptor and internal-delay models, and a scaling that would round an
// entry, are simulated as stored with unverified set.
func gradedTimeResponse(sys *System, x0 *mat.VecDense) gradedForm {
	g := gradedForm{sys: sys, x0: x0}
	if sys == nil || sys.A == nil {
		return g
	}
	n, m, p := sys.Dims()
	if n == 0 || !(maxAbsEntry(sys.A) > geevBignum) || (x0 != nil && x0.Len() != n) {
		return g
	}
	g.graded = true
	if sys.IsDescriptor() || sys.LFT != nil {
		g.unverified, g.why = true, "descriptor or internal-delay model"
		return g
	}
	br := newRealizationCopy(sys, n, m, p)
	t := make([]float64, n)
	for i := range t {
		t[i] = 1
	}
	br.balanceWeighted(t, 0, 0)
	s := make([]int, n)
	for i, v := range t {
		s[i] = math.Ilogb(v)
	}
	beta := 0
	if e, ok := ilogbNonzero(br.b); ok {
		beta = max(0, e-ilogbOf(br.a))
	}
	return g.at(s, beta)
}

// at is g in the coordinates of exponents s and β, unverified where one
// would round an entry.
func (g gradedForm) at(s []int, beta int) gradedForm {
	sys, x0 := g.sys, g.x0
	n, m, p := sys.Dims()
	out := sys.Copy()
	ok := true
	scale := func(dst, src *mat.Dense, row func(int) int, col func(int) int) {
		if src == nil || !ok {
			return
		}
		r, c := src.Dims()
		sr, dr := src.RawMatrix(), dst.RawMatrix()
		for i := range r {
			for j := range c {
				v := sr.Data[i*sr.Stride+j]
				w := math.Ldexp(v, row(i)+col(j))
				if !normalScaled(v, w) {
					ok = false
					return
				}
				dr.Data[i*dr.Stride+j] = w
			}
		}
	}
	si := func(i int) int { return s[i] }
	neg := func(j int) int { return -s[j] }
	zero := func(int) int { return 0 }
	scale(out.A, sys.A, si, neg)
	if m > 0 {
		scale(out.B, sys.B, si, func(int) int { return -beta })
	}
	if p > 0 {
		scale(out.C, sys.C, zero, neg)
	}
	scale(out.D, sys.D, zero, func(int) int { return -beta })
	if !ok {
		g.unverified, g.why = true, "scaling would round an entry"
		return g
	}
	if x0 != nil {
		xs := mat.NewVecDense(n, nil)
		for i := range n {
			v := x0.AtVec(i)
			w := math.Ldexp(v, s[i]-beta)
			if !normalScaled(v, w) {
				g.unverified, g.why = true, "scaling would round an entry of x0"
				return g
			}
			xs.SetVec(i, w)
		}
		g.x0 = xs
	}
	g.sys, g.s, g.scale = out, s, beta
	return g
}

// shifted is g in coordinates shifted from g's by small powers of two per
// state: the same model, rounded differently.
func (g gradedForm) shifted(sys *System, x0 *mat.VecDense) gradedForm {
	s := make([]int, len(g.s))
	for i, v := range g.s {
		s[i] = v + (i*7)%5 - 2
	}
	return gradedForm{sys: sys, x0: x0, graded: true}.at(s, g.scale)
}

// ilogbOf is the binary exponent of the largest |v|, 0 if all are zero.
func ilogbOf(v []float64) int {
	e, _ := ilogbNonzero(v)
	return e
}

func ilogbNonzero(v []float64) (int, bool) {
	big := 0.0
	for _, x := range v {
		big = math.Max(big, math.Abs(x))
	}
	if big == 0 || math.IsInf(big, 0) || math.IsNaN(big) {
		return 0, false
	}
	return math.Ilogb(big), true
}

// ldexpDenseExact returns m·2^e, false if an entry would leave the normal range.
func ldexpDenseExact(m *mat.Dense, e int) (*mat.Dense, bool) {
	if m == nil {
		return nil, true
	}
	r, c := m.Dims()
	if r == 0 || c == 0 {
		return mat.DenseCopyOf(m), true
	}
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		for j, v := range src.Data[i*src.Stride : i*src.Stride+c] {
			w := math.Ldexp(v, e)
			if !normalScaled(v, w) {
				return nil, false
			}
			dst.Data[i*dst.Stride+j] = w
		}
	}
	return out, true
}

// normalScaled reports whether w, a power-of-two scaling of v, kept v
// exactly: v is zero or w is finite and normal.
func normalScaled(v, w float64) bool {
	return v == 0 || (!math.IsInf(w, 0) && !math.IsNaN(w) && math.Abs(w) >= 0x1p-1022)
}

// gradedRun runs the time response run of sys from x0 to tFinal in the
// coordinates of gradedTimeResponse and maps it back (result). Where that
// yields no response, sys runs as stored: its error, or its response with
// ErrAccuracyUnverified. forced marks a response to the inputs.
func gradedRun(op string, sys *System, x0 *mat.VecDense, tFinal float64, forced bool, run timeRun) (*TimeResponse, error) {
	g := gradedTimeResponse(sys, x0)
	if !g.graded {
		return run(sys, x0, tFinal)
	}
	resp, err := g.result(op, sys, x0, tFinal, forced, run)
	if resp != nil || g.sys == sys {
		return resp, err
	}
	stored, serr := run(sys, x0, tFinal)
	if serr != nil {
		return stored, serr
	}
	return stored, fmt.Errorf("%s: A is graded beyond the eigensolver's range (balanced coordinates failed: %v): %w", op, err, ErrAccuracyUnverified)
}

// An unstable mode near a cancellation can amplify local rounding until
// it dominates the output. Replay when the one-norm allows that growth.
func discreteReplayNeeded(sys *System, steps int) bool {
	if steps < 2 || !sys.IsDiscrete() || sys.IsDescriptor() || sys.LFT != nil {
		return false
	}
	n, _, _ := sys.Dims()
	if n < 2 {
		return false
	}
	norm := mat.Norm(sys.A, 1)
	return norm > 1 && float64(steps-1)*math.Log2(norm) > math.Log2(0.25e-7/(float64(n+5)*eps()*float64(steps)))
}

// timeRun is a time response of sys from x0 to tFinal, 0 for automatic.
type timeRun func(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error)

// result runs g.sys from g.x0 and maps the response back to the stored
// sys: Y·2^scale, no response and an error wrapping ErrOverflow if that
// leaves float64 range, and ErrAccuracyUnverified where g is not certified
// (certify) or the response is not reproduced in shifted coordinates.
func (g gradedForm) result(op string, sys *System, x0 *mat.VecDense, tFinal float64, forced bool, run timeRun) (*TimeResponse, error) {
	resp, err := run(g.sys, g.x0, tFinal)
	if resp == nil {
		return resp, err
	}
	if err == nil && !g.unverified {
		if resp.Y != nil && allZeroDense(resp.Y) {
			driven := allInputs
			if !forced {
				driven = noInputs
			}
			if structuralZeroOutput(sys, x0, driven) {
				return resp, nil
			}
		}
		if cerr := g.certify(resp.T, forced, g.x0); cerr != nil {
			g.unverified, g.why = true, cerr.Error()
		} else if rerr := g.reproduced(resp, sys, x0, tFinal, run); rerr != nil {
			g.unverified, g.why = true, rerr.Error()
		} else if !forced && g.x0 != nil {
			if ferr := g.freeAgrees(resp); ferr != nil {
				g.unverified, g.why = true, ferr.Error()
			}
		}
	}
	if g.scale != 0 && resp.Y != nil {
		if !ldexpInPlace(resp.Y, g.scale) {
			return nil, fmt.Errorf("%s: response exceeds float64 range: %w", op, ErrOverflow)
		}
	}
	if err == nil && g.unverified {
		err = fmt.Errorf("%s: A is graded beyond the eigensolver's range (%s): %w", op, g.why, ErrAccuracyUnverified)
	}
	return resp, err
}

// reproduced reports why resp, the response of g.sys, is not reproduced
// within a quarter of the time-response line, max|ΔY| ≤ ¼·1e-7·max|Y|, by
// the same run in shifted (rounded, for a discrete model) coordinates on the
// same grid; nil where it is. The two differ only by rounding, and their gap
// estimates that rounding only to within a small factor (2× seen), hence
// the quarter.
func (g gradedForm) reproduced(resp *TimeResponse, sys *System, x0 *mat.VecDense, tFinal float64, run timeRun) error {
	var h gradedForm
	if g.sys.IsDiscrete() {
		h = g.rounded()
	} else {
		h = g.shifted(sys, x0)
	}
	if h.unverified {
		return fmt.Errorf("shifted coordinates: %s", h.why)
	}
	tf := tFinal
	if tf == 0 && len(resp.T) > 0 {
		tf = resp.T[len(resp.T)-1]
	}
	alt, err := run(h.sys, h.x0, tf)
	if err != nil || alt == nil {
		return fmt.Errorf("shifted coordinates: %v", err)
	}
	rel, ok := timeResponseGap(resp, alt)
	if !ok {
		return fmt.Errorf("shifted coordinates: grid differs")
	}
	if math.IsInf(rel, 1) && allZeroDense(resp.Y) {
		return fmt.Errorf("zero response has no resolved peak")
	}
	if !(rel <= 0.25e-7) {
		return fmt.Errorf("response moves %.3g of its peak under rounding", rel)
	}
	return nil
}

// freeAgrees reports why resp, the free response of g.sys from g.x0, is not
// reproduced within half the time-response line by Lsim from g.x0 under zero
// input on the same grid, a route that shares none of Initial's stiff
// splitting; nil where it is.
func (g gradedForm) freeAgrees(resp *TimeResponse) error {
	if g.sys.LFT != nil {
		return fmt.Errorf("free response not cross-checked: model has internal delays")
	}
	n, _, p := g.sys.Dims()
	free := *g.sys
	free.B, free.D = mat.NewDense(n, 1, nil), mat.NewDense(p, 1, nil)
	alt, err := lsim(context.Background(), &free, mat.NewDense(len(resp.T), 1, nil), resp.T, g.x0)
	if err != nil || alt == nil {
		return fmt.Errorf("free response not cross-checked: %v", err)
	}
	rel, ok := timeResponseGap(resp, alt)
	if !ok {
		return fmt.Errorf("free response not cross-checked: grid differs")
	}
	if !(rel <= 0.5e-7) {
		return fmt.Errorf("free response differs from Lsim from x0 by %.3g of its peak", rel)
	}
	return nil
}

// timeResponseGap is max|Ya − Yb| / max|Ya| over a and b on one grid; ok is
// false where their grids or shapes differ. A zero peak cannot resolve
// a relative error, even when both traces vanish.
func timeResponseGap(a, b *TimeResponse) (rel float64, ok bool) {
	if !slices.Equal(a.T, b.T) || a.Y == nil || b.Y == nil {
		return 0, false
	}
	r, c := a.Y.Dims()
	if br, bc := b.Y.Dims(); br != r || bc != c {
		return 0, false
	}
	gap, peak := 0.0, 0.0
	ya, yb := a.Y.RawMatrix(), b.Y.RawMatrix()
	for i := range r {
		for j := range c {
			x, y := ya.Data[i*ya.Stride+j], yb.Data[i*yb.Stride+j]
			gap, peak = math.Max(gap, math.Abs(x-y)), math.Max(peak, math.Abs(x))
		}
	}
	if peak == 0 {
		return math.Inf(1), true
	}
	return gap / peak, true
}

// rounded scales each state by a distinct factor between 1 and 1 + 2^-10.
// Repeated factors can leave a hidden mode untouched. A power-of-two shift
// leaves a discrete recursion's rounding as it is, so a discrete model is
// reproduced in these coordinates instead.
func (g gradedForm) rounded() gradedForm {
	n, m, p := g.sys.Dims()
	d := make([]float64, n)
	for i := range d {
		d[i] = 1 + (float64(i+1)/float64(n+1))*0x1p-10
	}
	out := g.sys.Copy()
	a, src := out.A.RawMatrix(), g.sys.A.RawMatrix()
	for i := range n {
		for j := range n {
			a.Data[i*a.Stride+j] = src.Data[i*src.Stride+j] * d[i] / d[j]
		}
	}
	if m > 0 {
		b, sb := out.B.RawMatrix(), g.sys.B.RawMatrix()
		for i := range n {
			for j := range m {
				b.Data[i*b.Stride+j] = sb.Data[i*sb.Stride+j] * d[i]
			}
		}
	}
	if p > 0 {
		c, sc := out.C.RawMatrix(), g.sys.C.RawMatrix()
		for i := range p {
			for j := range n {
				c.Data[i*c.Stride+j] = sc.Data[i*sc.Stride+j] / d[j]
			}
		}
	}
	h := gradedForm{sys: out, graded: true, scale: g.scale}
	if g.x0 != nil {
		h.x0 = mat.NewVecDense(n, nil)
		for i := range n {
			h.x0.SetVec(i, g.x0.AtVec(i)*d[i])
		}
	}
	return h
}

// ldexpInPlace scales m by 2^e, false if an entry would overflow.
func ldexpInPlace(m *mat.Dense, e int) bool {
	raw := m.RawMatrix()
	r, c := m.Dims()
	for i := range r {
		row := raw.Data[i*raw.Stride : i*raw.Stride+c]
		for j, v := range row {
			w := math.Ldexp(v, e)
			if math.IsInf(w, 0) {
				return false
			}
			row[j] = w
		}
	}
	return true
}

// certify reports why the response of g.sys on the grid t is not
// certified, nil where it is. A continuous model is certified where the
// ZOH model at the grid's step of each simulated part, (A, B, C, D) for a
// forced response and (A, x0, C, 0) for a free one, passes the DC gate of
// C2D (holdGate) against that part, with a gate bar within the 1e-7 line
// (withinLine), possibly after exact row scaling of the free equations.
// A part without a finite DC gain to check is not certified.
// A discrete model passes here and is left to reproduced.
func (g gradedForm) certify(t []float64, forced bool, free *mat.VecDense) error {
	sys := ioDelayFree(g.sys)
	if sys.IsDiscrete() {
		return nil
	}
	if len(t) < 2 {
		return nil
	}
	dt := t[1] - t[0]
	if forced {
		if err := holdCertified(sys, dt, false); err != nil {
			return err
		}
	}
	if free != nil && !allZeroVec(free) {
		n, _, p := sys.Dims()
		fs := &System{A: sys.A, B: mat.NewDense(n, 1, mat.Col(nil, 0, free)), C: sys.C, D: mat.NewDense(p, 1, nil)}
		if err := holdCertified(fs, dt, true); err != nil {
			return fmt.Errorf("free response: %w", err)
		}
	}
	return nil
}

// holdCertified reports whether the ZOH model of the continuous explicit
// sys at dt passes holdGate against sys. The gate reads C and D of both
// scaled by one power of two, which leaves its verdict as it is and keeps
// its bar in range.
func holdCertified(sys *System, dt float64, free bool) error {
	sim, err := sys.c2dUnguarded(dt, C2DOptions{})
	if err != nil {
		return err
	}
	if e, ok := ilogbNonzero(sys.C.RawMatrix().Data); ok && e != 0 {
		c, okC := ldexpDenseExact(sys.C, -e)
		d, okD := ldexpDenseExact(sys.D, -e)
		cs, okCs := ldexpDenseExact(sim.C, -e)
		ds, okDs := ldexpDenseExact(sim.D, -e)
		if okC && okD && okCs && okDs {
			ref := *sys
			ref.C, ref.D = c, d
			out := *sim
			out.C, out.D = cs, ds
			sys, sim = &ref, &out
		}
	}
	gate := newHoldGate(sys)
	if gate.err != nil {
		return gate.err
	}
	if !gate.gated {
		return fmt.Errorf("no finite DC gain to check the ZOH model against")
	}
	if err := gate.check(sim); err != nil {
		return err
	}
	err = gate.withinLine()
	if err != nil && free && freeHoldRowsAgree(sys, sim) {
		return nil
	}
	return err
}

// At DC, scaling an equation of A·x = −x₀ by an exact power of two
// leaves the solution unchanged. A very fast row can dominate ‖A‖
// while slow rows dominate ‖A⁻¹‖. Require the same stored hold to pass
// both gates, with the scaled bar inside the time-response line.
func freeHoldRowsAgree(sys, sim *System) bool {
	a := sys.A.RawMatrix()
	shifts := make([]int, a.Rows)
	e := mat.NewDense(a.Rows, a.Rows, nil)
	er := e.RawMatrix()
	for i := range a.Rows {
		exp, ok := ilogbNonzero(a.Data[i*a.Stride : i*a.Stride+a.Cols])
		if !ok {
			return false
		}
		shifts[i] = min(-exp, 1023)
		er.Data[i*er.Stride+i] = math.Ldexp(1, shifts[i])
	}
	ar, ok := scaleRowsCols(sys.A, shifts, false)
	if !ok {
		return false
	}
	br, ok := scaleRowsCols(sys.B, shifts, false)
	if !ok {
		return false
	}
	g := newHoldGate(&System{A: ar, B: br, C: sys.C, D: sys.D, E: e})
	return g.gated && g.check(sim) == nil && !subnormalPeak(maxAbsDense(g.g0), a.Rows) && g.withinLine() == nil
}

// withinLine reports a gate whose descriptor bar exceeds the time-response
// line, 1e-7·max|g0|, in some entry: passing it would not resolve the
// response to that line.
func (g *holdGate) withinLine() error {
	peak := 0.0
	for _, v := range g.g0.RawMatrix().Data {
		peak = math.Max(peak, math.Abs(v))
	}
	for k := range len(g.bar.terms) {
		var b float64
		if g.bar.lu != nil {
			b = g.bar.fullBar(k)
		} else {
			b = g.bar.bar[k]
		}
		if !(b <= 1e-7*peak) {
			return fmt.Errorf("DC bar %.3g exceeds the 1e-7 line of DC gain %.3g", b, peak)
		}
	}
	return nil
}
