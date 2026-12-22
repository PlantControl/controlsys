package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// recoveredPencil retries a stored rank failure in the coordinates of
// Poles. Even a full-rank Ê can have a QZ block within the drop budget.
// Keep the singular-model contracts there and on an uncertified pole set.
func (sys *System) recoveredPencil() *balancedPencil {
	n, _, _ := sys.Dims()
	bp, ok := newBalancedPencil(sys.A, sys.E, n)
	if !ok || bp.lossy || !eFullRank(bp.e, n) {
		return nil
	}
	poles, err := generalizedPoles(sys.A, sys.E, n)
	if err != nil || len(poles) != n {
		return nil
	}
	return bp
}

// The stored transfer-function convention can certify a polynomial part
// under a different rounding of E. Keep the recovered value but distinguish
// that conflict from agreement on a proper model.
func (sys *System) recoveredRankWarning(op string) error {
	rg := sys.chainRegime()
	if rg.kind == regimeExact && rg.v.polyDeg > 0 || rg.certified && !rg.mainRes.TF.isProper() {
		return fmt.Errorf("%s: balanced rank disagrees with the certified polynomial part: %w", op, ErrAccuracyUnverified)
	}
	return nil
}

// model carries the input and output maps through Dl·(sE−A)·Dr.
// Reject even a partially rounded subnormal.
func (bp *balancedPencil) model(sys *System) (*System, bool) {
	out := sys.Copy()
	out.A, out.E = bp.a, bp.e
	return out, scalePencilIO(out, bp.lk, bp.rk)
}

func scalePencilIO(sys *System, l, r []int) bool {
	if !scalePencilBlock(sys.B, l, nil) || !scalePencilBlock(sys.C, nil, r) {
		return false
	}
	return sys.LFT == nil || scalePencilBlock(sys.LFT.B2, l, nil) && scalePencilBlock(sys.LFT.C2, nil, r)
}

func scalePencilBlock(m *mat.Dense, l, r []int) bool {
	if m == nil || l == nil && r == nil {
		return true
	}
	raw := m.RawMatrix()
	for i := range raw.Rows {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, v := range row {
			k := 0
			if l != nil {
				k = l[i]
			}
			if r != nil {
				k += r[j]
			}
			w := math.Ldexp(v, k)
			if math.Ldexp(w, -k) != v {
				return false
			}
			row[j] = w
		}
	}
	return true
}

// Scaling Dl by 2^k and Dr by 2^-k leaves Â and Ê unchanged. Keep
// nonzero entries of Dl·[B B₂] normal both before the solve and relative
// to the largest entry of Ê. When all the inputs are tiny, bring their
// peak to the scale of Ê. ok is false if the input range prevents it.
func (bp *balancedPencil) protectInputs(sys *System) (scaled *balancedPencil, ok bool) {
	lo, hi := math.MaxInt, math.MinInt
	scan := func(b *mat.Dense) {
		if b == nil {
			return
		}
		raw := b.RawMatrix()
		for i := range raw.Rows {
			for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
				if v != 0 {
					e := math.Ilogb(math.Abs(v)) + bp.lk[i]
					lo, hi = min(lo, e), max(hi, e)
				}
			}
		}
	}
	scan(sys.B)
	if sys.LFT != nil {
		scan(sys.LFT.B2)
	}
	e := math.Ilogb(maxAbsDense(bp.e))
	floor := max(0, e) - 1022
	if lo >= floor {
		return bp, true
	}
	k := min(1023-hi, max(floor-lo, e-hi))
	if k <= 0 {
		return bp, false
	}
	return bp.shiftInputs(k), lo+k >= floor
}

func (bp *balancedPencil) shiftInputs(k int) *balancedPencil {
	out := *bp
	out.lk, out.rk = make([]int, len(bp.lk)), make([]int, len(bp.rk))
	for i := range out.lk {
		out.lk[i], out.rk[i] = bp.lk[i]+k, bp.rk[i]-k
	}
	return &out
}

// Check Ê·X = B̂ before Dr restores the original coordinates. A row
// lost to underflow can have a tiny normwise residual. Compare to its
// own terms, allowing one rounding per multiply-add and the RHS.
func pencilInputSolveOK(e, x, b *mat.Dense) bool {
	return pencilInputResidualOK(e, x, b, false)
}

func pencilInputResidualOK(e, x, b *mat.Dense, exactRange bool) bool {
	if b == nil {
		return true
	}
	er, xr, br := e.RawMatrix(), x.RawMatrix(), b.RawMatrix()
	for i := range br.Rows {
		row := er.Data[i*er.Stride : i*er.Stride+er.Cols]
		for j := range br.Cols {
			rhs := br.Data[i*br.Stride+j]
			r, scale := -rhs, math.Abs(rhs)
			wide := exactRange && scale != 0 && scale < 0x1p-1022
			for l, a := range row {
				v := xr.Data[l*xr.Stride+j]
				if a == 0 || v == 0 {
					continue
				}
				term := math.Abs(a * v)
				if term < 0x1p-1022 {
					wide = true
					break
				}
				r = math.FMA(a, v, r)
				scale += term
			}
			if wide || !isFinite(scale) {
				if !exactRange || !exactPencilInputRow(row, xr.Data[j:], xr.Stride, rhs) {
					return false
				}
				continue
			}
			if !(math.Abs(r) <= float64(er.Cols+1)*eps()*scale) {
				return false
			}
		}
	}
	return true
}

// An overflow retry can span the full exponent range. The residual
// can round to zero even with FMA, or its scale can overflow.
func exactPencilInputRow(row, col []float64, stride int, rhs float64) bool {
	r := newDyadic(rhs)
	for i, a := range row {
		if v := col[i*stride]; a != 0 && v != 0 {
			r = r.sub(newDyadic(a).mul(newDyadic(v)))
		}
	}
	return r.m.Sign() == 0
}

func (bp *balancedPencil) explicit(sys *System) (*System, error) {
	scaled, safe := bp.protectInputs(sys)
	out, err := scaled.foldInputs(sys, scaled != bp)
	if out == nil && scaled != bp {
		out, err = bp.foldInputs(sys, false)
		safe = false
	}
	if err == nil && !safe {
		err = fmt.Errorf("ToExplicit: balanced input spans the solve's range: %w", ErrAccuracyUnverified)
	}
	return out, err
}

// foldInputs folds the balanced pencil and undoes the change of state
// x = Dr·x̂. Any uniform state scaling of explicitForm is retained.
func (bp *balancedPencil) foldInputs(sys *System, check bool) (*System, error) {
	// C·Dr and C₂·Dr would be undone without entering either solve.
	// Skip both products to preserve the range of the output maps.
	eq := sys.Copy()
	eq.A, eq.E = bp.a, bp.e
	if !scalePencilIO(eq, bp.lk, nil) {
		return nil, fmt.Errorf("ToExplicit: balanced input outside range: %w", ErrOverflow)
	}
	out, k, err := eq.storedFold("ToExplicit", true, bp.rk)
	if out == nil {
		return nil, err
	}
	// A normal B̂ can still lose a coupling in Ê⁻¹B̂. Retry once
	// before Dr restores that entry to the representable range.
	if !check && k == 0 {
		var b2, x2 *mat.Dense
		if eq.LFT != nil {
			b2, x2 = eq.LFT.B2, out.LFT.B2
		}
		floor, peak := foldSolveFloor(eq.E)
		boost := foldBoost(floor, peak, eq.B, b2, out.B, x2)
		if boost > 0 {
			if retry, err := bp.shiftInputs(boost).foldInputs(sys, true); retry != nil {
				return retry, err
			}
		}
		check = boost != 0
	}
	verified := !check || k == 0 && pencilInputSolveOK(eq.E, out.B, eq.B) &&
		(eq.LFT == nil || pencilInputSolveOK(eq.E, out.LFT.B2, eq.LFT.B2))
	inv := make([]int, len(bp.rk))
	for i, k := range bp.rk {
		inv[i] = -k
	}
	if !scalePencilBlock(out.A, bp.rk, inv) || !scalePencilIO(out, bp.rk, nil) {
		return nil, fmt.Errorf("ToExplicit: original state coordinates outside range: %w", ErrOverflow)
	}
	if err != nil || !verified {
		return out, fmt.Errorf("ToExplicit: balanced input solve not verified: %w", ErrAccuracyUnverified)
	}
	if descriptorFoldInaccurate(bp.e) {
		return out, fmt.Errorf("ToExplicit: ill-conditioned balanced E: %w", ErrAccuracyUnverified)
	}
	return out, sys.recoveredRankWarning("ToExplicit")
}

// Resolve the horizon before changing coordinates. Reducing as stored
// could otherwise turn the mode that sets the horizon into feedthrough.
func descriptorInputResponse(sys *System, tFinal float64, kind standardInputResponse, run func(*System, float64) (*TimeResponse, error)) (*TimeResponse, error) {
	op := "Step"
	if kind == impulseResponse {
		op = "Impulse"
	}
	if !sys.IsDescriptor() || sys.HasDelay() {
		return run(sys, tFinal)
	}
	if !descriptorERankDeficient(sys.E) {
		resp, err := run(sys, tFinal)
		if err == nil && kind == stepResponse && tFinal == 0 && descriptorMissedStep(sys, resp, run) {
			err = fmt.Errorf("Step: automatic grid misses a fast transient: %w", ErrAccuracyUnverified)
		}
		return resp, err
	}
	bp := sys.recoveredPencil()
	if bp == nil {
		resp, err := run(sys, tFinal)
		if err == nil && descriptorReductionMismatch(sys, resp, kind) {
			err = fmt.Errorf("%s: reduced response disagrees with descriptor pencil: %w", op, ErrAccuracyUnverified)
		}
		return resp, err
	}
	if tFinal == 0 {
		tf, _, growth, err := autoTimeScales(sys)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op, err)
		}
		tFinal = tf
		if growth > 0 {
			tFinal = growth
		}
	}
	scaled, safe := bp.protectInputs(sys)
	for candidate := scaled; ; candidate = bp {
		if eq, ok := candidate.model(sys); ok {
			if resp, err := run(eq, tFinal); resp != nil {
				if err == nil && (!safe || candidate != scaled) {
					err = fmt.Errorf("%s: balanced input cannot be normalized: %w", op, ErrAccuracyUnverified)
				}
				if err == nil {
					err = sys.recoveredRankWarning(op)
				}
				return resp, err
			}
		}
		if candidate == bp {
			break
		}
	}
	resp, err := run(sys, tFinal)
	if err != nil {
		return resp, err
	}
	return resp, fmt.Errorf("%s: balanced descriptor response unavailable: %w", op, ErrAccuracyUnverified)
}
