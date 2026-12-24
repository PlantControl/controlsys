package controlsys

import (
	"fmt"
	"math"
	"math/bits"

	"plantcontrol.org/v1/gonum/mat"
)

// checkedExplicit checks the public fold for underflow.
func (sys *System) checkedExplicit() (*System, int, error) {
	if err := requireFiniteSystem("ToExplicit", sys); err != nil {
		return nil, 0, err
	}
	return sys.explicitForState("ToExplicit", nil, true)
}

// retryOverflowInputs recovers bits lost by normalizing B against its
// largest entry. Keep the existing balance unless that rounds X itself.
func (sys *System) retryOverflowInputs(out *System, k int, restore []int) (x *mat.Dense, shift int, verified bool) {
	// In the temporary solve B was shifted by -scale and the solution
	// was later shifted by scale+k. Check both for a lost coupling.
	low, peak := foldExponents(sys.B)
	xmin, high := foldExponents(out.B)
	floor, emax := foldSolveFloor(sys.E)
	scale := peak + 1
	if low-scale >= floor && xmin-scale-k >= floor-emax {
		return out.B, k, true
	}

	// The largest solved entry estimates the least downshift h that
	// fits. Split it across the two sides (2^(h-q) E) X = 2^-q B so
	// that shrinking B does not move any normal input below 2^-1022.
	h := max(1, high-k-1023)
	q := min(h, max(0, low+1022))
	e, b := sys.E, mat.DenseCopyOf(sys.B)
	if h > q {
		e = mat.DenseCopyOf(e)
		if !ldexpInPlace(e, h-q) {
			return nil, k, false
		}
	}
	ldexpInPlace(b, -q)
	var lu mat.LU
	lu.Factorize(e)
	x = new(mat.Dense)
	if fullRankSolve(&lu, x, b) != nil || !allFiniteDense(x) {
		return nil, k, false
	}
	verified = pencilInputResidualOK(e, x, b, true)
	room, _ := foldHalvings(x)
	extra := max(k+h, -room)
	ldexpInPlace(x, extra)
	if restore != nil && !scalePencilBlock(mat.DenseCopyOf(x), restore, nil) {
		return nil, k, false
	}
	return x, extra - h, verified
}

// explicitForState preserves the original basis when requested. During
// simulation the internal basis may also protect a representable tiny
// input against underflow when multiplied by a sample.
func (sys *System) explicitForState(op string, x0 *mat.VecDense, keepBasis bool) (*System, int, error) {
	out, k, err := sys.storedFold(op, true, nil)
	if err != nil || !sys.IsDescriptor() {
		return out, k, err
	}

	var b2, x2, c2 *mat.Dense
	if sys.LFT != nil {
		b2, x2, c2 = sys.LFT.B2, out.LFT.B2, sys.LFT.C2
	}
	floor, hi := foldSolveFloor(sys.E)
	ka := foldBoost(floor, hi, sys.A, nil, out.A, nil)
	kb := foldBoost(floor, hi, sys.B, b2, out.B, x2)
	if ka == 0 && kb == 0 {
		return out, k, nil
	}
	warn := fmt.Errorf("%s: possible underflow solving with E: %w", op, ErrAccuracyUnverified)
	if k != 0 {
		return out, k, warn
	}
	if ka <= 0 && kb <= 0 {
		return out, 0, warn
	}

	// Amplify the two solves independently. The state equation requires
	// undoing the entire boost of A, even when the input boost is retained.
	ss := sys.Copy()
	if ka > 0 {
		ldexpInPlace(ss.A, ka)
	}
	if kb > 0 {
		ldexpInPlace(ss.B, kb)
		if b2 != nil {
			ldexpInPlace(ss.LFT.B2, kb)
		}
	}
	alt, err := ss.foldExplicit(op)
	if err != nil {
		return out, 0, warn
	}
	n, _, _ := sys.Dims()
	shift := func(k int) []int {
		s := make([]int, n)
		for i := range s {
			s[i] = k
		}
		return s
	}
	if ka > 0 && pencilInputSolveOK(ss.E, alt.A, ss.A) && scalePencilBlock(alt.A, shift(-ka), nil) {
		out.A = alt.A
	} else if ka != 0 {
		err = warn
	}
	if kb == 0 {
		return out, 0, err
	}
	if kb < 0 || !pencilInputSolveOK(ss.E, alt.B, ss.B) ||
		b2 != nil && !pencilInputSolveOK(ss.E, alt.LFT.B2, ss.LFT.B2) {
		return out, 0, warn
	}
	if b2 != nil {
		x2 = alt.LFT.B2
	}
	xroom, ex := foldHalvings(alt.B, x2)
	// With fewer than 52 exact halvings left, a significant input bit
	// could become subnormal in the original basis.
	if xroom < kb || !keepBasis && xroom < kb+52 {
		croom, ec := foldHalvings(alt.C, c2)
		// A large x0 may be unobservable. Limit the shift to fit it,
		// but keep the balance target set by the input and output maps.
		limit := min(kb, croom)
		if x0 != nil {
			raw := x0.RawVector()
			for i := range raw.N {
				if v := raw.Data[i*raw.Inc]; v != 0 {
					limit = min(limit, 1023-math.Ilogb(math.Abs(v)))
				}
			}
		}
		k = min(limit, max(0, kb-xroom, (ec-ex+kb)/2))
	}
	if !scalePencilIO(alt, shift(k-kb), shift(-k)) {
		return out, 0, warn
	}
	alt.A = out.A
	return alt, k, err
}

// Leave room for division by max|E| and one coupling as small
// as min|E|/max|E|. Both exponent bounds round up by one bit.
func foldSolveFloor(e *mat.Dense) (floor, peak int) {
	lo, hi := foldExponents(e)
	return max(0, hi+1) + (hi - lo + 1) - 1022, hi
}

func foldExponents(blocks ...*mat.Dense) (int, int) {
	lo, hi := math.MaxFloat64, 0.0
	for _, b := range blocks {
		if b == nil {
			continue
		}
		r := b.RawMatrix()
		for i := range r.Rows {
			for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
				if v != 0 {
					lo, hi = min(lo, math.Abs(v)), max(hi, math.Abs(v))
				}
			}
		}
	}
	if hi == 0 {
		return math.MaxInt, 0
	}
	return math.Ilogb(lo), math.Ilogb(hi)
}

// foldBoost raises a small RHS to the solve floor and, when possible,
// brings its peak to min(1, max|E|). A negative shift means no fit.
func foldBoost(floor, e int, b, b2, x, x2 *mat.Dense) int {
	lo, hi := foldExponents(b, b2)
	if lo == math.MaxInt {
		return 0
	}
	need := floor - lo
	// A chain of couplings can make the next term of E·X underflow
	// even when the RHS alone has ample range.
	if xmin, _ := foldExponents(x, x2); xmin < floor-e {
		need = max(need, floor-e-xmin)
	}
	if need <= 0 {
		return 0
	}
	if need > 1023-hi {
		return -1
	}
	return max(need, min(0, e)-hi)
}

// foldHalvings returns the count of exact halvings of all entries, and
// the exponent of the largest magnitude. The last bit of a float64 lies
// no lower than 2⁻¹⁰⁷⁴, including in the subnormal range.
func foldHalvings(blocks ...*mat.Dense) (room, peak int) {
	room, peak = math.MaxInt, math.MinInt
	for _, b := range blocks {
		if b == nil {
			continue
		}
		r := b.RawMatrix()
		for i := range r.Rows {
			for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
				if v != 0 {
					f, e := math.Frexp(math.Abs(v))
					tz := bits.TrailingZeros64(uint64(math.Ldexp(f, 53)))
					room = min(room, e-53+tz+1074)
					peak = max(peak, e-1)
				}
			}
		}
	}
	if peak == math.MinInt {
		peak = 0
	}
	return room, peak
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
