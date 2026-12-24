package controlsys

import (
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"slices"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// NewWithDelay returns New(A, B, C, D, dt) with the p×m I/O delay matrix
// delay set by SetDelay; a nil delay leaves the model delay-free.
func NewWithDelay(A, B, C, D, delay *mat.Dense, dt float64) (*System, error) {
	sys, err := New(A, B, C, D, dt)
	if err != nil {
		return nil, err
	}
	if delay != nil {
		if err := sys.SetDelay(delay); err != nil {
			return nil, err
		}
	}
	return sys, nil
}

// SetDelay sets the p×m I/O delay matrix (MATLAB IODelay) to a copy of
// delay; nil clears it. Entries must be finite and non-negative, and whole
// samples for discrete models.
func (sys *System) SetDelay(delay *mat.Dense) error {
	_, m, p := sys.Dims()
	if err := validateDelay(delay, p, m, sys.Dt); err != nil {
		return err
	}
	sys.Delay = copyDelayOrNil(delay)
	return nil
}

// SetInputDelay sets the per-input delays (MATLAB InputDelay) to a copy of
// delay, one per input; nil clears them. Entries must be finite and
// non-negative, and whole samples for discrete models.
func (sys *System) SetInputDelay(delay []float64) error {
	_, m, _ := sys.Dims()
	if err := validateSliceDelay(delay, m, sys.Dt); err != nil {
		return err
	}
	if delay == nil {
		sys.InputDelay = nil
		return nil
	}
	sys.InputDelay = make([]float64, len(delay))
	copy(sys.InputDelay, delay)
	return nil
}

// SetOutputDelay sets the per-output delays (MATLAB OutputDelay) to a copy of
// delay, one per output; nil clears them. Entries must be finite and
// non-negative, and whole samples for discrete models.
func (sys *System) SetOutputDelay(delay []float64) error {
	_, _, p := sys.Dims()
	if err := validateSliceDelay(delay, p, sys.Dt); err != nil {
		return err
	}
	if delay == nil {
		sys.OutputDelay = nil
		return nil
	}
	sys.OutputDelay = make([]float64, len(delay))
	copy(sys.OutputDelay, delay)
	return nil
}

// SetInternalDelay sets the internal delays tau of sys and the LFT blocks
// that connect them: the delayed signals enter through B2 and D12 and leave
// through C2, D21 and D22, as in the H partition of GetDelayModel. An empty
// tau removes all internal delays. Each tau must be finite and positive, and
// an integer number of samples for a discrete model. A NaN or ±Inf entry in
// B2, C2, D12, D21 or D22 returns ErrInvalidArgument and leaves sys
// unchanged; MATLAB accepts non-finite data, and rejecting it is a deliberate
// departure (see Validate).
func (sys *System) SetInternalDelay(tau []float64, B2, C2, D12, D21, D22 *mat.Dense) error {
	if sys == nil {
		return fmt.Errorf("SetInternalDelay: system is nil: %w", ErrInvalidArgument)
	}
	if len(tau) == 0 {
		sys.LFT = nil
		return nil
	}
	n, m, p := sys.Dims()
	N := len(tau)
	if err := validateInternalTau(tau, sys.Dt); err != nil {
		return fmt.Errorf("SetInternalDelay: %w", err)
	}
	if err := validateLFTDims(n, m, p, N, B2, C2, D12, D21, D22); err != nil {
		return fmt.Errorf("SetInternalDelay: %w", err)
	}
	for _, blk := range []struct {
		name string
		m    *mat.Dense
	}{{"B2", B2}, {"C2", C2}, {"D12", D12}, {"D21", D21}, {"D22", D22}} {
		if blk.m == nil {
			continue
		}
		if err := denseFinite(blk.name, blk.m, ErrInvalidArgument); err != nil {
			return fmt.Errorf("SetInternalDelay: %w", err)
		}
	}
	tauCopy := make([]float64, N)
	copy(tauCopy, tau)
	sys.LFT = &LFTDelay{
		Tau: tauCopy,
		B2:  denseCopySafe(B2, n, N),
		C2:  denseCopySafe(C2, N, n),
		D12: denseCopySafe(D12, p, N),
		D21: denseCopySafe(D21, N, m),
		D22: denseCopySafe(D22, N, N),
	}
	return nil
}

func validateLFTDims(n, m, p, N int, B2, C2, D12, D21, D22 *mat.Dense) error {
	check := func(name string, mat *mat.Dense, wantR, wantC int) error {
		empty := wantR == 0 || wantC == 0
		if mat == nil {
			if empty {
				return nil
			}
			return fmt.Errorf("%s required when InternalDelay is set: %w", name, ErrInvalidArgument)
		}
		r, c := mat.Dims()
		if empty && r == 0 && c == 0 {
			return nil
		}
		if r != wantR || c != wantC {
			return fmt.Errorf("%s %d×%d != %d×%d: %w", name, r, c, wantR, wantC, ErrDimensionMismatch)
		}
		return nil
	}
	if err := check("B2", B2, n, N); err != nil {
		return err
	}
	if err := check("C2", C2, N, n); err != nil {
		return err
	}
	if err := check("D12", D12, p, N); err != nil {
		return err
	}
	if err := check("D21", D21, N, m); err != nil {
		return err
	}
	return check("D22", D22, N, N)
}

func validateSliceDelay(delay []float64, expected int, dt float64) error {
	if delay == nil {
		return nil
	}
	if len(delay) != expected {
		return fmt.Errorf("delay length %d != %d: %w", len(delay), expected, ErrDimensionMismatch)
	}
	for _, v := range delay {
		if err := validateDelayValue(v, dt); err != nil {
			return err
		}
	}
	return nil
}

// validateInternalTau requires each internal delay to be a valid delay value
// and nonzero, since a zero internal delay closes an algebraic loop.
func validateInternalTau(tau []float64, dt float64) error {
	for i, v := range tau {
		if err := validateDelayValue(v, dt); err != nil {
			return fmt.Errorf("tau[%d]: %w", i, err)
		}
		if v == 0 {
			return fmt.Errorf("tau[%d] is 0: %w", i, ErrZeroInternalDelay)
		}
	}
	return nil
}

// validateDelayValue requires a finite non-negative delay, as MATLAB's delay
// properties do, that is an integer sample count for discrete models.
func validateDelayValue(v, dt float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("delay %g must be finite: %w", v, ErrInvalidArgument)
	}
	if v < 0 {
		return fmt.Errorf("delay %g: %w", v, ErrNegativeDelay)
	}
	if dt > 0 && math.Round(v) != v {
		return fmt.Errorf("delay %g: %w", v, ErrFractionalDelay)
	}
	return nil
}

// TotalDelay returns the p×m matrix of total I/O delays, input plus output
// plus I/O delay of each channel, as MATLAB totaldelay(sys)
// (https://www.mathworks.com/help/control/ref/dynamicsystem.totaldelay.html);
// entries are zero for channels without delay. Internal delays are not
// included. Units are time units for continuous models and samples for
// discrete ones. A discrete total that must be rounded to fit float64
// returns the full rounded matrix with ErrAccuracyUnverified. A total
// beyond float64 range returns nil and ErrOverflow. A model without inputs
// or outputs returns ErrDimensionMismatch.
func (sys *System) TotalDelay() (*mat.Dense, error) {
	if err := requireFiniteSystem("TotalDelay", sys); err != nil {
		return nil, err
	}
	_, m, p := sys.Dims()
	if p == 0 || m == 0 {
		return nil, fmt.Errorf("TotalDelay: model is %d×%d, has no delay matrix: %w", p, m, ErrDimensionMismatch)
	}
	return sys.checkedDelayTotals(p, m)
}

func effectiveIODelayMatrix(sys *System, p, m int, includeDelayMatrix bool) *mat.Dense {
	if !hasExternalDelay(sys, includeDelayMatrix) || p == 0 || m == 0 {
		return nil
	}
	data := effectiveIODelayData(sys, p, m, includeDelayMatrix)
	return mat.NewDense(p, m, data)
}

func effectiveIODelayData(sys *System, p, m int, includeDelayMatrix bool) []float64 {
	data := make([]float64, p*m)
	if includeDelayMatrix && sys.Delay != nil {
		raw := sys.Delay.RawMatrix()
		for i := range p {
			copy(data[i*m:i*m+m], raw.Data[i*raw.Stride:i*raw.Stride+m])
		}
	}
	if sys.InputDelay != nil {
		for j := range m {
			for i := range p {
				data[i*m+j] += sys.InputDelay[j]
			}
		}
	}
	if sys.OutputDelay != nil {
		for i := range p {
			for j := range m {
				data[i*m+j] += sys.OutputDelay[i]
			}
		}
	}
	return data
}

func hasExternalDelay(sys *System, includeDelayMatrix bool) bool {
	return sys.InputDelay != nil || sys.OutputDelay != nil || (includeDelayMatrix && sys.Delay != nil)
}

// HasDelay reports whether sys has a nonzero input, output, I/O or internal
// delay.
func (sys *System) HasDelay() bool {
	if sys.HasInternalDelay() {
		return true
	}
	return delayMatrixHasNonzero(sys.Delay) ||
		delaySliceHasNonzero(sys.InputDelay) ||
		delaySliceHasNonzero(sys.OutputDelay)
}

// HasInternalDelay reports whether sys has a nonzero internal delay.
func (sys *System) HasInternalDelay() bool {
	if sys.LFT == nil {
		return false
	}
	for _, v := range sys.LFT.Tau {
		if v != 0 {
			return true
		}
	}
	return false
}

// HasDelay reports whether tf has a nonzero I/O delay.
func (tf *TransferFunc) HasDelay() bool {
	if tf.Delay == nil {
		return false
	}
	for _, row := range tf.Delay {
		for _, v := range row {
			if v != 0 {
				return true
			}
		}
	}
	return false
}

// AbsorbScope selects which delays AbsorbDelay absorbs, as the scope
// argument of MATLAB absorbDelay.
type AbsorbScope string

// AbsorbDelay scopes. AbsorbAll is the default and absorbs every delay.
const (
	AbsorbInput    AbsorbScope = "input"
	AbsorbOutput   AbsorbScope = "output"
	AbsorbIO       AbsorbScope = "io"
	AbsorbInternal AbsorbScope = "internal"
	AbsorbAll      AbsorbScope = "all"
)

// DefaultPadeOrder is the Padé order AbsorbDelay uses for continuous delays.
const DefaultPadeOrder = 5

// MaxAbsorbedDelayStates bounds the states of a discrete delay model built by
// AbsorbDelay or ThiranDelay, whose dense A holds their square.
const MaxAbsorbedDelayStates = 10000

// AbsorbDelay replaces the delays selected by scopes with model dynamics, as
// MATLAB absorbDelay(sys,scope)
// (https://www.mathworks.com/help/control/ref/dynamicsystem.absorbdelay.html).
// With no scopes every delay is absorbed; several scopes absorb their union,
// like a MATLAB scope array. Unselected delays are kept.
//
// A discrete delay of k samples becomes k states at z = 0, exactly. A
// continuous delay has no finite-dimensional representation, so it is
// replaced by its Padé approximation of order DefaultPadeOrder; use Pade to
// choose the order. An unknown scope, or a discrete absorption needing more
// than MaxAbsorbedDelayStates states, returns ErrInvalidArgument.
//
// An I/O delay matrix with no input+output decomposition is realized as a sum
// (or stack) of copies over groups of inputs (or outputs); each copy carries
// its own states and its own copy of the internal delays.
func (sys *System) AbsorbDelay(scopes ...AbsorbScope) (*System, error) {
	if err := requireFiniteSystem("AbsorbDelay", sys); err != nil {
		return nil, err
	}
	return derivedOp("AbsorbDelay").model(sys.absorbDelay(scopes...))
}

// absorbDelay is AbsorbDelay without the finiteness checks, for analysis
// paths whose derived models may diverge.
func (sys *System) absorbDelay(scopes ...AbsorbScope) (*System, error) {
	if err := requireSystem("AbsorbDelay", sys); err != nil {
		return nil, err
	}
	set, err := absorbScopeSet(scopes)
	if err != nil {
		return nil, err
	}
	cur := sys
	for _, scope := range set {
		if cur, err = absorbDelayScope(cur, scope); err != nil {
			return nil, fmt.Errorf("AbsorbDelay: %w", err)
		}
	}
	return cur, nil
}

// absorbScopeSet validates scopes and orders their union as AbsorbAll does:
// internal, I/O, input, output.
func absorbScopeSet(scopes []AbsorbScope) ([]AbsorbScope, error) {
	order := []AbsorbScope{AbsorbInternal, AbsorbIO, AbsorbInput, AbsorbOutput}
	want := make(map[AbsorbScope]bool, len(scopes))
	for _, s := range scopes {
		switch s {
		case AbsorbAll:
			return []AbsorbScope{AbsorbAll}, nil
		case AbsorbInput, AbsorbOutput, AbsorbIO, AbsorbInternal:
			want[s] = true
		default:
			return nil, fmt.Errorf("AbsorbDelay: unknown scope %q: %w", s, ErrInvalidArgument)
		}
	}
	if len(want) == 0 {
		return []AbsorbScope{AbsorbAll}, nil
	}
	set := make([]AbsorbScope, 0, len(want))
	for _, s := range order {
		if want[s] {
			set = append(set, s)
		}
	}
	return set, nil
}

func absorbDelayScope(sys *System, scope AbsorbScope) (*System, error) {
	pending := sys.HasDelay()
	if scope == AbsorbInternal {
		pending = sys.HasInternalDelay()
	}
	if !pending {
		return sys.Copy(), nil
	}
	if scope == AbsorbInternal {
		return absorbInternalDelay(sys)
	}

	if sys.IsContinuous() {
		switch scope {
		case AbsorbInput:
			return absorbInputDelayContinuous(sys, DefaultPadeOrder)
		case AbsorbOutput:
			return absorbOutputDelayContinuous(sys, DefaultPadeOrder)
		case AbsorbIO:
			return absorbIODelayContinuous(sys, DefaultPadeOrder)
		default:
			return sys.pade(DefaultPadeOrder)
		}
	}

	switch scope {
	case AbsorbInput:
		return absorbInputDelay(sys)
	case AbsorbOutput:
		return absorbOutputDelay(sys)
	case AbsorbIO:
		return absorbIODelay(sys)
	default:
		return absorbAllDelay(sys)
	}
}

func absorbAllDelay(sys *System) (*System, error) {
	cur := sys
	var err error

	if cur.HasInternalDelay() {
		cur, err = absorbInternalDelay(cur)
		if err != nil {
			return nil, err
		}
	}

	if cur.Delay != nil {
		cur, err = absorbIODelay(cur)
		if err != nil {
			return nil, err
		}
	}

	hasInput := false
	for _, v := range cur.InputDelay {
		if v != 0 {
			hasInput = true
			break
		}
	}
	if hasInput {
		cur, err = absorbInputDelay(cur)
		if err != nil {
			return nil, err
		}
	}

	hasOutput := false
	for _, v := range cur.OutputDelay {
		if v != 0 {
			hasOutput = true
			break
		}
	}
	if hasOutput {
		cur, err = absorbOutputDelay(cur)
		if err != nil {
			return nil, err
		}
	}

	return cur, nil
}

func absorbInternalDelay(sys *System) (*System, error) {
	N := sys.internalDelayCount()
	if N == 0 {
		return sys.Copy(), nil
	}

	if sys.IsDiscrete() {
		return absorbInternalDiscreteDelay(sys)
	}
	return absorbInternalContinuousDelay(sys)
}

func absorbInternalDiscreteDelay(sys *System) (*System, error) {
	internal := *sys
	internal.Delay = nil
	internal.InputDelay = nil
	internal.OutputDelay = nil
	H, tau, err := internal.getDelayModel()
	if err != nil {
		return nil, err
	}
	n, mN, pN := H.Dims()
	N := len(tau)
	m := mN - N
	p := pN - N

	delays, totalShift, err := absorbShifts(n, tau)
	if err != nil {
		return nil, err
	}

	if totalShift == 0 {
		cp := sys.Copy()
		cp.LFT = nil
		return cp, nil
	}

	nAug := n + totalShift

	// H partitions:
	// B = [B1 | B2], size n×(m+N)
	// C = [C1; C2], size (p+N)×n
	// D = [D11 D12; D21 D22], size (p+N)×(m+N)
	hB := H.B.RawMatrix()
	hC := H.C.RawMatrix()
	hD := H.D.RawMatrix()

	aAug := make([]float64, nAug*nAug)
	bAug := make([]float64, nAug*m)
	cAug := make([]float64, p*nAug)
	dAug := make([]float64, p*m)

	if n > 0 {
		hA := H.A.RawMatrix()
		for i := range n {
			copy(aAug[i*nAug:i*nAug+n], hA.Data[i*hA.Stride:i*hA.Stride+n])
		}
		for i := range n {
			copy(bAug[i*m:i*m+m], hB.Data[i*hB.Stride:i*hB.Stride+m])
		}
		for i := range p {
			copy(cAug[i*nAug:i*nAug+n], hC.Data[i*hC.Stride:i*hC.Stride+n])
		}
	}

	for i := range p {
		copy(dAug[i*m:i*m+m], hD.Data[i*hD.Stride:i*hD.Stride+m])
	}

	// For each internal delay j, build a shift chain of length d_j.
	// The chain connects z_j (output of H's lower block) to w_j (input to H's lower block).
	//
	// Shift chain states: s_1, s_2, ..., s_{d_j}
	//   s_1[k+1] = z_j[k] = C2[j,:]*x[k] + D21[j,:]*u[k] + D22[j,:]*w[k]
	//   s_t[k+1] = s_{t-1}[k]  for t=2..d_j
	//   w_j[k] = s_{d_j}[k]
	//
	// Since w depends on shift states and D22 may couple delays,
	// but each delay has tau_j > 0, so D22 only creates coupling through
	// delayed paths. For the discrete case with d_j >= 1, w_j[k] reads
	// from the last shift state, which was written at least 1 step ago.
	// So the loop w -> D22*w is resolved by the shift registers, no algebraic loop.

	offset := n
	for j := range N {
		dj := delays[j]
		if dj == 0 {
			continue
		}

		// s_1[k+1] = C2[j,:]*x[k] + D21[j,:]*u[k]
		// (D22 contribution is handled after all shift chains are placed)
		if n > 0 {
			for col := range n {
				aAug[offset*nAug+col] = hC.Data[(p+j)*hC.Stride+col]
			}
		}
		for col := range m {
			bAug[offset*m+col] = hD.Data[(p+j)*hD.Stride+col]
		}

		for t := 1; t < dj; t++ {
			aAug[(offset+t)*nAug+(offset+t-1)] = 1
		}

		offset += dj
	}

	// Now handle the coupling: s_1[k+1] += D22[j,:]*w[k]
	// where w_j[k] = s_{last_j}[k] (last state of chain j).
	// Build a map from delay index to its last shift state column.
	lastState := make([]int, N)
	off := n
	for j := range N {
		lastState[j] = off + delays[j] - 1
		off += delays[j]
	}

	off = n
	for j := range N {
		dj := delays[j]
		if dj == 0 {
			continue
		}
		for k := range N {
			dk := delays[k]
			if dk == 0 {
				continue
			}
			d22val := hD.Data[(p+j)*hD.Stride+(m+k)]
			if d22val != 0 {
				aAug[off*nAug+lastState[k]] += d22val
			}
		}
		off += dj
	}

	// B2 columns of H feed into original states: A[i,:] already has B2*w contribution
	// through the shift chain last states.
	// Original A_aug[i, lastState[j]] += B2[i,j] for the original state rows.
	if n > 0 {
		for i := range n {
			for j := range N {
				if delays[j] == 0 {
					continue
				}
				b2val := hB.Data[i*hB.Stride+(m+j)]
				if b2val != 0 {
					aAug[i*nAug+lastState[j]] += b2val
				}
			}
		}
	}

	// D12 columns: C_aug[i, lastState[j]] += D12[i,j]
	for i := range p {
		for j := range N {
			if delays[j] == 0 {
				continue
			}
			d12val := hD.Data[i*hD.Stride+(m+j)]
			if d12val != 0 {
				cAug[i*nAug+lastState[j]] += d12val
			}
		}
	}

	result, err := newNoCopy(
		mat.NewDense(nAug, nAug, aAug),
		denseFromData(nAug, m, bAug),
		denseFromData(p, nAug, cAug),
		denseFromData(p, m, dAug),
		sys.Dt,
	)
	if err != nil {
		return nil, err
	}
	result.E = augmentDescriptorE(sys.E, n, nAug)
	result.Delay = copyDelayOrNil(sys.Delay)
	if sys.InputDelay != nil {
		result.InputDelay = make([]float64, len(sys.InputDelay))
		copy(result.InputDelay, sys.InputDelay)
	}
	if sys.OutputDelay != nil {
		result.OutputDelay = make([]float64, len(sys.OutputDelay))
		copy(result.OutputDelay, sys.OutputDelay)
	}
	propagateIONames(result, sys)
	return result, nil
}

func absorbInternalContinuousDelay(sys *System) (*System, error) {
	internal := *sys
	internal.Delay = nil
	internal.InputDelay = nil
	internal.OutputDelay = nil
	result, err := padeCloseInternalDelay(&internal, DefaultPadeOrder)
	if err != nil {
		return nil, fmt.Errorf("absorbInternalDelay: %w", err)
	}
	result.Delay = copyDelayOrNil(sys.Delay)
	result.InputDelay = copySliceOrNil(sys.InputDelay)
	result.OutputDelay = copySliceOrNil(sys.OutputDelay)
	propagateIONames(result, sys)
	return result, nil
}

func addBlock(dst *mat.Dense, r0, c0 int, src *mat.Dense) {
	if src == nil {
		return
	}
	sr, sc := src.Dims()
	if sr == 0 || sc == 0 {
		return
	}
	dRaw := dst.RawMatrix()
	sRaw := src.RawMatrix()
	for i := range sr {
		dRow := dRaw.Data[(r0+i)*dRaw.Stride+c0:]
		sRow := sRaw.Data[i*sRaw.Stride:]
		for j := range sc {
			dRow[j] += sRow[j]
		}
	}
}

func absorbIODelay(sys *System) (*System, error) {
	if sys.Delay == nil {
		cp := sys.Copy()
		return cp, nil
	}

	_, m, p := sys.Dims()

	hasNonzero := false
	raw := sys.Delay.RawMatrix()
	for i := range p {
		for j := range m {
			if raw.Data[i*raw.Stride+j] != 0 {
				hasNonzero = true
				break
			}
		}
		if hasNonzero {
			break
		}
	}
	if !hasNonzero {
		cp := sys.Copy()
		cp.Delay = nil
		return cp, nil
	}

	inDel, outDel, residual := sys.decomposeIODelay()
	if delayMatrixHasNonzero(residual) {
		split := newResidualDelaySplit(sys)
		if states := split.states(); !(states <= MaxAbsorbedDelayStates) {
			return nil, fmt.Errorf("absorbed model would have %g states, limit %d: %w", states, MaxAbsorbedDelayStates, ErrInvalidArgument)
		}
		return split.apply(sys, absorbDecomposedDelay)
	}

	cp := sys.Copy()

	if cp.InputDelay == nil {
		cp.InputDelay = make([]float64, m)
	}
	for j := range m {
		cp.InputDelay[j] += inDel[j]
	}

	if cp.OutputDelay == nil {
		cp.OutputDelay = make([]float64, p)
	}
	for i := range p {
		cp.OutputDelay[i] += outDel[i]
	}

	cp.Delay = residual

	cur := cp
	var err error

	hasInput := false
	for _, v := range cur.InputDelay {
		if v != 0 {
			hasInput = true
			break
		}
	}
	if hasInput {
		cur, err = absorbInputDelay(cur)
		if err != nil {
			return nil, err
		}
	}

	hasOutput := false
	for _, v := range cur.OutputDelay {
		if v != 0 {
			hasOutput = true
			break
		}
	}
	if hasOutput {
		cur, err = absorbOutputDelay(cur)
		if err != nil {
			return nil, err
		}
	} else {
		cur.OutputDelay = nil
	}

	allZeroInput := true
	for _, v := range cur.InputDelay {
		if v != 0 {
			allZeroInput = false
			break
		}
	}
	if allZeroInput {
		cur.InputDelay = nil
	}

	return cur, nil
}

// delaySteps is the whole-sample delay d, capped at horizon in float64 so a
// delay past the int range cannot wrap; a delay of horizon samples or more
// never reaches a response of that length.
func delaySteps(d float64, horizon int) int {
	if r := math.Round(d); r < float64(horizon) {
		return int(r)
	}
	return horizon
}

// absorbShifts rounds discrete delays to sample shifts and rejects a total
// that would give n states plus the shifts more than MaxAbsorbedDelayStates,
// summing in float64 so huge delays cannot overflow int.
func absorbShifts(n int, tau []float64) ([]int, int, error) {
	shifts := make([]int, len(tau))
	total := float64(n)
	for j, d := range tau {
		total += math.Round(d)
		if err := checkAbsorbedStates(total); err != nil {
			return nil, 0, err
		}
		shifts[j] = int(math.Round(d))
	}
	return shifts, int(total) - n, nil
}

// checkAbsorbedStates rejects a state count above MaxAbsorbedDelayStates or NaN.
func checkAbsorbedStates(total float64) error {
	if !(total <= MaxAbsorbedDelayStates) {
		return fmt.Errorf("absorbed model would have %g states, limit %d: %w", total, MaxAbsorbedDelayStates, ErrInvalidArgument)
	}
	return nil
}

func absorbInputDelay(sys *System) (*System, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("absorbInputDelay: %w", ErrWrongDomain)
	}

	n, m, p := sys.Dims()

	delays := make([]int, m)
	shifts, totalShift, err := absorbShifts(n, sys.InputDelay)
	if err != nil {
		return nil, err
	}
	copy(delays, shifts)

	if totalShift == 0 {
		cp := sys.Copy()
		cp.InputDelay = nil
		return cp, nil
	}

	nAug := n + totalShift

	aAug := make([]float64, nAug*nAug)
	bAug := make([]float64, nAug*m)
	cAug := make([]float64, p*nAug)
	dAug := make([]float64, p*m)

	if n > 0 {
		aRaw := sys.A.RawMatrix()
		for i := range n {
			copy(aAug[i*nAug:i*nAug+n], aRaw.Data[i*aRaw.Stride:i*aRaw.Stride+n])
		}
	}

	if n > 0 {
		cRaw := sys.C.RawMatrix()
		for i := range p {
			copy(cAug[i*nAug:i*nAug+n], cRaw.Data[i*cRaw.Stride:i*cRaw.Stride+n])
		}
	}

	bRaw := sys.B.RawMatrix()
	dRaw := sys.D.RawMatrix()

	lastShift := make([]int, m)
	offset := n
	for j := range m {
		dj := delays[j]
		lastShift[j] = -1
		if dj == 0 {
			if n > 0 {
				for i := range n {
					bAug[i*m+j] = bRaw.Data[i*bRaw.Stride+j]
				}
			}
			for i := range p {
				dAug[i*m+j] = dRaw.Data[i*dRaw.Stride+j]
			}
			continue
		}

		bAug[offset*m+j] = 1

		for t := 1; t < dj; t++ {
			aAug[(offset+t)*nAug+(offset+t-1)] = 1
		}

		last := offset + dj - 1
		lastShift[j] = last
		if n > 0 {
			for i := range n {
				aAug[i*nAug+last] = bRaw.Data[i*bRaw.Stride+j]
			}
		}
		for i := range p {
			cAug[i*nAug+last] += dRaw.Data[i*dRaw.Stride+j]
		}

		offset += dj
	}

	aAugMat := mat.NewDense(nAug, nAug, aAug)
	bAugMat := denseFromData(nAug, m, bAug)
	cAugMat := denseFromData(p, nAug, cAug)
	dAugMat := denseFromData(p, m, dAug)

	augSys, err := newNoCopy(aAugMat, bAugMat, cAugMat, dAugMat, sys.Dt)
	if err != nil {
		return nil, err
	}
	augSys.E = augmentDescriptorE(sys.E, n, nAug)
	augSys.LFT = inputShiftLFT(sys.LFT, n, nAug, p, lastShift)
	augSys.Delay = copyDelayOrNil(sys.Delay)
	if sys.OutputDelay != nil {
		augSys.OutputDelay = make([]float64, len(sys.OutputDelay))
		copy(augSys.OutputDelay, sys.OutputDelay)
	}
	propagateIONames(augSys, sys)
	return augSys, nil
}

func absorbOutputDelay(sys *System) (*System, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("absorbOutputDelay: %w", ErrWrongDomain)
	}

	n, m, p := sys.Dims()

	delays := make([]int, p)
	shifts, totalShift, err := absorbShifts(n, sys.OutputDelay)
	if err != nil {
		return nil, err
	}
	copy(delays, shifts)

	if totalShift == 0 {
		cp := sys.Copy()
		cp.OutputDelay = nil
		return cp, nil
	}

	nAug := n + totalShift

	aAug := make([]float64, nAug*nAug)
	bAug := make([]float64, nAug*m)
	cAug := make([]float64, p*nAug)
	dAug := make([]float64, p*m)

	if n > 0 {
		aRaw := sys.A.RawMatrix()
		for i := range n {
			copy(aAug[i*nAug:i*nAug+n], aRaw.Data[i*aRaw.Stride:i*aRaw.Stride+n])
		}

		bRaw := sys.B.RawMatrix()
		for i := range n {
			copy(bAug[i*m:i*m+m], bRaw.Data[i*bRaw.Stride:i*bRaw.Stride+m])
		}
	}

	cRaw := sys.C.RawMatrix()
	dRaw := sys.D.RawMatrix()

	firstShift := make([]int, p)
	offset := n
	for i := range p {
		di := delays[i]
		firstShift[i] = -1
		if di == 0 {
			if n > 0 {
				copy(cAug[i*nAug:i*nAug+n], cRaw.Data[i*cRaw.Stride:i*cRaw.Stride+n])
			}
			copy(dAug[i*m:i*m+m], dRaw.Data[i*dRaw.Stride:i*dRaw.Stride+m])
			continue
		}

		firstShift[i] = offset
		// w_1[k+1] = C[i,:]*x[k] + D[i,:]*u[k]
		if n > 0 {
			copy(aAug[offset*nAug:offset*nAug+n], cRaw.Data[i*cRaw.Stride:i*cRaw.Stride+n])
		}
		copy(bAug[offset*m:offset*m+m], dRaw.Data[i*dRaw.Stride:i*dRaw.Stride+m])

		// w_{t+1}[k+1] = w_t[k]
		for t := 1; t < di; t++ {
			aAug[(offset+t)*nAug+(offset+t-1)] = 1
		}

		// y_i[k] = w_{d_i}[k]
		cAug[i*nAug+(offset+di-1)] = 1

		offset += di
	}

	aAugMat := mat.NewDense(nAug, nAug, aAug)
	bAugMat := denseFromData(nAug, m, bAug)
	cAugMat := denseFromData(p, nAug, cAug)
	dAugMat := denseFromData(p, m, dAug)

	augSys, err := newNoCopy(aAugMat, bAugMat, cAugMat, dAugMat, sys.Dt)
	if err != nil {
		return nil, err
	}
	augSys.E = augmentDescriptorE(sys.E, n, nAug)
	augSys.LFT = outputShiftLFT(sys.LFT, n, nAug, m, firstShift)
	augSys.Delay = copyDelayOrNil(sys.Delay)
	if sys.InputDelay != nil {
		augSys.InputDelay = make([]float64, len(sys.InputDelay))
		copy(augSys.InputDelay, sys.InputDelay)
	}
	propagateIONames(augSys, sys)
	return augSys, nil
}

// augmentDescriptorE extends E with identity rows for the shift-register
// states appended after the first n states.
func augmentDescriptorE(E *mat.Dense, n, nAug int) *mat.Dense {
	if E == nil {
		return nil
	}
	out := mat.NewDense(nAug, nAug, nil)
	setBlock(out, 0, 0, E)
	raw := out.RawMatrix()
	for i := n; i < nAug; i++ {
		raw.Data[i*raw.Stride+i] = 1
	}
	return out
}

func copyLFTWithStates(lft *LFTDelay, n, nAug, m, p int) *LFTDelay {
	q := len(lft.Tau)
	out := &LFTDelay{
		Tau: append([]float64(nil), lft.Tau...),
		B2:  newDense(nAug, q),
		C2:  newDense(q, nAug),
		D12: denseCopySafe(lft.D12, p, q),
		D21: denseCopySafe(lft.D21, q, m),
		D22: denseCopySafe(lft.D22, q, q),
	}
	if n > 0 {
		setBlock(out.B2, 0, 0, lft.B2)
		setBlock(out.C2, 0, 0, lft.C2)
	}
	return out
}

// inputShiftLFT moves each delayed input's D21 column onto the C2 column of
// its register's last state, so internal delays see the delayed input.
func inputShiftLFT(lft *LFTDelay, n, nAug, p int, lastShift []int) *LFTDelay {
	if lft == nil || len(lft.Tau) == 0 {
		return nil
	}
	m := len(lastShift)
	out := copyLFTWithStates(lft, n, nAug, m, p)
	c2 := out.C2.RawMatrix()
	d21 := out.D21.RawMatrix()
	for j, last := range lastShift {
		if last < 0 {
			continue
		}
		for k := range len(lft.Tau) {
			c2.Data[k*c2.Stride+last] = d21.Data[k*d21.Stride+j]
			d21.Data[k*d21.Stride+j] = 0
		}
	}
	return out
}

// outputShiftLFT moves each delayed output's D12 row onto the B2 row of its
// register's first state, so the register captures the full undelayed output.
func outputShiftLFT(lft *LFTDelay, n, nAug, m int, firstShift []int) *LFTDelay {
	if lft == nil || len(lft.Tau) == 0 {
		return nil
	}
	out := copyLFTWithStates(lft, n, nAug, m, len(firstShift))
	q := len(lft.Tau)
	b2 := out.B2.RawMatrix()
	d12 := out.D12.RawMatrix()
	for i, first := range firstShift {
		if first < 0 {
			continue
		}
		copy(b2.Data[first*b2.Stride:first*b2.Stride+q], d12.Data[i*d12.Stride:i*d12.Stride+q])
		clear(d12.Data[i*d12.Stride : i*d12.Stride+q])
	}
	return out
}

func buildPadeBank(delays []float64, order int) (*System, error) {
	return buildContinuousPadeDelayBank(delays, order)
}

func absorbInputDelayContinuous(sys *System, order int) (*System, error) {
	hasInput := false
	if sys.InputDelay != nil {
		for _, v := range sys.InputDelay {
			if v != 0 {
				hasInput = true
				break
			}
		}
	}
	if !hasInput {
		cp := sys.Copy()
		cp.InputDelay = nil
		return cp, nil
	}

	bank, err := buildPadeBank(sys.InputDelay, order)
	if err != nil {
		return nil, fmt.Errorf("absorbInputDelayContinuous: %w", err)
	}

	plant := sys.Copy()
	plant.InputDelay = nil
	plant.Delay = nil

	result, err := series(bank, plant)
	if err != nil {
		return nil, fmt.Errorf("absorbInputDelayContinuous: %w", err)
	}
	return keepIODelay(result, sys.Delay), nil
}

func absorbOutputDelayContinuous(sys *System, order int) (*System, error) {
	hasOutput := false
	if sys.OutputDelay != nil {
		for _, v := range sys.OutputDelay {
			if v != 0 {
				hasOutput = true
				break
			}
		}
	}
	if !hasOutput {
		cp := sys.Copy()
		cp.OutputDelay = nil
		return cp, nil
	}

	bank, err := buildPadeBank(sys.OutputDelay, order)
	if err != nil {
		return nil, fmt.Errorf("absorbOutputDelayContinuous: %w", err)
	}

	plant := sys.Copy()
	plant.OutputDelay = nil
	plant.Delay = nil

	result, err := series(plant, bank)
	if err != nil {
		return nil, fmt.Errorf("absorbOutputDelayContinuous: %w", err)
	}
	return keepIODelay(result, sys.Delay), nil
}

// keepIODelay restores the I/O-delay matrix of a plant wrapped by a diagonal
// Padé bank: each bank channel scales one input (or output), so delay (i,j)
// still sits on path (i,j) of the result.
func keepIODelay(result *System, delay *mat.Dense) *System {
	if delay != nil && delayMatrixHasNonzero(delay) {
		result.Delay = mat.DenseCopyOf(delay)
	}
	return result
}

func absorbIODelayContinuous(sys *System, order int) (*System, error) {
	if sys.Delay == nil {
		cp := sys.Copy()
		return cp, nil
	}

	_, m, p := sys.Dims()

	hasNonzero := false
	raw := sys.Delay.RawMatrix()
	for i := range p {
		for j := range m {
			if raw.Data[i*raw.Stride+j] != 0 {
				hasNonzero = true
				break
			}
		}
		if hasNonzero {
			break
		}
	}
	if !hasNonzero {
		cp := sys.Copy()
		cp.Delay = nil
		return cp, nil
	}

	inDel, outDel, residual := sys.decomposeIODelay()
	if delayMatrixHasNonzero(residual) {
		return newResidualDelaySplit(sys).apply(sys, func(piece *System) (*System, error) {
			cur, err := absorbInputDelayContinuous(piece, order)
			if err != nil {
				return nil, err
			}
			return absorbOutputDelayContinuous(cur, order)
		})
	}

	cp := sys.Copy()

	if cp.InputDelay == nil {
		cp.InputDelay = make([]float64, m)
	}
	for j := range m {
		cp.InputDelay[j] += inDel[j]
	}

	if cp.OutputDelay == nil {
		cp.OutputDelay = make([]float64, p)
	}
	for i := range p {
		cp.OutputDelay[i] += outDel[i]
	}

	cp.Delay = residual

	cur := cp
	var err error

	hasInput := false
	for _, v := range cur.InputDelay {
		if v != 0 {
			hasInput = true
			break
		}
	}
	if hasInput {
		cur, err = absorbInputDelayContinuous(cur, order)
		if err != nil {
			return nil, err
		}
	}

	hasOutput := false
	for _, v := range cur.OutputDelay {
		if v != 0 {
			hasOutput = true
			break
		}
	}
	if hasOutput {
		cur, err = absorbOutputDelayContinuous(cur, order)
		if err != nil {
			return nil, err
		}
	} else {
		cur.OutputDelay = nil
	}

	allZeroInput := true
	for _, v := range cur.InputDelay {
		if v != 0 {
			allZeroInput = false
			break
		}
	}
	if allZeroInput {
		cur.InputDelay = nil
	}

	return cur, nil
}

func (sys *System) decomposeIODelay() (inputDelay, outputDelay []float64, residual *mat.Dense) {
	return splitDelayMatrix(sys.Delay, sys.IsDiscrete())
}

// decomposeIODelay splits a continuous delay matrix, suppressing roundoff
// in derived delays relative to the largest delay.
func decomposeIODelay(ioDelay *mat.Dense) (inputDelay, outputDelay []float64, residual *mat.Dense) {
	return splitDelayMatrix(ioDelay, false)
}

// splitDelayMatrix finds nonnegative terms with delay[i,j] = out[i] + in[j]
// + residual[i,j]. The input-first tie break determines the free response.
func splitDelayMatrix(ioDelay *mat.Dense, discrete bool) (inputDelay, outputDelay []float64, residual *mat.Dense) {
	raw := ioDelay.RawMatrix()
	p, m := raw.Rows, raw.Cols

	scale := 0.0
	for i := range p {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+m] {
			scale = max(scale, math.Abs(v))
		}
	}
	inI, outI, resI := decomposeInputFirst(raw.Data, raw.Stride, p, m)
	inO, outO, resO := decomposeOutputFirst(raw.Data, raw.Stride, p, m)
	if !discrete {
		snapDelayRoundoff(outI, scale)
		snapDelayRoundoff(resI, scale)
		snapDelayRoundoff(inO, scale)
		snapDelayRoundoff(resO, scale)
	}

	sumI, sumO := 0.0, 0.0
	for _, v := range resI {
		sumI += v
	}
	for _, v := range resO {
		sumO += v
	}

	// Above 2^53 even subtracting a single sample can leave the same
	// float. Check any apparent split using exact column offsets.
	if discrete && scale > 1<<53 && (sumI == 0 || sumO == 0) {
		for i := range p {
			row := raw.Data[i*raw.Stride : i*raw.Stride+m]
			ref := dd{hi: row[0]}.addExact(-inI[0])
			for j := 1; j < m; j++ {
				if (dd{hi: row[j]}).addExact(-inI[j]) != ref {
					return make([]float64, m), make([]float64, p), mat.DenseCopyOf(ioDelay)
				}
			}
		}
	}

	if sumI <= sumO {
		return inI, outI, mat.NewDense(p, m, resI)
	}
	return inO, outO, mat.NewDense(p, m, resO)
}

func decomposeInputFirst(data []float64, stride, p, m int) (inputDelay, outputDelay, residual []float64) {
	inputDelay = make([]float64, m)
	outputDelay = make([]float64, p)
	residual = make([]float64, p*m)

	for j := range m {
		mn := math.Inf(1)
		for i := range p {
			if v := data[i*stride+j]; v < mn {
				mn = v
			}
		}
		inputDelay[j] = mn
	}

	for i := range p {
		for j := range m {
			residual[i*m+j] = data[i*stride+j] - inputDelay[j]
		}
	}

	for i := range p {
		mn := math.Inf(1)
		for j := range m {
			if v := residual[i*m+j]; v < mn {
				mn = v
			}
		}
		outputDelay[i] = mn
	}

	for i := range p {
		for j := range m {
			residual[i*m+j] -= outputDelay[i]
		}
	}

	return
}

func decomposeOutputFirst(data []float64, stride, p, m int) (inputDelay, outputDelay, residual []float64) {
	inputDelay = make([]float64, m)
	outputDelay = make([]float64, p)
	residual = make([]float64, p*m)

	for i := range p {
		mn := math.Inf(1)
		for j := range m {
			if v := data[i*stride+j]; v < mn {
				mn = v
			}
		}
		outputDelay[i] = mn
	}

	for i := range p {
		for j := range m {
			residual[i*m+j] = data[i*stride+j] - outputDelay[i]
		}
	}

	for j := range m {
		mn := math.Inf(1)
		for i := range p {
			if v := residual[i*m+j]; v < mn {
				mn = v
			}
		}
		inputDelay[j] = mn
	}

	for i := range p {
		for j := range m {
			residual[i*m+j] -= inputDelay[j]
		}
	}

	return
}

// splitIODelayForInitialState moves Delay into InputDelay and OutputDelay,
// split as decomposeIODelay (and PullDelaysToLFT) does, when x0 is nonzero.
// MATLAB ss has no I/O delay matrix: ss(tf) distributes it over input and
// output delays, and an output delay τ_i delays the whole output, so the free
// response y_i = C_i·x(t−τ_i) is zero before τ_i while delay lines start
// empty (https://www.mathworks.com/help/control/ug/specifying-time-delays.html).
// A Delay with no exact input+output split needs extra states that x0 cannot
// seed, so a nonzero x0 then returns ErrDelayUnsupported.
func (sys *System) splitIODelayForInitialState(x0 *mat.VecDense) (*System, error) {
	if sys.Delay == nil || x0 == nil || allZeroVec(x0) {
		return sys, nil
	}
	in, out, residual := sys.decomposeIODelay()
	if delayMatrixHasNonzero(residual) {
		return nil, fmt.Errorf("nonzero x0 with an I/O delay matrix that has no input+output split: %w", ErrDelayUnsupported)
	}
	_, m, p := sys.Dims()
	cp := sys.Copy()
	if cp.InputDelay == nil {
		cp.InputDelay = make([]float64, m)
	}
	for j, d := range in {
		cp.InputDelay[j] += d
	}
	if cp.OutputDelay == nil {
		cp.OutputDelay = make([]float64, p)
	}
	for i, d := range out {
		cp.OutputDelay[i] += d
	}
	cp.Delay = nil
	return cp, nil
}

// foldStaticResidual moves each input (output) delay into the residual of its
// column (row) when that column (row) has residual delay, repeating until no
// remaining input/output delay touches a residual cell. One fold can create
// residual in another channel, so a single pass is not enough.
func foldStaticResidual(residual *mat.Dense, in, out []float64) {
	r := residual.RawMatrix()
	p, m := r.Rows, r.Cols
	for changed := true; changed; {
		changed = false
		for j := range m {
			if in[j] == 0 {
				continue
			}
			for i := range p {
				if r.Data[i*r.Stride+j] > 0 {
					for k := range p {
						r.Data[k*r.Stride+j] += in[j]
					}
					in[j] = 0
					changed = true
					break
				}
			}
		}
		for i := range p {
			if out[i] == 0 {
				continue
			}
			row := r.Data[i*r.Stride : i*r.Stride+m]
			if slices.ContainsFunc(row, func(v float64) bool { return v > 0 }) {
				for k := range row {
					row[k] += out[i]
				}
				out[i] = 0
				changed = true
			}
		}
	}
}

type delayEntry struct {
	row, col int
	tau      float64
	kind     byte // 'i' input, 'o' output, 'd' io-delay
}

// PullDelaysToLFT returns a copy of the system where all I/O delays (InputDelay,
// OutputDelay, and IODelay) have been pulled into the InternalDelay (LFT) structure.
// Successive delays can remain separate to avoid losing samples or overflowing.
func (sys *System) PullDelaysToLFT() (*System, error) {
	if err := requireFiniteSystem("PullDelaysToLFT", sys); err != nil {
		return nil, err
	}
	return sys.pullDelaysToLFT()
}

// pullDelaysToLFT is PullDelaysToLFT without the validity checks. Its
// blocks are copies, so a finite model gives a finite result.
func (sys *System) pullDelaysToLFT() (*System, error) {
	if !sys.HasDelay() {
		return sys.Copy(), nil
	}

	hasIODelay := sys.Delay != nil || sys.InputDelay != nil || sys.OutputDelay != nil
	if !hasIODelay {
		return sys.Copy(), nil
	}

	if sys.Delay != nil && sys.separateDelayLayers() {
		return sys.pullDelayLayers()
	}

	n, m, p := sys.Dims()
	cur := sys.Copy()

	if cur.Delay != nil {
		inDel, outDel, residual := cur.decomposeIODelay()
		hasResidual := delayMatrixHasNonzero(residual)
		if sys.IsDiscrete() && maxAbsDense(cur.Delay) > 1<<53 {
			if !hasResidual {
				return cur.pullWideSampleSplit(inDel)
			}
			// A static unsplit matrix can keep every path as stored.
			if n == 0 && sys.internalDelayCount() == 0 {
				clear(inDel)
				clear(outDel)
				residual = cur.Delay
			}
		}
		if cur.InputDelay == nil {
			cur.InputDelay = make([]float64, m)
		}
		for j := range m {
			cur.InputDelay[j] += inDel[j]
		}
		if cur.OutputDelay == nil {
			cur.OutputDelay = make([]float64, p)
		}
		for i := range p {
			cur.OutputDelay[i] += outDel[i]
		}

		if (n > 0 || sys.internalDelayCount() > 0) && hasResidual {
			return newResidualDelaySplit(sys).apply(sys, (*System).PullDelaysToLFT)
		}
		if hasResidual {
			foldStaticResidual(residual, cur.InputDelay, cur.OutputDelay)
			cur.Delay = residual
		} else {
			cur.Delay = nil
		}
	}

	var entries []delayEntry
	if cur.InputDelay != nil {
		for j, tau := range cur.InputDelay {
			if tau > 0 {
				entries = append(entries, delayEntry{0, j, tau, 'i'})
			}
		}
	}
	if cur.OutputDelay != nil {
		for i, tau := range cur.OutputDelay {
			if tau > 0 {
				entries = append(entries, delayEntry{i, 0, tau, 'o'})
			}
		}
	}
	if cur.Delay != nil {
		raw := cur.Delay.RawMatrix()
		for i := range p {
			for j := range m {
				v := raw.Data[i*raw.Stride+j]
				if v > 0 {
					entries = append(entries, delayEntry{i, j, v, 'd'})
				}
			}
		}
	}

	N0 := sys.internalDelayCount()
	Nnew := len(entries)
	N := N0 + Nnew
	taus := make([]float64, 0, N)
	if N0 > 0 {
		taus = append(taus, sys.LFT.Tau...)
	}
	for _, e := range entries {
		taus = append(taus, e.tau)
	}

	b2 := mat.NewDense(max(n, 1), N, nil)
	c2 := mat.NewDense(N, max(n, 1), nil)
	d12 := mat.NewDense(max(p, 1), N, nil)
	d21 := mat.NewDense(N, max(m, 1), nil)
	d22 := mat.NewDense(N, N, nil)

	if N0 > 0 {
		if n > 0 {
			setBlock(b2, 0, 0, sys.LFT.B2)
			setBlock(c2, 0, 0, sys.LFT.C2)
		}
		setBlock(d12, 0, 0, sys.LFT.D12)
		setBlock(d21, 0, 0, sys.LFT.D21)
		setBlock(d22, 0, 0, sys.LFT.D22)
	}

	newB := mat.DenseCopyOf(cur.B)
	newC := mat.DenseCopyOf(cur.C)
	newD := mat.DenseCopyOf(cur.D)

	inputDelayIdx := make(map[int]int)
	{
		tmpIdx := N0
		for _, e := range entries {
			if e.kind == 'i' {
				inputDelayIdx[e.col] = tmpIdx
			}
			tmpIdx++
		}
	}
	outputDelayRows := make(map[int]bool)
	for _, e := range entries {
		if e.kind == 'o' {
			outputDelayRows[e.row] = true
		}
	}

	b2Raw := b2.RawMatrix()
	c2Raw := c2.RawMatrix()
	d12Raw := d12.RawMatrix()
	d21Raw := d21.RawMatrix()
	d22Raw := d22.RawMatrix()
	newBRaw := newB.RawMatrix()
	newCRaw := newC.RawMatrix()
	newDRaw := newD.RawMatrix()
	curBRaw := cur.B.RawMatrix()
	curCRaw := cur.C.RawMatrix()
	curDRaw := cur.D.RawMatrix()

	idx := N0
	for _, e := range entries {
		switch e.kind {
		case 'i':
			j := e.col
			for k := range N0 {
				d22Raw.Data[k*d22Raw.Stride+idx] = d21Raw.Data[k*d21Raw.Stride+j]
				d21Raw.Data[k*d21Raw.Stride+j] = 0
			}
			if n > 0 {
				for i := range n {
					b2Raw.Data[i*b2Raw.Stride+idx] = curBRaw.Data[i*curBRaw.Stride+j]
					newBRaw.Data[i*newBRaw.Stride+j] = 0
				}
			}
			for i := range p {
				dVal := curDRaw.Data[i*curDRaw.Stride+j]
				if !outputDelayRows[i] {
					d12Raw.Data[i*d12Raw.Stride+idx] = dVal
				}
				newDRaw.Data[i*newDRaw.Stride+j] = 0
			}
			d21Raw.Data[idx*d21Raw.Stride+j] = 1

		case 'o':
			i := e.row
			for k := range N0 {
				d22Raw.Data[idx*d22Raw.Stride+k] = d12Raw.Data[i*d12Raw.Stride+k]
				d12Raw.Data[i*d12Raw.Stride+k] = 0
			}
			if n > 0 {
				for j := range n {
					c2Raw.Data[idx*c2Raw.Stride+j] = curCRaw.Data[i*curCRaw.Stride+j]
					newCRaw.Data[i*newCRaw.Stride+j] = 0
				}
			}
			for j := range m {
				dVal := curDRaw.Data[i*curDRaw.Stride+j]
				if inIdx, ok := inputDelayIdx[j]; ok {
					d22Raw.Data[idx*d22Raw.Stride+inIdx] = dVal
				} else {
					d21Raw.Data[idx*d21Raw.Stride+j] = dVal
				}
				newDRaw.Data[i*newDRaw.Stride+j] = 0
			}
			d12Raw.Data[i*d12Raw.Stride+idx] = 1

		case 'd':
			i, j := e.row, e.col
			d21Raw.Data[idx*d21Raw.Stride+j] = 1
			d12Raw.Data[i*d12Raw.Stride+idx] = newDRaw.Data[i*newDRaw.Stride+j]
			newDRaw.Data[i*newDRaw.Stride+j] = 0
		}
		idx++
	}

	if n == 0 {
		b2 = &mat.Dense{}
		c2 = &mat.Dense{}
	} else {
		b2 = resizeDense(b2, n, N)
		c2 = resizeDense(c2, N, n)
	}
	d12 = resizeDense(d12, p, N)
	d21 = resizeDense(d21, N, m)
	d22 = resizeDense(d22, N, N)

	res := &System{
		A:  denseCopy(cur.A),
		B:  newB,
		C:  newC,
		D:  newD,
		E:  cur.E,
		Dt: cur.Dt,
		LFT: &LFTDelay{
			Tau: taus,
			B2:  b2,
			C2:  c2,
			D12: d12,
			D21: d21,
			D22: d22,
		},
	}
	propagateIONames(res, sys)
	res.StateName = copyStringSlice(sys.StateName)
	return res, nil
}

// GetDelayModel returns the delay-free model H and internal delays tau of sys,
// as MATLAB [H,tau] = getDelayModel(sys)
// (https://www.mathworks.com/help/control/ref/getdelaymodel.html). Input,
// output and I/O delays are first pulled into internal delays. The last
// len(tau) inputs and outputs of H are the delay channels: sys is the LFT of H
// closed by exp(-s·tau) (z^-tau for discrete models). A model without delays
// returns a copy of sys and an empty tau.
func (sys *System) GetDelayModel() (H *System, tau []float64, err error) {
	if err := requireFiniteSystem("GetDelayModel", sys); err != nil {
		return nil, nil, err
	}
	return sys.getDelayModel()
}

// getDelayModel is GetDelayModel without the finiteness checks; see
// pullDelaysToLFT.
func (sys *System) getDelayModel() (H *System, tau []float64, err error) {
	if err := requireSystem("GetDelayModel", sys); err != nil {
		return nil, nil, err
	}
	if !sys.HasDelay() {
		return sys.Copy(), []float64{}, nil
	}

	lft, err := sys.pullDelaysToLFT()
	if err != nil {
		return nil, nil, fmt.Errorf("GetDelayModel: %w", err)
	}

	// Get augmented model H from LFT structure
	n, m, p := lft.Dims()
	N := len(lft.LFT.Tau)
	tau = make([]float64, N)
	copy(tau, lft.LFT.Tau)

	H = &System{
		A:  denseCopy(lft.A),
		B:  newDense(n, m+N),
		C:  newDense(p+N, n),
		D:  newDense(p+N, m+N),
		E:  copyDescriptorE(lft.E),
		Dt: lft.Dt,
	}
	if n > 0 {
		setBlock(H.B, 0, 0, lft.B)
		setBlock(H.B, 0, m, lft.LFT.B2)
		setBlock(H.C, 0, 0, lft.C)
		setBlock(H.C, p, 0, lft.LFT.C2)
	}
	setBlock(H.D, 0, 0, lft.D)
	setBlock(H.D, 0, m, lft.LFT.D12)
	setBlock(H.D, p, 0, lft.LFT.D21)
	setBlock(H.D, p, m, lft.LFT.D22)

	return H, tau, nil
}

// SetDelayModel builds a model with internal delays tau from the delay-free
// model H partitioned as in GetDelayModel, the inverse of GetDelayModel;
// it mirrors MATLAB setDelayModel(H,tau)
// (https://www.mathworks.com/help/control/ref/setdelaymodel.html). The last
// len(tau) inputs and outputs of H are the delay channels. Each tau must be
// finite and positive, and an integer number of samples for a discrete H. An
// empty tau returns a copy of H.
func SetDelayModel(H *System, tau []float64) (*System, error) {
	if err := requireFiniteSystem("SetDelayModel", H); err != nil {
		return nil, err
	}
	return setDelayModel(H, tau)
}

// setDelayModel is SetDelayModel without the finiteness checks; see
// pullDelaysToLFT.
func setDelayModel(H *System, tau []float64) (*System, error) {
	if err := requireSystem("SetDelayModel", H); err != nil {
		return nil, err
	}
	N := len(tau)
	if N == 0 {
		return H.Copy(), nil
	}
	if err := validateInternalTau(tau, H.Dt); err != nil {
		return nil, fmt.Errorf("SetDelayModel: %w", err)
	}

	n, mN, pN := H.Dims()
	if mN < N || pN < N {
		return nil, fmt.Errorf("SetDelayModel: H is %d×%d, too small for %d internal delays: %w",
			pN, mN, N, ErrDimensionMismatch)
	}
	m := mN - N
	p := pN - N
	if n == 0 {
		if err := storableStaticGain("SetDelayModel", p, m); err != nil {
			return nil, err
		}
	}

	var aMat *mat.Dense
	if n > 0 {
		aMat = mat.DenseCopyOf(H.A)
	} else {
		aMat = &mat.Dense{}
	}

	bData := make([]float64, n*m)
	b2Data := make([]float64, n*N)
	cData := make([]float64, p*n)
	c2Data := make([]float64, N*n)
	dData := make([]float64, p*m)
	d12Data := make([]float64, p*N)
	d21Data := make([]float64, N*m)
	d22Data := make([]float64, N*N)

	if n > 0 {
		hbRaw := H.B.RawMatrix()
		for i := range n {
			copy(bData[i*m:i*m+m], hbRaw.Data[i*hbRaw.Stride:i*hbRaw.Stride+m])
			copy(b2Data[i*N:i*N+N], hbRaw.Data[i*hbRaw.Stride+m:i*hbRaw.Stride+mN])
		}

		hcRaw := H.C.RawMatrix()
		for i := range p {
			copy(cData[i*n:i*n+n], hcRaw.Data[i*hcRaw.Stride:i*hcRaw.Stride+n])
		}
		for i := range N {
			copy(c2Data[i*n:i*n+n], hcRaw.Data[(p+i)*hcRaw.Stride:(p+i)*hcRaw.Stride+n])
		}
	}

	hdRaw := H.D.RawMatrix()
	for i := range p {
		copy(dData[i*m:i*m+m], hdRaw.Data[i*hdRaw.Stride:i*hdRaw.Stride+m])
		copy(d12Data[i*N:i*N+N], hdRaw.Data[i*hdRaw.Stride+m:i*hdRaw.Stride+mN])
	}
	for i := range N {
		copy(d21Data[i*m:i*m+m], hdRaw.Data[(p+i)*hdRaw.Stride:(p+i)*hdRaw.Stride+m])
		copy(d22Data[i*N:i*N+N], hdRaw.Data[(p+i)*hdRaw.Stride+m:(p+i)*hdRaw.Stride+mN])
	}

	tauCopy := make([]float64, N)
	copy(tauCopy, tau)

	b2Mat, c2Mat := &mat.Dense{}, &mat.Dense{}
	if n > 0 {
		b2Mat = mat.NewDense(n, N, b2Data)
		c2Mat = mat.NewDense(N, n, c2Data)
	}

	var bMat, cMat, dMat *mat.Dense
	if n > 0 && m > 0 {
		bMat = mat.NewDense(n, m, bData)
	} else if n > 0 {
		bMat = newDense(n, m)
	} else {
		bMat = &mat.Dense{}
	}
	if p > 0 && n > 0 {
		cMat = mat.NewDense(p, n, cData)
	} else if p > 0 {
		cMat = newDense(p, n)
	} else {
		cMat = &mat.Dense{}
	}
	if p > 0 && m > 0 {
		dMat = mat.NewDense(p, m, dData)
	} else {
		dMat = newDense(p, m)
	}

	result := &System{
		A:  aMat,
		B:  bMat,
		C:  cMat,
		D:  dMat,
		E:  copyDescriptorE(H.E),
		Dt: H.Dt,
		LFT: &LFTDelay{
			Tau: tauCopy,
			B2:  b2Mat,
			C2:  c2Mat,
			D12: denseFromData(p, N, d12Data),
			D21: denseFromData(N, m, d21Data),
			D22: mat.NewDense(N, N, d22Data),
		},
	}
	propagateIONames(result, H)
	return result, nil
}

func copyDelayOrNil(m *mat.Dense) *mat.Dense {
	if m == nil {
		return nil
	}
	r, c := m.Dims()
	if r == 0 || c == 0 {
		return nil
	}
	return mat.DenseCopyOf(m)
}

func validateDelay(delay *mat.Dense, p, m int, dt float64) error {
	if delay == nil {
		return nil
	}
	dr, dc := delay.Dims()
	if dr != p || dc != m {
		return fmt.Errorf("delay %d×%d != p×m %d×%d: %w", dr, dc, p, m, ErrDimensionMismatch)
	}
	raw := delay.RawMatrix()
	for i := range dr {
		for j := range dc {
			if err := validateDelayValue(raw.Data[i*raw.Stride+j], dt); err != nil {
				return err
			}
		}
	}
	return nil
}

func convertDelayToDiscrete(delay *mat.Dense, dt float64) (*mat.Dense, error) {
	return newTimeDomain(dt).convertDelayMatrixToDiscrete(delay)
}

func convertDelayToContinuous(delay *mat.Dense, dt float64) *mat.Dense {
	return newTimeDomain(dt).convertDelayMatrixToContinuous(delay)
}

func denseToSlice2D(m *mat.Dense) [][]float64 {
	if m == nil {
		return nil
	}
	raw := m.RawMatrix()
	r, c := raw.Rows, raw.Cols
	out := make([][]float64, r)
	for i := range r {
		out[i] = make([]float64, c)
		copy(out[i], raw.Data[i*raw.Stride:i*raw.Stride+c])
	}
	return out
}

func slice2DToDense(s [][]float64) *mat.Dense {
	if s == nil {
		return nil
	}
	p := len(s)
	if p == 0 {
		return nil
	}
	m := len(s[0])
	data := make([]float64, p*m)
	for i := range p {
		copy(data[i*m:], s[i][:m])
	}
	return mat.NewDense(p, m, data)
}

// MinimalLFT returns a copy of sys with disconnected internal delay channels
// removed. It can combine equal delays whose drives and feedback establish
// proportional signals, assuming zero delay history.
func (sys *System) MinimalLFT() (*System, error) {
	if err := requireFiniteSystem("MinimalLFT", sys); err != nil {
		return nil, err
	}
	return sys.minimalLFT()
}

// minimalLFT is MinimalLFT without the validity checks; see pullDelaysToLFT.
func (sys *System) minimalLFT() (*System, error) {
	if !sys.HasInternalDelay() {
		return sys.Copy(), nil
	}

	N := len(sys.LFT.Tau)
	n, m, p := sys.Dims()

	keep := make([]int, 0, N)
	for j := range N {
		if !isZeroGainChannel(sys.LFT, j) {
			keep = append(keep, j)
		}
	}

	if len(keep) == 0 {
		result := sys.Copy()
		result.LFT = nil
		return result, nil
	}

	cur := sys
	if len(keep) < N {
		cur = lftSelectChannels(sys, keep, n, m, p)
	}

	merged := lftMergeProportional(cur, n, m, p)

	if merged == cur && cur == sys {
		return sys.Copy(), nil
	}
	if merged == cur {
		return cur, nil
	}
	return merged, nil
}

func lftSelectChannels(sys *System, keep []int, n, m, p int) *System {
	Nk := len(keep)
	newTau := make([]float64, Nk)
	newB2 := newDense(n, Nk)
	newC2 := newDense(Nk, n)
	newD12 := newDense(p, Nk)
	newD21 := newDense(Nk, m)
	newD22 := newDense(Nk, Nk)

	b2Raw := rawOrEmpty(sys.LFT.B2)
	c2Raw := rawOrEmpty(sys.LFT.C2)
	d12Raw := rawOrEmpty(sys.LFT.D12)
	d21Raw := rawOrEmpty(sys.LFT.D21)
	d22Raw := rawOrEmpty(sys.LFT.D22)
	nb2 := newB2.RawMatrix()
	nc2 := newC2.RawMatrix()
	nd12 := newD12.RawMatrix()
	nd21 := newD21.RawMatrix()
	nd22 := newD22.RawMatrix()

	for ki, j := range keep {
		newTau[ki] = sys.LFT.Tau[j]
		for i := range n {
			nb2.Data[i*nb2.Stride+ki] = b2Raw.Data[i*b2Raw.Stride+j]
		}
		for i := range n {
			nc2.Data[ki*nc2.Stride+i] = c2Raw.Data[j*c2Raw.Stride+i]
		}
		for i := range p {
			nd12.Data[i*nd12.Stride+ki] = d12Raw.Data[i*d12Raw.Stride+j]
		}
		for i := range m {
			nd21.Data[ki*nd21.Stride+i] = d21Raw.Data[j*d21Raw.Stride+i]
		}
		for kj, jj := range keep {
			nd22.Data[ki*nd22.Stride+kj] = d22Raw.Data[j*d22Raw.Stride+jj]
		}
	}

	result := sys.Copy()
	result.LFT = &LFTDelay{Tau: newTau, B2: newB2, C2: newC2, D12: newD12, D21: newD21, D22: newD22}
	return result
}

func lftMergeProportional(sys *System, n, m, p int) *System {
	l := sys.LFT
	N := len(l.Tau)
	if N < 2 {
		return sys
	}

	c2, d21, d22 := rawOrEmpty(l.C2), rawOrEmpty(l.D21), rawOrEmpty(l.D22)
	type member struct {
		col   int
		scale *big.Rat
	}
	reps := make([]int, 0, N)
	groups := make([][]member, 0, N)
next:
	for j, tau := range l.Tau {
		for k, i := range reps {
			if tau != l.Tau[i] {
				continue
			}
			if a := proportionalRows(c2, d21, d22, i, j); a != nil {
				groups[k] = append(groups[k], member{j, a})
				continue next
			}
		}
		reps = append(reps, j)
		groups = append(groups, nil)
	}
	if len(reps) == N {
		return sys
	}

	// Substitute w_j = a·w_i everywhere, including drives of other delays.
	// Round the whole sum once. Keep the original if feedback would change
	// or a subnormal coefficient would lose precision.
	out := lftSelectChannels(sys, reps, n, m, p)
	var sum, term big.Rat
	combine := func(from, to *mat.Dense, rows []int) bool {
		src, dst := rawOrEmpty(from), rawOrEmpty(to)
		for i := range dst.Rows {
			r := i
			if rows != nil {
				r = rows[i]
			}
			for k, group := range groups {
				if len(group) == 0 {
					continue
				}
				v := &dst.Data[i*dst.Stride+k]
				sum.SetFloat64(*v)
				for _, j := range group {
					if x := src.Data[r*src.Stride+j.col]; x != 0 {
						term.SetFloat64(x)
						sum.Add(&sum, term.Mul(&term, j.scale))
					}
				}
				x, exact := exactRatFloat64(&sum)
				if !isFinite(x) || !exact && (rows != nil || math.Abs(x) < 0x1p-1022) {
					return false
				}
				*v = x
			}
		}
		return true
	}
	if !combine(l.B2, out.LFT.B2, nil) || !combine(l.D12, out.LFT.D12, nil) || !combine(l.D22, out.LFT.D22, reps) {
		return sys
	}
	return out
}

// Equal self feedback and proportional drives imply proportional delayed
// signals from zero history. Even a tiny unmatched drive can be amplified.
func proportionalRows(c2, d21, d22 blas64.General, i, j int) *big.Rat {
	q, s := d22.Data, d22.Stride
	if q[i*s+j] != 0 || q[j*s+i] != 0 || q[i*s+i] != q[j*s+j] {
		return nil
	}
	var scale *big.Rat
	var x, y big.Rat
	var equal bool
	for block, g := range [...]blas64.General{c2, d21, d22} {
		for k := range g.Cols {
			if block == 2 && (k == i || k == j) {
				continue
			}
			a, b := g.Data[i*g.Stride+k], g.Data[j*g.Stride+k]
			switch {
			case a == 0 || b == 0:
				if a != b {
					return nil
				}
			case scale == nil:
				equal = a == b
				scale = new(big.Rat).Quo(x.SetFloat64(b), y.SetFloat64(a))
			case equal:
				if a != b {
					return nil
				}
			case x.Mul(x.SetFloat64(a), scale).Cmp(y.SetFloat64(b)) != 0:
				return nil
			}
		}
	}
	return scale
}

func isZeroGainChannel(l *LFTDelay, j int) bool {
	for _, g := range [...]blas64.General{rawOrEmpty(l.B2), rawOrEmpty(l.D12), rawOrEmpty(l.D22)} {
		for i := range g.Rows {
			if g.Data[i*g.Stride+j] != 0 {
				return false
			}
		}
	}
	for _, g := range [...]blas64.General{rawOrEmpty(l.C2), rawOrEmpty(l.D21), rawOrEmpty(l.D22)} {
		for i := range g.Cols {
			if g.Data[j*g.Stride+i] != 0 {
				return false
			}
		}
	}
	return true
}

// ZeroDelayApprox returns sys with every internal delay set to zero, closing
// the delay loops algebraically. A model without internal delays is returned
// as a copy. An ill-posed loop (I-D22 singular) returns ErrAlgebraicLoop.
// Unresolved inverse rounding or cancellation gives a finite estimate
// with ErrAccuracyUnverified. If the search cannot establish the rank
// or find a finite estimate, it returns ErrNotConverged.
func (sys *System) ZeroDelayApprox() (*System, error) {
	if err := requireFiniteSystem("ZeroDelayApprox", sys); err != nil {
		return nil, err
	}
	out, err := sys.zeroDelayApprox()
	if out == nil {
		return nil, err
	}
	return out, err
}

// zeroDelayApprox is ZeroDelayApprox without validating its inputs; see
// absorbDelay.
func (sys *System) zeroDelayApprox() (*System, error) {
	return sys.zeroDelayModel(false)
}

func (sys *System) zeroDelayModel(polesOnly bool) (*System, error) {
	if err := requireSystem("ZeroDelayApprox", sys); err != nil {
		return nil, err
	}
	if sys.internalDelayCount() == 0 {
		return sys.Copy(), nil
	}

	l := sys.LFT
	if polesOnly {
		if allZeroDense(l.B2) || allZeroDense(l.C2) {
			if err := checkZeroDelayLoop("ZeroDelayApprox", l.D22); err != nil {
				return nil, err
			}
			return sys, nil
		}
		// A finite closed A can coexist with an overflowing D.
		l = &LFTDelay{Tau: l.Tau, B2: l.B2, C2: l.C2, D22: l.D22}
		sys = &System{A: sys.A, E: sys.E, Dt: sys.Dt, LFT: l}
	}
	N := len(l.Tau)
	loop := eyeDense(N)
	loop.Sub(loop, l.D22)
	var lu mat.LU
	lu.Factorize(loop)
	condition := lu.Cond()
	var inv mat.Dense
	var result *System
	var err error
	identity := eyeDense(N)
	const line = 0.25e-7
	bound := float64(N+5) * eps() * condition
	if nearSingularCondition(condition) || lu.SolveTo(&inv, false, identity) != nil {
		result, err = sys.recoverZeroDelay(loop, condition, nil, false)
	} else {
		// Also check K = I+D22 K. Lost paths in K are invisible downstream.
		if !allZeroDense(l.D22) {
			bound *= zeroDelayAmplification(&inv, identity, l.D22, &inv)
		}
		if unsafe := !(bound <= line); unsafe || zeroDelayProductRisk(&inv, l) {
			result, err = sys.recoverZeroDelay(loop, condition, &inv, unsafe)
		} else {
			n, m, p := sys.Dims()
			ed := mulDims(N, m, &inv, l.D21)
			d := addMulDims(p, m, sys.D, l.D12, ed)
			rightD := bound * zeroDelayAmplification(ed, nil, &inv, l.D21)
			risk := rightD * zeroDelayAmplification(d, sys.D, l.D12, ed)
			if n == 0 {
				result, err = newGain(d, sys.Dt)
			} else {
				ec := mulDims(N, n, &inv, l.C2)
				a := addMulDims(n, n, sys.A, l.B2, ec)
				b := addMulDims(n, m, sys.B, l.B2, ed)
				c := addMulDims(p, n, sys.C, l.D12, ec)
				result, err = newNoCopy(a, b, c, d, sys.Dt)
				rightC := bound * zeroDelayAmplification(ec, nil, &inv, l.C2)
				risk = max(risk, rightC*zeroDelayAmplification(a, sys.A, l.B2, ec),
					rightD*zeroDelayAmplification(b, sys.B, l.B2, ed),
					rightC*zeroDelayAmplification(c, sys.C, l.D12, ec))
			}
			if result != nil && !(risk <= line) {
				result, err = sys.recoverZeroDelay(loop, condition, &inv, true)
			}
		}
	}
	if result == nil {
		return nil, err
	}
	if e := finiteSystemMatrices("ZeroDelayApprox", result, ErrOverflow); e != nil {
		return nil, e
	}
	result.E = copyDescriptorE(sys.E)
	result.Delay = copyDelayOrNil(sys.Delay)
	if sys.InputDelay != nil {
		result.InputDelay = make([]float64, len(sys.InputDelay))
		copy(result.InputDelay, sys.InputDelay)
	}
	if sys.OutputDelay != nil {
		result.OutputDelay = make([]float64, len(sys.OutputDelay))
		copy(result.OutputDelay, sys.OutputDelay)
	}
	propagateNames(result, sys)
	return result, err
}

// Rounding I−D22 or its inverse can erase a term in x + left·right.
// Check both products and the final addition before accepting the closure.
func zeroDelayAmplification(y, x, left, right *mat.Dense) float64 {
	if y == nil || y.IsEmpty() || left == nil || right == nil || left.IsEmpty() || right.IsEmpty() {
		return 1
	}
	v, d, a, b := y.RawMatrix(), rawOrEmpty(x), left.RawMatrix(), right.RawMatrix()
	amp := 1.
	mag := make([]float64, v.Cols)
	for i := range v.Rows {
		clear(mag)
		if d.Rows != 0 {
			for j, z := range d.Data[i*d.Stride:][:d.Cols] {
				mag[j] = math.Abs(z)
			}
		}
		for k, q := range a.Data[i*a.Stride:][:a.Cols] {
			if q == 0 {
				continue
			}
			for j, w := range b.Data[k*b.Stride:][:b.Cols] {
				mag[j] += math.Abs(q * w)
			}
		}
		for j, z := range v.Data[i*v.Stride:][:v.Cols] {
			if mag[j] != 0 {
				amp = max(amp, mag[j]/math.Abs(z))
			}
		}
	}
	return amp
}

// Recover [A B; C D] + [B2; D12] (I−D22)⁻¹ [C2 D21] as a single
// gain. The diagonal shift and the final addition are part of the solve.
func (sys *System) recoverZeroDelay(loop *mat.Dense, condition float64, inv *mat.Dense, cancel bool) (*System, error) {
	n, m, p := sys.Dims()
	l := sys.LFT
	N := len(l.Tau)
	r, c := max(1, n+p), max(1, n+m)
	b, h, d := mat.NewDense(N, c, nil), mat.NewDense(r, N, nil), mat.NewDense(r, c, nil)
	setBlock(b, 0, 0, l.C2)
	setBlock(b, 0, n, l.D21)
	setBlock(h, 0, 0, l.B2)
	setBlock(h, n, 0, l.D12)
	setBlock(d, 0, 0, sys.A)
	setBlock(d, 0, n, sys.B)
	setBlock(d, n, 0, sys.C)
	setBlock(d, n, n, sys.D)

	core := &System{A: l.D22, B: b, C: h, D: d}
	if N > exactDetMaxOrder {
		if keep := structuralStates(core, true, true); len(keep) <= exactDetMaxOrder {
			if err := checkZeroDelayLoop("ZeroDelayApprox", l.D22); err != nil {
				return nil, err
			}
			N = len(keep)
			core.A, core.B, core.C = structuralSubsystem(core, keep)
		}
	}
	var g *mat.Dense
	var ok bool
	var warning error
	switch {
	case N == 0:
		g, ok = d, true
	case N <= exactDetMaxOrder:
		g, _, ok = exactDCGainAtNonsingular(nil, core.A, core.B, core.C, d, 1)
		if !ok {
			condition = math.Inf(1)
		}
	default:
		if !cancel {
			g, ok = core.dcGainBalancedCertified(1)
			if ok {
				break
			}
		}
		if (inv != nil && !allFiniteDense(inv)) || !allFiniteDense(b) || !allFiniteDense(h) || !allFiniteDense(d) {
			return nil, fmt.Errorf("zero delay approximation: %w", ErrOverflow)
		}
		strict, singular := exactZeroDelayGain(core)
		if singular {
			condition = math.Inf(1)
			break
		}
		if strict != nil {
			g, ok = strict, true
			break
		}
		if inv == nil {
			if err := checkZeroDelayLoop("ZeroDelayApprox", l.D22); err != nil {
				return nil, err
			}
			return nil, fmt.Errorf("zero delay approximation: unresolved feedback solve: %w", ErrNotConverged)
		}
		warning = fmt.Errorf("zero delay approximation: feedback precision unresolved: %w", ErrAccuracyUnverified)
		wideZeroDelayProduct(d, h, inv, b)
		g, ok = d, true
	}
	if !ok {
		return nil, fmt.Errorf("zero delay approximation: %w", newAlgebraicLoopError(loop, l.D22, condition))
	}
	if !allFiniteDense(g) {
		return nil, fmt.Errorf("zero delay approximation: %w", ErrOverflow)
	}
	out, err := newNoCopy(extractBlock(g, 0, 0, n, n), extractBlock(g, 0, n, n, m),
		extractBlock(g, n, 0, p, n), extractBlock(g, n, n, p, m), sys.Dt)
	if err != nil {
		return nil, err
	}
	return out, warning
}

// Each left or right factor is common to two of A, B, C and D. Include
// the intermediate product: its last bit can be visible after the next.
func zeroDelayProductRisk(inv *mat.Dense, l *LFTDelay) bool {
	lo, hi := foldExponents(inv)
	if zeroDelayInverseRisk(l.D22, lo, hi) {
		return true
	}
	rlo, rhi := foldExponents(l.C2, l.D21)
	if rlo == math.MaxInt {
		return false
	}
	sumBits := bits.Len(uint(len(l.Tau) - 1))
	low, high := lo+rlo, hi+rhi+2+sumBits
	if low < -1022 || high >= 1024 {
		return true
	}
	llo, lhi := foldExponents(l.B2, l.D12)
	return llo != math.MaxInt && (low+llo < -1022 || high+lhi+1+sumBits >= 1024)
}

// The exponent check on K B cannot see a zero in K rounded from a
// product of D22 and another inverse entry.
func zeroDelayInverseRisk(d22 *mat.Dense, lo, hi int) bool {
	if lo == math.MaxInt || hi > 1023 || lo < -1022 {
		return true
	}
	a, _ := foldExponents(d22)
	return a != math.MaxInt && a+lo < -1022
}

const zeroDelayExactEntries = 1 << 16

// The inverse itself may have lost a path. Solve for the driven columns
// directly and round only after including the feedthrough. Limit the
// rational workspace before the solver's arithmetic budget takes over.
func exactZeroDelayGain(core *System) (g *mat.Dense, singular bool) {
	n, m, p := core.Dims()
	if n == 0 || n+m > zeroDelayExactEntries/n || p > zeroDelayExactEntries/n {
		return nil, false
	}
	budget := newExactBudget()
	x, _, singular, ok := exactSolveAtSpend(core.A, core.B, 1, budget.spend)
	if !ok {
		return nil, singular
	}
	g = mat.NewDense(p, m, nil)
	dr, gr := core.D.RawMatrix(), g.RawMatrix()
	words := func(v *big.Rat) int64 { return int64(v.Num().BitLen()+v.Denom().BitLen())/64 + 1 }
	var h, term, sum big.Rat
	for i := range p {
		for j := range m {
			sum.SetFloat64(dr.Data[i*dr.Stride+j])
			for q, v := range core.C.RawRowView(i) {
				z := x[q*m+j].re
				if v == 0 || z.Sign() == 0 {
					continue
				}
				h.SetFloat64(v)
				if !budget.spend(ratSubCost(words(&h), words(z), words(&sum))) {
					return nil, false
				}
				sum.Add(&sum, term.Mul(&h, z))
			}
			gr.Data[i*gr.Stride+j], _ = sum.Float64()
		}
	}
	return g, false
}

// With a usable inverse K, accumulate D + H K B without rounding the
// intermediate vector. Triple products span 3·(1024+1074) bits, with
// room for two sums of up to maxInt terms.
func wideZeroDelayProduct(d, h, k, b *mat.Dense) {
	dr, br := d.RawMatrix(), b.RawMatrix()
	x := make([]big.Float, br.Rows)
	var left, right, term, sum big.Float
	const prec = 3*(1024+1074) + 128
	term.SetPrec(prec)
	sum.SetPrec(prec)
	for j := range dr.Cols {
		for i := range x {
			x[i].SetPrec(2*(1024+1074) + 64).SetInt64(0)
			for q, v := range k.RawRowView(i) {
				if r := br.Data[q*br.Stride+j]; v != 0 && r != 0 {
					term.Mul(left.SetFloat64(v), right.SetFloat64(r))
					x[i].Add(&x[i], &term)
				}
			}
		}
		for i := range dr.Rows {
			at := i*dr.Stride + j
			sum.SetFloat64(dr.Data[at])
			for q, v := range h.RawRowView(i) {
				if v != 0 && x[q].Sign() != 0 {
					term.Mul(left.SetFloat64(v), &x[q])
					sum.Add(&sum, &term)
				}
			}
			dr.Data[at], _ = sum.Float64()
		}
	}
}
