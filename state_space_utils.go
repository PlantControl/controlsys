package controlsys

import (
	"errors"
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// NewDescriptor returns the descriptor model E·dx/dt = A·x + B·u,
// y = C·x + D·u, as MATLAB dss(A, B, C, D, E, Ts). A nil E means E = I.
// Matrices are copied. A NaN or ±Inf entry in A, B, C, D or E returns
// ErrInvalidArgument naming the matrix and entry; MATLAB dss accepts
// non-finite data, and rejecting it is a deliberate departure (see Validate).
func NewDescriptor(A, B, C, D, E *mat.Dense, dt float64) (*System, error) {
	sys, err := newDescriptor(A, B, C, D, E, dt)
	if err == nil {
		err = systemMatricesFinite(sys, ErrInvalidArgument)
	}
	if err != nil {
		return nil, fmt.Errorf("NewDescriptor: %w", err)
	}
	return sys, nil
}

func newDescriptor(A, B, C, D, E *mat.Dense, dt float64) (*System, error) {
	sys, err := newCopy(A, B, C, D, dt)
	if err != nil {
		return nil, err
	}
	n, _, _ := sys.Dims()
	policy := descriptorPolicy{E: E}
	if err := policy.validate(n); err != nil {
		return nil, err
	}
	sys.E = copyDescriptorE(E)
	return sys, nil
}

func newDescriptorOwned(A, B, C, D, E *mat.Dense, dt float64) (*System, error) {
	sys, err := newNoCopy(A, B, C, D, dt)
	if err != nil {
		return nil, err
	}
	n, _, _ := sys.Dims()
	if err := (descriptorPolicy{E: E}).validate(n); err != nil {
		return nil, err
	}
	sys.E = E
	return sys, nil
}

// DescriptorE returns a copy of the descriptor matrix E, or the n×n identity
// for an explicit model, as MATLAB dssdata. A model with no states returns an
// empty matrix.
func (sys *System) DescriptorE() *mat.Dense {
	if sys.E != nil {
		return mat.DenseCopyOf(sys.E)
	}
	n, _, _ := sys.Dims()
	if n == 0 {
		return &mat.Dense{}
	}
	return eyeDense(n)
}

// ToExplicit returns the equivalent explicit model (E⁻¹A, E⁻¹B, C, D) of a
// descriptor model, or a copy of an explicit one. An E⁻¹B that overflows
// or underflows is balanced against C by the exact state scaling x̄ = 2ᵏ·x,
// when possible, giving
// (E⁻¹A, E⁻¹B·2ᵏ, C·2⁻ᵏ, D) with the same transfer function, as MATLAB
// ss(sys,'explicit') returns some equivalent explicit realization.
// An underflow retry applies the same scaling to B₂ and C₂. If a tiny
// right-hand side cannot be resolved or E⁻¹A underflows, the explicit
// model is returned with ErrAccuracyUnverified. A
// stored E below MATLAB's rank tolerance is folded in the balanced
// coordinates of Poles when Ê has full rank and Poles certifies n finite
// poles. The balanced solve rescales tiny inputs before restoring
// the original state coordinates. It returns ErrAccuracyUnverified if
// the input range or solve is unresolved, cond₁(Ê) ≥ 1e4, or a
// stored-pencil reduction certifies a polynomial part.
// Otherwise a numerically singular E returns ErrDescriptorSingular.
// An E⁻¹A, internal-delay E⁻¹B₂ or balanced
// model beyond float64 range returns ErrOverflow.
func (sys *System) ToExplicit() (*System, error) {
	out, _, err := sys.checkedExplicit()
	if errors.Is(err, ErrDescriptorSingular) {
		if bp := sys.recoveredPencil(); bp != nil {
			return bp.explicit(sys)
		}
	}
	return out, err
}

// storedExplicit keeps the stored E rank test for consumers whose
// singular-model or error contracts depend on it.
func (sys *System) storedExplicit() (*System, error) {
	if err := requireFiniteSystem("ToExplicit", sys); err != nil {
		return nil, err
	}
	out, _, err := sys.explicitForm("ToExplicit")
	return out, err
}

// explicitForm is the stored-coordinate fold of ToExplicit, also
// returning the exponent k of the state scaling x̄ = 2ᵏ·x of the result;
// k = 0 keeps the state coordinates. A
// model with a non-finite entry is folded unchecked.
func (sys *System) explicitForm(context string) (*System, int, error) {
	return sys.storedFold(context, false, nil)
}

// A checked fold can return an estimate with ErrAccuracyUnverified.
// Other consumers retain their previous fallback on an unresolved retry.
// restore holds any remaining row shifts to original state coordinates.
func (sys *System) storedFold(context string, checked bool, restore []int) (*System, int, error) {
	out, err := sys.foldExplicit(context)
	if err != nil {
		return nil, 0, err
	}
	if !sys.IsDescriptor() || finiteSystemMatrices(context, sys, ErrOverflow) != nil {
		return out, 0, nil
	}
	if err := finiteDense(context, "E⁻¹A", out.A, ErrOverflow); err != nil {
		return nil, 0, err
	}
	if out.LFT != nil && out.LFT.B2 != nil {
		if err := finiteDense(context, "E⁻¹B2", out.LFT.B2, ErrOverflow); err != nil {
			return nil, 0, err
		}
	}
	if finiteDense(context, "E⁻¹B", out.B, ErrOverflow) == nil {
		return out, 0, nil
	}
	out, k, err := balancedExplicitForm(sys, context)
	if err != nil || k >= 0 {
		return out, k, err
	}
	x, shift, ok := sys.retryOverflowInputs(out, k, restore)
	if x != nil && (ok || checked) {
		out.B = x
		if shift != k && !out.C.IsEmpty() {
			ldexpInPlace(out.C, k-shift)
		}
		k = shift
	}
	if checked && !ok {
		return out, k, fmt.Errorf("%s: input scaling lost precision: %w", context, ErrAccuracyUnverified)
	}
	return out, k, nil
}

// foldExplicit is the unbalanced fold (E⁻¹A, E⁻¹B, C, D) of ToExplicit.
func (sys *System) foldExplicit(context string) (*System, error) {
	if !sys.IsDescriptor() {
		cp := sys.Copy()
		cp.E = nil
		return cp, nil
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if eRankDeficient(sys.E, &lu) {
		return nil, fmt.Errorf("%s: %w", context, ErrDescriptorSingular)
	}

	result := sys.Copy()
	result.E = nil
	if err := fullRankSolve(&lu, result.A, sys.A); err != nil {
		return nil, fmt.Errorf("%s: %w", context, ErrDescriptorSingular)
	}
	if _, m, _ := sys.Dims(); m > 0 {
		if err := fullRankSolve(&lu, result.B, sys.B); err != nil {
			return nil, fmt.Errorf("%s: %w", context, ErrDescriptorSingular)
		}
	}
	if result.LFT != nil && result.LFT.B2 != nil {
		if err := fullRankSolve(&lu, result.LFT.B2, sys.LFT.B2); err != nil {
			return nil, fmt.Errorf("%s: %w", context, ErrDescriptorSingular)
		}
	}
	return result, nil
}

// eRankDeficient reports whether the square E, factorized in lu, is
// numerically singular by MATLAB's rank: σ_n ≤ n·eps(σ₁) (descriptorRank),
// the rule by which generalizedPoles counts infinite eigenvalues. The LU
// condition estimate only short-cuts: below 1/(10·n²·ε) E has full rank
// (σ_n > n·ε·σ₁, κ₁ ≥ κ₂/n, the estimate within 10), and an exact zero
// pivot or a non-finite E is deficient. A condition estimate at or above
// 1/ε does not by itself make E singular; MATLAB rank decides.
func eRankDeficient(E *mat.Dense, lu *mat.LU) bool {
	cond := lu.Cond()
	if math.IsNaN(cond) || math.IsInf(cond, 1) {
		return true
	}
	n, _ := E.Dims()
	if cond*10*float64(n*n)*eps() < 1 {
		return false
	}
	var svd mat.SVD
	if !svd.Factorize(E, mat.SVDNone) {
		return true
	}
	sv := svd.Values(nil)
	if !(sv[n-1] >= 0) || math.IsInf(sv[0], 1) {
		return true
	}
	r, _, _ := descriptorRank(sv, sv[0], n, true)
	return r < n
}

// fullRankSolve is lu.SolveTo for an E that eRankDeficient found full rank:
// a finite condition estimate above mat.ConditionTolerance is accepted, as
// MATLAB E\A only warns.
func fullRankSolve(lu *mat.LU, dst *mat.Dense, b mat.Matrix) error {
	err := lu.SolveTo(dst, false, b)
	if err == nil {
		return nil
	}
	var c mat.Condition
	if errors.As(err, &c) && !math.IsInf(float64(c), 1) && !math.IsNaN(float64(c)) {
		return nil
	}
	return err
}

// EliminateStates removes the states elim with Modred using method.
func (sys *System) EliminateStates(elim []int, method StateProjection) (*System, error) {
	return Modred(sys, elim, method)
}

// StateTransform applies the state transformation x̄ = T·x with SS2SS.
func (sys *System) StateTransform(T *mat.Dense) (*System, error) {
	return SS2SS(sys, T)
}

// FixedInputReduction holds the inputs in fixed at constant values and returns
// a model whose inputs are the remaining inputs, in order, followed by one
// offset input. Driving the offset input with 1 reproduces the original
// response; its channel is Σ fixed[j]·H(:,j). Descriptor E, internal delays,
// output delays and names carry over. Nonzero fixed inputs must share the same
// InputDelay and IODelay column, which the offset input inherits; otherwise
// ErrFixedInputDelayMismatch is returned. An empty fixed map returns a copy
// without an offset input.
func (sys *System) FixedInputReduction(fixed map[int]float64, offsetName string) (*System, error) {
	if err := requireFiniteSystem("FixedInputReduction", sys); err != nil {
		return nil, err
	}
	if len(fixed) == 0 {
		return sys.Copy(), nil
	}
	n, m, p := sys.Dims()
	fixedSeen := make([]bool, m)
	for idx, v := range fixed {
		if idx < 0 || idx >= m {
			return nil, fmt.Errorf("FixedInputReduction: input index %d out of range [0,%d): %w", idx, m, ErrInvalidArgument)
		}
		if !isFinite(v) {
			return nil, fmt.Errorf("FixedInputReduction: fixed[%d] is %g: %w", idx, v, ErrInvalidArgument)
		}
		fixedSeen[idx] = true
	}
	keep := make([]int, 0, m-len(fixed))
	ref := -1
	for j := range m {
		if !fixedSeen[j] {
			keep = append(keep, j)
			continue
		}
		if fixed[j] == 0 {
			continue
		}
		if ref < 0 {
			ref = j
		} else if !sameInputDelays(sys, ref, j) {
			return nil, fmt.Errorf("FixedInputReduction: inputs %d and %d: %w", ref, j, ErrFixedInputDelayMismatch)
		}
	}

	mNew := len(keep) + 1
	result, err := newNoCopy(denseCopy(sys.A), selectColumnsWithOffset(sys.B, n, keep, fixed), denseCopy(sys.C), selectColumnsWithOffset(sys.D, p, keep, fixed), sys.Dt)
	if err != nil {
		return nil, fmt.Errorf("FixedInputReduction: %w", err)
	}
	result.E = copyDescriptorE(sys.E)
	if sys.Delay != nil {
		result.Delay = mat.NewDense(p, mNew, nil)
		for i := range p {
			for c, j := range keep {
				result.Delay.Set(i, c, sys.Delay.At(i, j))
			}
			if ref >= 0 {
				result.Delay.Set(i, len(keep), sys.Delay.At(i, ref))
			}
		}
	}
	if sys.InputDelay != nil {
		result.InputDelay = selectDelaySlice(sys.InputDelay, keep)
		offsetDelay := 0.0
		if ref >= 0 {
			offsetDelay = sys.InputDelay[ref]
		}
		result.InputDelay = append(result.InputDelay, offsetDelay)
	}
	result.OutputDelay = copySliceOrNil(sys.OutputDelay)
	if sys.LFT != nil {
		N := len(sys.LFT.Tau)
		result.LFT = &LFTDelay{
			Tau: append([]float64(nil), sys.LFT.Tau...),
			B2:  denseCopy(sys.LFT.B2),
			C2:  denseCopy(sys.LFT.C2),
			D12: denseCopy(sys.LFT.D12),
			D21: selectColumnsWithOffset(sys.LFT.D21, N, keep, fixed),
			D22: denseCopy(sys.LFT.D22),
		}
	}
	if sys.InputName != nil || offsetName != "" {
		names := selectStringSlice(sys.InputName, keep)
		if names == nil {
			names = make([]string, len(keep), mNew)
		}
		result.InputName = append(names, offsetName)
	}
	result.OutputName = copyStringSlice(sys.OutputName)
	result.StateName = copyStringSlice(sys.StateName)
	return derivedOp("FixedInputReduction").model(result, nil)
}

func sameInputDelays(sys *System, a, b int) bool {
	if sys.InputDelay != nil && sys.InputDelay[a] != sys.InputDelay[b] {
		return false
	}
	if sys.Delay != nil {
		p, _ := sys.Delay.Dims()
		for i := range p {
			if sys.Delay.At(i, a) != sys.Delay.At(i, b) {
				return false
			}
		}
	}
	return true
}

// selectColumnsWithOffset returns [src(:,keep) Σ fixed[j]·src(:,j)].
func selectColumnsWithOffset(src *mat.Dense, rows int, keep []int, fixed map[int]float64) *mat.Dense {
	if src == nil {
		return nil
	}
	cols := len(keep) + 1
	if rows == 0 {
		return &mat.Dense{}
	}
	out := mat.NewDense(rows, cols, nil)
	outRaw := out.RawMatrix()
	srcRaw := src.RawMatrix()
	for c, j := range keep {
		for i := range rows {
			outRaw.Data[i*outRaw.Stride+c] = srcRaw.Data[i*srcRaw.Stride+j]
		}
	}
	_, m := src.Dims()
	for j := range m {
		v, ok := fixed[j]
		if !ok || v == 0 {
			continue
		}
		for i := range rows {
			outRaw.Data[i*outRaw.Stride+len(keep)] += srcRaw.Data[i*srcRaw.Stride+j] * v
		}
	}
	return out
}

// AugmentInternalDelayOutputs appends the internal-delay input signals
// z = C2·x + D21·u + D22·w to the outputs. Appended rows inherit InputDelay
// and carry no OutputDelay or IODelay.
func (sys *System) AugmentInternalDelayOutputs(prefix string) (*System, error) {
	if err := requireFiniteSystem("AugmentInternalDelayOutputs", sys); err != nil {
		return nil, err
	}
	if !sys.HasInternalDelay() {
		return sys.Copy(), nil
	}
	n, m, p := sys.Dims()
	N := len(sys.LFT.Tau)
	if n == 0 && m == 0 {
		return nil, fmt.Errorf("AugmentInternalDelayOutputs: static model without inputs cannot represent %d outputs: %w", p+N, ErrDimensionMismatch)
	}
	C := newDense(p+N, n)
	D := newDense(p+N, m)
	setBlock(C, 0, 0, sys.C)
	setBlock(D, 0, 0, sys.D)
	setBlock(C, p, 0, sys.LFT.C2)
	setBlock(D, p, 0, sys.LFT.D21)

	D12 := newDense(p+N, N)
	setBlock(D12, 0, 0, sys.LFT.D12)
	setBlock(D12, p, 0, sys.LFT.D22)

	result := sys.Copy()
	result.C = C
	result.D = D
	result.LFT.D12 = D12
	result.Delay = padZeroRows(sys.Delay, p+N)
	if sys.OutputDelay != nil {
		result.OutputDelay = make([]float64, p+N)
		copy(result.OutputDelay, sys.OutputDelay)
	}
	names := make([]string, p, p+N)
	copy(names, sys.OutputName)
	result.OutputName = append(names, autoLabel(prefix, N)...)
	return result, nil
}

func selectDelaySlice(values []float64, indices []int) []float64 {
	if values == nil {
		return nil
	}
	out := make([]float64, len(indices))
	for i, idx := range indices {
		out[i] = values[idx]
	}
	return out
}
