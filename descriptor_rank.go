package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// recoveredPencil is the balanced pencil of Poles when its Ê has full rank.
func (sys *System) recoveredPencil() *balancedPencil {
	n, _, _ := sys.Dims()
	bp, ok := newBalancedPencil(sys.A, sys.E, n)
	if !ok || bp.lossy || !eFullRank(bp.e, n) {
		return nil
	}
	return bp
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

// explicit inverts E in the balanced coordinates and undoes the change of
// state x = Dr·x̂.
func (bp *balancedPencil) explicit(sys *System) (*System, error) {
	eq := sys.Copy()
	eq.A, eq.E = bp.a, bp.e
	if !scalePencilIO(eq, bp.lk, nil) {
		return nil, fmt.Errorf("ToExplicit: balanced input outside range: %w", ErrOverflow)
	}
	out, err := eq.explicitForm("ToExplicit")
	if err != nil {
		return nil, err
	}
	inv := make([]int, len(bp.rk))
	for i, k := range bp.rk {
		inv[i] = -k
	}
	if !scalePencilBlock(out.A, bp.rk, inv) || !scalePencilIO(out, bp.rk, nil) {
		return nil, fmt.Errorf("ToExplicit: original state coordinates outside range: %w", ErrOverflow)
	}
	if descriptorFoldInaccurate(bp.e) {
		return out, fmt.Errorf("ToExplicit: ill-conditioned balanced E: %w", ErrAccuracyUnverified)
	}
	return out, nil
}
