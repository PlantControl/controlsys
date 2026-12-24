package controlsys

import (
	"math"
	"slices"
	"testing"
)

// TestTransferFunctionDescriptorFoldMatchesExplicit pins, per the SFF7CU
// ruling, that the E⁻¹ fold of a well-conditioned E is not gated: its TF
// is bit-identical to ToExplicit().TransferFunction, error included.
func TestTransferFunctionDescriptorFoldMatchesExplicit(t *testing.T) {
	cases := zpkDescriptorCases(t)
	for _, name := range []string{"nonsingular E", "discrete two by two"} {
		t.Run(name, func(t *testing.T) {
			sys := cases[name]
			if _, route, _ := sys.transferRationalRoute(nil); route != tfRouteFold {
				t.Fatalf("route %d, want the E⁻¹ fold", route)
			}
			got, err := sys.TransferFunction(nil)
			ex, xerr := sys.ToExplicit()
			if xerr != nil {
				t.Fatal(xerr)
			}
			want, werr := ex.TransferFunction(nil)
			if err != werr && (err == nil || werr == nil || err.Error() != werr.Error()) {
				t.Fatalf("err %v, explicit err %v", err, werr)
			}
			if got.MinimalOrder != want.MinimalOrder || !slices.Equal(got.RowDegrees, want.RowDegrees) {
				t.Errorf("order %d %v, explicit %d %v", got.MinimalOrder, got.RowDegrees, want.MinimalOrder, want.RowDegrees)
			}
			bits := func(x []float64) []uint64 {
				out := make([]uint64, len(x))
				for i, v := range x {
					out[i] = math.Float64bits(v)
				}
				return out
			}
			for i := range want.TF.Den {
				if !slices.Equal(bits(got.TF.Den[i]), bits(want.TF.Den[i])) {
					t.Errorf("row %d den %v, explicit %v", i, got.TF.Den[i], want.TF.Den[i])
				}
				for j := range want.TF.Num[i] {
					if !slices.Equal(bits(got.TF.Num[i][j]), bits(want.TF.Num[i][j])) {
						t.Errorf("(%d, %d) num %v, explicit %v", i, j, got.TF.Num[i][j], want.TF.Num[i][j])
					}
				}
			}
		})
	}
}
