package controlsys

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// bitEqualDense reports a and b of equal shape and bits.
func bitEqualDense(a, b *mat.Dense) bool {
	ra, ca := a.Dims()
	rb, cb := b.Dims()
	if ra != rb || ca != cb {
		return false
	}
	for i := range ra {
		for j := range ca {
			if math.Float64bits(a.At(i, j)) != math.Float64bits(b.At(i, j)) {
				return false
			}
		}
	}
	return true
}

// TestSchurFailedIsNotConverged: ErrSchurFailed is an ErrNotConverged
// (ZOJBZX Q4) and stays matchable through wrapping.
func TestSchurFailedIsNotConverged(t *testing.T) {
	if !errors.Is(ErrSchurFailed, ErrNotConverged) {
		t.Error("ErrSchurFailed is not ErrNotConverged")
	}
	wrapped := fmt.Errorf("x: %w", ErrSchurFailed)
	if !errors.Is(wrapped, ErrSchurFailed) || !errors.Is(wrapped, ErrNotConverged) {
		t.Errorf("%v: lost ErrSchurFailed or ErrNotConverged", wrapped)
	}
	if errors.Is(ErrNotConverged, ErrSchurFailed) {
		t.Error("ErrNotConverged is ErrSchurFailed")
	}
}
