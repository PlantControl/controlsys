package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestPolesDetailStaticGainEmpty checks that a model with no states has an
// empty, non-nil pole set with a nil error (ZOJBZX step 4 ruling).
func TestPolesDetailStaticGainEmpty(t *testing.T) {
	for _, dt := range []float64{0, 0.1} {
		sys, err := NewGain(mat.NewDense(2, 3, []float64{1, -2, 0.5, 3, 0, -1}), dt)
		if err != nil {
			t.Fatal(err)
		}
		poles, err := sys.PolesDetail()
		if err != nil || poles == nil || len(poles) != 0 {
			t.Fatalf("dt=%g: PolesDetail = (%v, nil=%t), %v; want ([], nil)", dt, poles, poles == nil, err)
		}
	}
}
