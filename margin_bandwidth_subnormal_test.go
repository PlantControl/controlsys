package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestBandwidthSubnormalInternalDelay(t *testing.T) {
	const s = 0x1p-1038
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	for _, input := range []bool{false, true} {
		b, c, b2, c2, d12, d21 := 1., 0., 0., 1., float64(s), 0.
		if input {
			b, c, b2, c2, d12, d21 = c, b, c2, b2, d21, d12
		}
		sys, err := New(scalar(-1), scalar(b), scalar(c), scalar(0), 0)
		if err != nil {
			t.Fatal(err)
		}
		err = sys.SetInternalDelay([]float64{0.125}, scalar(b2), scalar(c2), scalar(d12), scalar(d21), scalar(0))
		if err != nil {
			t.Fatal(err)
		}
		// Delaying either port changes phase only.
		w, err := Bandwidth(sys, 0)
		want := math.Sqrt(math.Pow(10, .3) - 1)
		if err != nil || !(math.Abs(w/want-1) < 1e-8) {
			t.Errorf("input=%v: bandwidth %g, %v, want %g", input, w, err, want)
		}
		if sys.LFT.D12.At(0, 0) != d12 || sys.LFT.D21.At(0, 0) != d21 {
			t.Fatal("Bandwidth changed the delay channels")
		}
	}
}
