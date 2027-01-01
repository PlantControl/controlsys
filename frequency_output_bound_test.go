package controlsys

import "testing"

// TestFreqResponseResolvesTransmissionAlongChain checks the response from one
// end of a chain to the other, tens of orders of magnitude below the largest
// state: every entry agrees with the double-double response, and the output
// bound settles each point without it.
func TestFreqResponseResolvesTransmissionAlongChain(t *testing.T) {
	sys := mechanicalChain(t, 60)
	omega := []float64{0.01, 0.3, 2, 9, 40, 100}
	got, err := sys.FreqResponse(omega)
	if err != nil {
		t.Fatal(err)
	}
	n, m, p := sys.Dims()
	smallest := 1.0
	for k, w := range omega {
		pt := newFrequencyEvaluator(sys).pointAt(w)
		want, dst := make([]complex128, p*m), make([]complex128, p*m)
		if !newBalancedDense(sys, n, m, p).ddLoopResponseInto(pt, nil, want) {
			t.Fatalf("w=%g: no double-double response", w)
		}
		bd := newBalancedDense(sys, n, m, p)
		if err := bd.evalInto(pt, dst); err != nil {
			t.Fatal(err)
		}
		if !bd.outputsVerified() {
			t.Errorf("w=%g: output bound not met", w)
		}
		for i, g := range want {
			smallest = min(smallest, cabs(g))
			if d := cabs(got.Data[k*p*m+i] - g); !(d <= 1e-13*cabs(g)) {
				t.Errorf("w=%g entry %d: %v, want %v", w, i, got.Data[k*p*m+i], g)
			}
		}
	}
	if !(smallest < 1e-40) {
		t.Errorf("smallest entry %g does not exercise the output bound", smallest)
	}
}
