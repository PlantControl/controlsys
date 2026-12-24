package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestTransferFunctionExplicitCancellationWithinTerms: an explicit model's
// TransferFunction carries the within-terms claim (SL352H, user decision
// 2026-11-18). The frozen model is the E⁻¹ fold of seed 285 of
// TestTransferFunctionBadlyScaledDiagonalEStaysExact: non-symmetric A whose
// rows span 1e-6..1e6, so ss→tf cancels the denominator's constant term
// and the TF misses the response at s = 0, 14.8× the threshold (native;
// outside terms on amd64 too). Base returned it with nil.
func TestTransferFunctionExplicitCancellationWithinTerms(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{
		-7.472570419886221e-06, -2.5120243622092264e-05, 7.776134302314323e-07, 1.985004331953552e-05, -1.0276012766240834e-06,
		-125528.72889165336, 159062.10470396187, -299740.2606060617, 732465.3398114349, 685424.0547904168,
		-127.32591393690979, -480.9638937213267, 81.22465415066287, 67.63285753662917, -25.545905992744082,
		117103.04648839892, 79749.08357126318, -243594.41163781934, -273564.0124348875, 66833.21418662943,
		4.5626435696844315e-06, -2.3789163631239594e-06, -1.3593548446328564e-05, 9.223816441570032e-06, -2.3915459200050344e-06,
	})
	b := mat.NewDense(5, 1, []float64{9.511475589194495e-06, 138001.51443244994, -203.81706947021453, 25951.895832354356, 4.5677644526548e-06})
	c := mat.NewDense(1, 5, []float64{0.0671248149814644, -0.6716142757302118, -0.9809532112109067, 1.0250700671402675, -0.025529644112833094})
	d := mat.NewDense(1, 1, []float64{2.639551755251195})
	sys, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.TransferFunction(nil)
	requireTFWithinTermsOrUnverified(t, sys, res, err)
}
