package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

// A graded model's horizon covers its slowest pole as Poles gives it.
func TestStepGradedHorizonCoversSlowestPole(t *testing.T) {
	sys := reduceGradedAxisPairSystem(t)
	p, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	want := 0.0
	for _, z := range p {
		want = math.Max(want, autoHorizonTimeConstants/cmplx.Abs(z))
	}
	got, _, _, err := autoTimeScales(sys)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-want) > 1e-6*want {
		t.Errorf("autoTimeScales horizon = %g, want %g", got, want)
	}
}
