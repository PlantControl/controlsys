package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func unitFeedback(t *testing.T, sys *System) *System {
	t.Helper()
	one, err := NewGain(mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	cl, err := Feedback(sys, one, -1)
	if err != nil {
		t.Fatal(err)
	}
	return cl
}

// A stiff companion loop whose given ‖A‖₂ put the H∞ tail past the delay
// grid budget although the closed loop is stable. Oracles: RHP roots of χ by
// the argument principle, dense sweep of |L/(1+L)|.
func TestHinfNormDelayStiffCompanionLoop(t *testing.T) {
	q := quasiLoop{
		num: polyScale([]float64{4.35518229454678e+06, 7.216831436462314e+06}, 0.05),
		den: []float64{1, 155.944003732878, 9955.032050307716, 303390.20384392294, 3.7420871694087246e+06},
		tau: 0.1821465736750913, box: 400,
	}
	if roots := oracleRHPRoots(t, q.chi, q.box, q.den, q.num); roots != 0 {
		t.Fatalf("oracle RHP roots %d, want 0", roots)
	}
	cl := unitFeedback(t, q.system(t))
	got, _, err := HinfNorm(cl)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := oraclePeakShifted(q.L, 2000, -1)
	if math.Abs(got-want) > 1e-7*want {
		t.Errorf("HinfNorm %.12g, oracle %.12g", got, want)
	}
}
