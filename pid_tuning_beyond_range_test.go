package controlsys

import (
	"context"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TunePID's integrating-plant crossover reads the legacy poles too: from
// balance-first ones this graded twin of axis-kept/58-unobs (an integrator
// kept beside slow modes) was tuned at the wrong crossover, missed 60°±3°
// and reported a PM floor the unscaled twin meets at 63° (IHNWBO).
func TestTunePIDBeyondRangeIntegratingCrossover(t *testing.T) {
	sys, err := New(
		mat.NewDense(5, 5, []float64{-0x1.3625559da0b9fp+01, -0x1.72039c20b7935p-398, 0x1.89a2662839fb5p+426, 0x1.876c7697ae9f9p+579, 0x1.b94e7fab155bfp-415, 0x1.6a59526aacf08p+394, -0x1.0be82e92c9b03p+01, 0x1.b5e639bd78bdp+824, -0x1.f3e789817de68p+977, 0x1.596e0d63236eep-19, -0x1.35741b3aac90ep-430, 0x1.73011ea17f1dbp-826, -0x1.74f85fd017986p+00, 0x1.62b0e4de33181p+151, -0x1.494be8829f467p-844, 0x1.aa22ee12aedf8p-586, -0x1.20ba3f7ce90a4p-980, 0x1.c505ba30800ffp-156, -0x1.3d334db710c19p+01, 0x1.ba8b14b72ce3ep-999, 0x1.4078c8b5e554bp+413, 0x1.80f47e400b003p+17, -0x1.86a56d5119bacp+841, 0x1.2a707aad95b01p+996, -0x1.110a93cafcac2p-01}),
		mat.NewDense(5, 1, []float64{-0x1.61a313501934ep+102, 0x1.78412c1b74d32p+501, -0x1.f820037b97f91p-325, 0x1.b25d9c772e5fep-477, -0x1.fa6e773c9e12cp+518}),
		mat.NewDense(1, 5, []float64{0x1.a147b87670e6fp-188, -0x1.6d0218575b89p-587, -0x1.06a9d7ef0f07dp+243, 0x1.7c436cdf7162cp+395, 0x1.5d9e081da8d85p-600}),
		mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{})
	if err != nil {
		t.Fatalf("TunePID: %v", err)
	}
	if pm := res.Evidence.AchievedPhaseMargin; pm < 57 || pm > 63.5 {
		t.Fatalf("TunePID phase margin %v, want 60°±3° as the unscaled twin's 63°", pm)
	}
}
