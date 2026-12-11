package controlsys

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type pidGradedPlant struct {
	name       string
	n          int
	a, b, c, d []float64
}

func (g pidGradedPlant) system(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(g.n, g.n, g.a), mat.NewDense(g.n, 1, g.b), mat.NewDense(1, g.n, g.c), mat.NewDense(1, 1, g.d), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Graded similarity twins (diagonal power-of-two grading beyond 2⁴⁵⁹) of
// census plants (OLZ753): zero-refusal plants are nse-rot/190 gradR and
// lit/nse-rot/355 grad, refused on legacy eigenvalues as a plant zero at
// the integrator, though the exact numerator has N(0) ≠ 0; feedthrough,
// unstable-loop and axis-mode plants are nse-rot/908 grad, fz/10347 gradR
// and axis-kept/291-unobs gradR, where every legacy design failed;
// pidGradedNoDesign is nse-rot/59 gradR, refused the same way with no
// design on either realization.
var (
	pidGradedZeroRefusal3 = pidGradedPlant{"zero-refusal-order3", 3,
		[]float64{-0x1.369964b4632f6p+47, -0x1.963790527d6e5p+438, 0x1.1953e101940a2p-530, -0x1.963790527d6f1p-346, -0x1.09a2aa48abdacp+46, 0x1.6fef2c6ae51d8p-923, 0x1.1953e101940a5p+626, 0x1.6fef2c6ae51f5p+1017, -0x1.fda12397e9ce6p+48},
		[]float64{0x1.5f8a1aa22ba85p+96, 0x1.cbc2c1edc5db2p-297, -0x1.3e68dd5dc7f07p+675},
		[]float64{-0x1.285fa648b2a6bp-52, -0x1.e692bab734716p+337, 0x1.817e45aba8c93p-627},
		[]float64{0x1.745aa9f9a102cp+00}}
	pidGradedZeroRefusal2 = pidGradedPlant{"zero-refusal-order2", 2,
		[]float64{-0x1.6eaebfcdbb53ap+48, -0x1.e2e520f3d2a5fp+997, -0x1.e2e520f3d2a6ap-899, -0x1.3df822c249145p+51},
		[]float64{-0x1.72783fde44a73p+623, -0x1.e7e1e453052a5p-324},
		[]float64{-0x1.88f99b69f131dp-706, -0x1.bd230cd50fb82p+242},
		[]float64{-0x1.217dfadf43d5cp-134}}
	pidGradedFeedthrough3 = pidGradedPlant{"feedthrough-order3", 3,
		[]float64{-0x1.859229a40ca3p+50, -0x1.2e73798cb800dp-66, 0x1.c1e18d51e6c4fp-809, -0x1.2e73798cb800ep+166, -0x1.d5a0b02d39873p+49, 0x1.5d46260d52b23p-693, 0x1.c1e18d51e6c33p+905, 0x1.5d46260d52b1ap+789, -0x1.03c391b9fcdbep+47},
		[]float64{-0x1.5e016feb1c037p-447, -0x1.0fbbd6e3a869p-331, 0x1.9430c83257217p+408},
		[]float64{-0x1.ffdcaa4e171cbp+510, 0x1.3a01ccdb46b7ep+395, -0x1.05c79445c6f7ap-345},
		[]float64{-0x1.c4dc4e40de042p+15}}
	pidGradedUnstableLoop3 = pidGradedPlant{"unstable-loop-order3", 3,
		[]float64{0x1.d2d4bea988ea8p+08, 0x1.9362d428caf27p+76, -0x1.bac47df308048p+829, -0x1.6a19fb391e001p-59, -0x1.38da51f6ee34ap+09, 0x1.5771ad5bb4a9bp+762, 0x1.983a30f3693ecp-812, 0x1.609512abffb2cp-744, -0x1.8337be83e4d46p+09},
		[]float64{0x1.8e0d3cb958679p+267, 0x1.fe8da9b2c42fp+201, 0x1.5b438c5c2c756p-553},
		[]float64{-0x1.b24b3c260c1e9p-273, 0x1.6fbeec817cccfp-204, -0x1.4a13b9067fe62p+545},
		[]float64{0x1.1c686bcf4c03p-03}}
	pidGradedAxisMode3 = pidGradedPlant{"axis-mode-order3", 3,
		[]float64{-0x1.69a9dc24e829cp+01, 0x1.995b9bb3b13e2p+151, 0x1.6c8e8f9f6c27p+776, -0x1.917fbfa81f46bp-155, -0x1.e40de2f724e9ap-02, -0x1.6a99ce96b936p+622, 0x1.2ce0fbf9dc0abp-779, -0x1.ba0a10bddf4e5p-624, -0x1.84deff9129ce1p+00},
		[]float64{-0x1.12eb1945bd25ep+491, 0x1.ca55282bb1909p+342, 0x1.808f3661a0d27p-284},
		[]float64{-0x1.303578a7d5f13p-498, 0x1.b2cf0886ae921p-343, 0x1.7d8828683063cp+281},
		[]float64{0}}
)

var pidGradedNoDesign = pidGradedPlant{"no-design-order3", 3,
	[]float64{-0x1.87dca4e247bf4p+49, -0x1.20343436e5346p+882, -0x1.cb00ba16537efp+207, -0x1.20343436e533cp-784, -0x1.a7eeb9faccfbcp+48, -0x1.5195940fbc23ap-626, -0x1.cb00ba16537ebp-113, -0x1.5195940fbc26p+720, -0x1.0cd2e4ad8a506p+46},
	[]float64{0x1.5fc17e279d67p+364, 0x1.02b4fd4140c05p-469, 0x1.9c066b5ebfc31p+202},
	[]float64{-0x1.336e7f6beca1cp-318, -0x1.0115346f7450fp+519, -0x1.a3c8b29f37154p-154},
	[]float64{0x1.a44da4cc6cb7dp+00}}

// Where neither realization has a design, Pidtune does not keep the
// stored attempt's refusal for a zero at the integrator the plant lacks:
// its error is the balanced attempt's.
func TestPidtuneBalancedRealizationNoFalseIntegratorZero(t *testing.T) {
	sys := pidGradedNoDesign.system(t)
	_, err := Pidtune(sys, PidtunePI, 0, nil)
	if err == nil {
		t.Fatal("Pidtune: design found, want the balanced attempt's error")
	}
	if errors.As(err, new(pidtuneIntegratorZeroError)) || strings.Contains(err.Error(), "zero at the integrator") {
		t.Fatalf("Pidtune: %v, want the balanced attempt's error", err)
	}
}

func pidRequireExactlyStable(t *testing.T, plant *System, kp, ki float64) {
	t.Helper()
	cs, err := (&PID{Kp: kp, Ki: ki}).explicitSystem()
	if err != nil {
		t.Fatal(err)
	}
	stable, ok := pidTuningExactStable(plant, cs)
	if !ok || !stable {
		t.Fatalf("Kp=%v Ki=%v: exact closed loop stable=%v (in scope %v), want stable", kp, ki, stable, ok)
	}
}

// Pidtune designs PI on the balanced realization when the stored one,
// whose entries xGEEV flushes, gives no design; the design is exactly
// stable for the stored plant.
func TestPidtuneBalancedRealizationGradedPlant(t *testing.T) {
	for _, g := range []pidGradedPlant{pidGradedZeroRefusal3, pidGradedZeroRefusal2, pidGradedUnstableLoop3, pidGradedAxisMode3} {
		t.Run(g.name, func(t *testing.T) {
			sys := g.system(t)
			pid, err := Pidtune(sys, PidtunePI, 0, nil)
			if err != nil {
				t.Fatalf("Pidtune: %v", err)
			}
			pidRequireExactlyStable(t, sys, pid.Kp, pid.Ki)
		})
	}
}

func TestTunePIDBalancedRealizationGradedPlant(t *testing.T) {
	for _, g := range []pidGradedPlant{pidGradedFeedthrough3, pidGradedUnstableLoop3, pidGradedAxisMode3} {
		t.Run(g.name, func(t *testing.T) {
			sys := g.system(t)
			res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{})
			if err != nil {
				t.Fatalf("TunePID: %v", err)
			}
			pidRequireExactlyStable(t, sys, res.Controller.Kp, res.Controller.Ki)
			if pm := res.Evidence.AchievedPhaseMargin; math.Abs(pm-60) > 3.5 {
				t.Fatalf("phase margin %v, want 60±3.5", pm)
			}
		})
	}
}

// The balanced attempt spends only what the stored one left of
// MaxEvaluations, and reports both attempts' evaluations.
func TestTunePIDBalancedRealizationBudget(t *testing.T) {
	sys := pidGradedFeedthrough3.system(t)
	_, err := tunePIDSystem(context.Background(), sys, PidtunePI, PIDTuningOptions{})
	te, ok := errors.AsType[*PIDTuningError](err)
	if !ok {
		t.Fatalf("stored attempt: %v, want a failed search", err)
	}
	first := te.Evidence.Evaluations
	full, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if full.Evidence.Evaluations <= first {
		t.Fatalf("%d evaluations, want the stored attempt's %d and more", full.Evidence.Evaluations, first)
	}
	if _, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{MaxEvaluations: first}); !errors.As(err, new(*PIDTuningError)) {
		t.Fatalf("budget %d spent by the stored attempt: %v, want its failed search", first, err)
	}
	short := (first + full.Evidence.Evaluations) / 2
	if res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{MaxEvaluations: short}); err == nil && res.Evidence.Evaluations > short {
		t.Fatalf("budget %d: %d evaluations", short, res.Evidence.Evaluations)
	}
	res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{MaxEvaluations: full.Evidence.Evaluations})
	if err != nil || res.Evidence.Evaluations != full.Evidence.Evaluations {
		t.Fatalf("budget %d: %v, want the full design", full.Evidence.Evaluations, err)
	}
}
