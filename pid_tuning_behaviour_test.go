package controlsys

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
)

// An integral term's pole cancels a plant zero at the integrator into a
// closed-loop pole on the stability boundary, whatever the gains.
func TestPIDZeroAtIntegratorRefusesIntegralAction(t *testing.T) {
	for _, plant := range []*System{
		makePlant(t, []float64{1, 0}, []float64{1, 3, 2}),
		makeDiscretePlant(t, []float64{.1, -.1}, []float64{1, -1.5, .56}, .1),
	} {
		for _, f := range []PidtuneType{PidtuneI, PidtunePI, PidtunePID, PidtunePIDF} {
			for _, wc := range []float64{0, 1} {
				_, err := TunePID(context.Background(), plant, f, PIDTuningOptions{CrossoverFrequency: wc})
				te, ok := errors.AsType[*PIDTuningError](err)
				if !ok || len(te.Evidence.Warnings) == 0 || !strings.Contains(te.Evidence.Warnings[0], "zero at the integrator") {
					t.Errorf("TunePID dt %g %s wc %g: %v", plant.Dt, f, wc, err)
				}
				if _, err := Pidtune(plant, f, wc, nil); !errors.Is(err, ErrPIDTuningTargetUnattainable) || !strings.Contains(err.Error(), "zero at the integrator") {
					t.Errorf("Pidtune dt %g %s wc %g: %v", plant.Dt, f, wc, err)
				}
			}
		}
	}
}

// A discrete ideal derivative with forward Euler is improper, so its
// controller could not be realized.
func TestTunePIDDiscreteIdealDerivativeIsCausal(t *testing.T) {
	plant := makeDiscretePlant(t, []float64{.005, .0045}, []float64{1, -1.8, .81}, .1)
	for _, f := range []PidtuneType{PidtunePD, PidtunePID} {
		r, err := TunePID(context.Background(), plant, f, PIDTuningOptions{})
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		k := r.Controller
		c, err := (&PID{Kp: k.Kp, Ki: k.Ki, Kd: k.Kd, Tf: k.Tf, Dt: k.Dt, IFormula: k.IFormula, DFormula: k.DFormula}).System()
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		loop, err := Feedback(plant, c, -1)
		if err != nil {
			t.Fatal(err)
		}
		if stable, err := loop.IsStable(); err != nil || !stable || k.Kd == 0 {
			t.Errorf("%s: %+v stable %v, %v", f, *k, stable, err)
		}
	}
}

// The derivative families reach their margin on a lightly damped plant at its
// default crossover's neighbourhood.
func TestTunePIDResonantPlantDerivativeDesigns(t *testing.T) {
	num, den := []float64{1}, []float64{1, .1, 1}
	for _, f := range []PidtuneType{PidtunePD, PidtunePDF} {
		r, err := TunePID(context.Background(), makePlant(t, num, den), f, PIDTuningOptions{})
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		if re := pidClosedLoopMaxRe(num, den, *r.Controller); re >= 0 {
			t.Errorf("%s: %+v root at Re %g", f, *r.Controller, re)
		}
		if s := pidExactSensitivityPeak(num, den, *r.Controller, 1e-4, 1e4); s > pidTuningMaxSensitivity*1.01 {
			t.Errorf("%s: %+v |S| %g", f, *r.Controller, s)
		}
	}
}

// Pidtune's first crossover on an integrating delayed plant can miss the
// margin; a lower one meets it.
func TestPidtuneIntegratingDelayedPlantBacksOff(t *testing.T) {
	for _, c := range []struct {
		num, den Poly
		delay    float64
	}{
		{Poly{1}, Poly{1, 1, 0}, .5},
		{Poly{1}, Poly{1, 0}, 1},
		{Poly{2}, Poly{1, 3, 2, 0}, 1},
	} {
		for _, f := range pidtuneAllTypes {
			if f == PidtuneI || f == PidtunePD || f == PidtunePID {
				continue
			}
			pid, err := Pidtune(pidtuneBackoffPlant(t, c.num, c.den, 0, c.delay), f, 0, nil)
			if err != nil {
				t.Errorf("%v/%v %s: %v", c.num, c.den, f, err)
				continue
			}
			l := pidtuneOracleLoop(pid, c.num, c.den, 0, c.delay)
			pms, ms := pidtuneSignedMargins(l, 1e-5, 1e4)
			for _, pm := range pms {
				if math.Abs(pm) < 58.4 {
					t.Errorf("%v/%v %s: %+v margin %.4g°", c.num, c.den, f, pid, pm)
				}
			}
			if len(pms) == 0 || ms > pidTuningMaxSensitivity*1.01 {
				t.Errorf("%v/%v %s: %+v margins %v |S| %.3g", c.num, c.den, f, pid, pms, ms)
			}
		}
	}
}

// A default crossover never leaves the plant's dynamics for the end of a
// band measured from a DC gain next to zero.
func TestDefaultCrossoverIgnoresBandFromVanishingDCGain(t *testing.T) {
	wc, err := autoCrossover(makePlant(t, []float64{.8296, 8.296e-11}, []float64{1, .999, .1257}), 60)
	if err != nil || wc > 10 {
		t.Fatalf("crossover %g, %v", wc, err)
	}
}

// The grid finds the two crossings of a resonance far narrower than its step.
func TestPIDLoopGridFindsNarrowCrossings(t *testing.T) {
	plant := makePlant(t, []float64{.02}, []float64{1, .001, 1})
	eval, err := newSISOEval(plant)
	if err != nil {
		t.Fatal(err)
	}
	got := newPIDPlantGrid(plant, plant, eval, .002).margins(&PID2{Ki: .1}).crossovers
	// |L|² = (.002/w)²/((1−w²)² + (.001w)²) is 1 at .002 and, about w = 1,
	// where 2|1−w| = √(.002² − .001²).
	d := math.Sqrt(3e-6) / 2
	want := []float64{.002, 1 - d, 1 + d}
	if len(got) != len(want) {
		t.Fatalf("crossings %v, want %v", got, want)
	}
	for k := range want {
		if math.Abs(got[k]-want[k]) > 1e-5 {
			t.Errorf("crossing %v, want %v", got[k], want[k])
		}
	}
}
