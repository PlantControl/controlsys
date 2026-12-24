package controlsys

import (
	"context"
	"errors"
	"math"
	"testing"
)

// The default crossover of an integrating plant follows its poles, so
// scaling the plant by k scales the gains by 1/k.
func TestPIDDefaultCrossoverIgnoresIntegratingPlantGain(t *testing.T) {
	for _, c := range []struct {
		name string
		den  []float64
		dt   float64
		want float64
	}{
		{"1/(s(s+1))", []float64{1, 1, 0}, 0, 0.5},
		{"1/(s(10s+1)(s+1))", []float64{10, 11, 1, 0}, 0, 0.05},
		{"1/((z-1)(z-0.9))", []float64{1, -1.9, 0.9}, 0.1, -math.Log(0.9) / 0.1 / 2},
	} {
		for _, fam := range []PidtuneType{PidtunePI, PidtunePIDF} {
			var kp, tuned float64
			for _, k := range []float64{1, 1e-6, -1e4} {
				p := pidtuneBackoffPlant(t, []float64{k}, c.den, c.dt, 0)
				wc, err := autoCrossover(p, 60)
				if err != nil || math.Abs(wc-c.want) > 1e-6*c.want {
					t.Fatalf("%s gain %g: crossover %g, %v; want %g", c.name, k, wc, err, c.want)
				}
				pid, err := Pidtune(p, fam, 0, nil)
				if err != nil {
					t.Fatalf("%s %s gain %g: %v", c.name, fam, k, err)
				}
				r, err := TunePID(context.Background(), p, fam, PIDTuningOptions{})
				if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
					t.Fatalf("TunePID %s %s gain %g: %v", c.name, fam, k, err)
				}
				if k == 1 {
					kp, tuned = pid.Kp, r.Controller.Kp
					continue
				}
				if math.Abs(pid.Kp*k-kp) > 1e-5*kp || math.Abs(r.Controller.Kp*k-tuned) > 0.02*tuned {
					t.Errorf("%s %s gain %g: scaled Kp %g and %g, want %g and %g", c.name, fam, k, pid.Kp*k, r.Controller.Kp*k, kp, tuned)
				}
			}
		}
	}
}

// Rounding puts this plant's integrator 8e-10 off z = 1, which became the
// slowest pole and gave a crossover of 4e-9 rad/s.
func TestPIDDefaultCrossoverRoundedIntegrator(t *testing.T) {
	den := []float64{1, -3.543097668504062, 4.667824341346893, -2.7054903248965316, 0.5807636520537}
	p := pidtuneBackoffPlant(t, []float64{29.847268102132716}, den, 0.1, 0)
	want := -math.Log(0.9612309) / 0.1 / 2
	if wc, err := autoCrossover(p, 60); err != nil || math.Abs(wc-want) > 1e-3*want {
		t.Errorf("crossover %g, %v; want %g", wc, err, want)
	}
	for _, fam := range []PidtuneType{PidtunePI, PidtunePD, PidtunePIDF} {
		pid, err := Pidtune(p, fam, 0, nil)
		if err != nil {
			t.Errorf("%s: %v", fam, err)
			continue
		}
		pidtuneCheckRobust(t, string(fam), pid, Poly{29.847268102132716}, Poly(den), 0.1, 4.5)
	}
}

// Without another pole or zero the gain crossover is the only scale.
func TestPIDDefaultCrossoverPureIntegrator(t *testing.T) {
	wc, err := autoCrossover(makePlant(t, []float64{3}, []float64{1, 0}), 60)
	if err != nil || math.Abs(wc-3) > 1e-9 {
		t.Fatalf("crossover %g, %v; want 3", wc, err)
	}
}

// https://www.mathworks.com/help/control/ref/dynamicsystem.pidtune.html:
// pidtune(1/(s+1)^3, 'PI') gives Kp 1.14, Ki 0.454 at 0.5205 rad/s.
func TestPidtuneDefaultNearMATLABExample(t *testing.T) {
	p := makePlant(t, []float64{1}, []float64{1, 3, 3, 1})
	wc, err := autoCrossover(p, 60)
	if err != nil || math.Abs(wc-0.5205) > 0.03*0.5205 {
		t.Errorf("crossover %g, %v; want 0.5205 within 3%%", wc, err)
	}
	pid, err := Pidtune(p, PidtunePI, 0, nil)
	if err != nil || math.Abs(pid.Kp-1.14) > 0.05*1.14 || math.Abs(pid.Ki-0.454) > 0.05*0.454 {
		t.Errorf("%+v, %v; want Kp 1.14, Ki 0.454 within 5%%", pid, err)
	}
}
