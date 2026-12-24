package controlsys

import (
	"errors"
	"testing"
)

// LHSHE7: double integrator with a 2-sample input delay, whose absorbed
// I loop has order 11.
func lhshe7Plant(t *testing.T) (p *System, num, den Poly) {
	t.Helper()
	num = Poly{-7.936740333052962e-05, -3.4050281418075133e-06}
	den = Poly{1, -6.3637121030117, 17.308167433139545, -26.077259170711883, 23.501906414802853, -12.668252277306863, 3.781355001756451, -0.4823028457659459, 9.754709754416954e-05}
	p, _ = negatedPlant(t, num, den, 0.1)
	if err := p.SetInputDelay([]float64{2}); err != nil {
		t.Fatal(err)
	}
	return p, num, den.Mul(Poly{1, 0, 0})
}

// Every Pidtune design on the TAUEF7, 5BV36Q and LHSHE7 plants must be
// stable by the exact test or fail with ErrPIDTuningTargetUnattainable.
func TestPidtuneBadlyScaledLoopsStable(t *testing.T) {
	skipSlowUnderRace(t)
	for _, c := range []struct {
		num, den Poly
	}{
		{Poly{0.3027244474952484, 2.0990193390429395e-12}, Poly{1, 0.6645618433030911, -0.4408574211719467}},
		{Poly{0.26164438226170905, -4.191600328850453e-09}, Poly{1, -2.200740191646332, -12.33524019209764}},
	} {
		p, _ := negatedPlant(t, c.num, c.den, 0)
		for _, f := range pidtuneAllTypes {
			pid, err := Pidtune(p, f, 0, nil)
			if err != nil {
				if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
					t.Errorf("%v %s: %v", c.num, f, err)
				}
				continue
			}
			if pid.Kd != 0 && pid.Tf == 0 {
				continue
			}
			if !pidtuneExactHurwitz(pid, c.num, c.den) {
				t.Errorf("%v %s: %+v unstable", c.num, f, pid)
			}
		}
	}
	p, num, den := lhshe7Plant(t)
	pidtuneCheckDesigns(t, "LHSHE7", p, num, den, 0.1, nil)
}
