package controlsys

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

// pidGainsOneSign reports whether the nonzero gains of k share one sign.
func pidGainsOneSign(k PID2) bool {
	s := 0.
	for _, g := range []float64{k.Kp, k.Ki, k.Kd} {
		if g == 0 {
			continue
		}
		if s != 0 && math.Copysign(1, g) != s {
			return false
		}
		s = math.Copysign(1, g)
	}
	return true
}

// pidtuneResidueSign is the sign of the residue N(r)/D'(r) of num/den at
// its simple pole r nearest s = 0 (z = 1), evaluated at that point.
func pidtuneResidueSign(num, den Poly, dt float64) float64 {
	at := 0.
	if dt > 0 {
		at = 1
	}
	d := make(Poly, len(den)-1)
	for i := range d {
		d[i] = den[i] * float64(len(den)-1-i)
	}
	return math.Copysign(1, real(num.Eval(complex(at, 0)))/real(d.Eval(complex(at, 0))))
}

// 6KBA3T: on a plant stable but for an integrator, TunePID accepted gains of
// any sign, as pidTuningDCSign gives such a plant none, so PD on
// 8.2/(z−1) returned Kp 0.0344, Kd −0.0019 (Kp 0.0273, Kd −0.0036 at a 30°
// margin), where MATLAB pidtune and
// Pidtune give same-sign gains. Every gain now takes the sign of the
// integrator's residue. Oracle: that sign from the coefficients, exact
// Schur–Cohn or Routh stability, the reported margin at the reported
// crossover and |S| <= 4 over the band, the loop evaluated directly.
func TestTunePIDIntegratorResidueSign(t *testing.T) {
	skipSlowUnderRace(t)
	for _, c := range []struct {
		name     string
		num, den Poly
		dt, pm   float64
		fam      PidtuneType
	}{
		{"8.2/(z-1)", Poly{8.2}, Poly{1, -1}, .05, 0, PidtunePD},
		{"8.2/(z-1) pm30", Poly{8.2}, Poly{1, -1}, .05, 30, PidtunePD},
		{"-8.2/(z-1)", Poly{-8.2}, Poly{1, -1}, .05, 0, PidtunePD},
		{"8.2/(z-1) PDF", Poly{8.2}, Poly{1, -1}, .05, 0, PidtunePDF},
		{"68.7/(z-1) pm45", Poly{68.7}, Poly{1, -1}, .05, 45, PidtunePD},
		{"integrator lag", Poly{-0.17044565115204277}, Poly{1, 15.942187409886401, 8.53689970019146, 0}, 0, 0, PidtunePD},
		{"integrator lag PIDF", Poly{-0.17044565115204277}, Poly{1, 15.942187409886401, 8.53689970019146, 0}, 0, 30, PidtunePIDF},
		{"-2/(s(0.1s+1))", Poly{-2}, Poly{.1, 1, 0}, 0, 45, PidtunePD},
	} {
		p := pidtuneBackoffPlant(t, c.num, c.den, c.dt, 0)
		r, err := TunePID(context.Background(), p, c.fam, PIDTuningOptions{PhaseMargin: c.pm})
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		k := r.Controller
		want := pidtuneResidueSign(c.num, c.den, c.dt)
		for _, g := range []float64{k.Kp, k.Ki, k.Kd} {
			if g != 0 && math.Copysign(1, g) != want {
				t.Errorf("%s: %+v, want every gain of sign %g", c.name, *k, want)
				break
			}
		}
		pid := &PID{Kp: k.Kp, Ki: k.Ki, Kd: k.Kd, Tf: k.Tf, Dt: k.Dt, IFormula: k.IFormula, DFormula: k.DFormula}
		if c.dt > 0 && !pidtuneExactSchurStable(t, pid, c.num, c.den, c.dt) || c.dt == 0 && !pidtuneExactHurwitz(pid, c.num, c.den) {
			t.Errorf("%s: %+v unstable", c.name, *k)
		}
		L := pidtuneUndelayedLoop(k, c.num, c.den, c.dt)
		ev := r.Evidence
		l := L(ev.AchievedCrossover)
		if pm := 180 + cmplx.Phase(l)*180/math.Pi; math.Abs(cmplx.Abs(l)-1) > 1e-3 || pm < ev.AchievedPhaseMargin-.5 {
			t.Errorf("%s: |L(%.4g)| %.6g, margin %.4g, reported %.4g", c.name, ev.AchievedCrossover, cmplx.Abs(l), pm, ev.AchievedPhaseMargin)
		}
		if _, ms := pidtuneSignedMargins(L, ev.FrequencyBand[0], ev.FrequencyBand[1]); ms > pidTuningMaxSensitivity*1.01 {
			t.Errorf("%s: %+v |S| %.4g over band %v", c.name, *k, ms, ev.FrequencyBand)
		}
	}
}
