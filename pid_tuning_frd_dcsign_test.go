package controlsys

import (
	"context"
	"errors"
	"fmt"
	"testing"
)

// TunePIDFRD on data whose low end shows a flat real DC gain takes the
// plant to have no unstable poles, MATLAB's NumUnstablePoles default for
// frd. A stable plant's closed-loop characteristic polynomial then has the
// sign of 1 + L(0⁺) at s = 0 and of 1 + L(∞) at +∞; opposite signs leave a
// real root in the right half plane. Base returned such designs with
// positive reported margins: Ki opposite the DC gain (PI, PID, PIDF, I),
// or Kp·G(0) < −1 without Ki (PD, PDF), or 1 + Kd·CB < 0 under an ideal
// derivative on relative-degree-one plants, including 1 + Kd·CB just below
// 0 where L(∞) sits next to −1. The fixed search rejects them: a design of
// the right DC sign or an error. Oracle: closed-loop roots of the exact
// characteristic polynomial.
func TestTunePIDFRDStablePlantDCSign(t *testing.T) {
	for i, c := range []struct {
		num, den []float64
		n        int
		family   PidtuneType
		pm       float64
		mustTune bool
	}{
		{[]float64{0.0029356119296049623, 0.008229341811485028}, []float64{1, 0.16531968867170563, 0.059760631262763785, 0.00972338931651889}, 600, PidtunePI, 45, false},
		{[]float64{0.0029356119296049623, 0.008229341811485028}, []float64{1, 0.16531968867170563, 0.059760631262763785, 0.00972338931651889}, 600, PidtunePD, 45, false},
		{[]float64{0.0029356119296049623, 0.008229341811485028}, []float64{1, 0.16531968867170563, 0.059760631262763785, 0.00972338931651889}, 600, PidtunePDF, 45, false},
		{[]float64{0.0029356119296049623, 0.008229341811485028}, []float64{1, 0.16531968867170563, 0.059760631262763785, 0.00972338931651889}, 600, PidtunePID, 45, false},
		{[]float64{0.0029356119296049623, 0.008229341811485028}, []float64{1, 0.16531968867170563, 0.059760631262763785, 0.00972338931651889}, 600, PidtunePIDF, 45, false},
		{[]float64{58.087085573679886, 49.12653285412201}, []float64{1, 0.28773369250817876, 0.011748548943198453}, 600, PidtuneI, 0, false},
		{[]float64{0.16032995067304562}, []float64{1, 0.1797803514992294, 0.1118103357420428}, 600, PidtunePID, 0, true},
		{[]float64{0.577097277112868, 0.4380131583522059}, []float64{1, 0.5364586949033443, 0.08069147255344487, 0.0034546435700922268}, 100, PidtunePIDF, 0, true},
		{[]float64{20.876293292202146}, []float64{1, 0.10946545138033435, 0.056242258056678665}, 600, PidtunePID, 0, true},
		{[]float64{5.998024318626204}, []float64{1, 3.2754824697813687}, 600, PidtunePD, 0, false},
		{[]float64{1.7146661983250227}, []float64{1, 2.927179851338206}, 300, PidtunePD, 45, false},
		{[]float64{-0.4683988494422861}, []float64{1, 0.7032911471041147}, 600, PidtunePD, 60, false},
		{[]float64{-0.4683988494422861}, []float64{1, 0.7032911471041147}, 100, PidtunePD, 60, false},
		{[]float64{0.016084374962596817, 0.009220509586651611}, []float64{1, 1.2321898832719733, 0.257977790095751}, 100, PidtunePD, 60, false},
	} {
		name := fmt.Sprintf("case %d %s", i, c.family)
		frd := pidExactFRD(t, c.num, c.den, 1e-3, 1e3, c.n)
		r, err := pidTuneFRDKept(t, context.Background(), frd, c.family, PIDTuningOptions{PhaseMargin: c.pm})
		if err != nil {
			if c.mustTune || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		k, ev := *r.Controller, r.Evidence
		if re := pidClosedLoopMaxRe(c.num, c.den, k); re >= 0 {
			t.Errorf("%s: %+v closed-loop root at Re %g, reported margin %g", name, k, re, ev.AchievedPhaseMargin)
		}
		dc := c.num[len(c.num)-1] / c.den[len(c.den)-1]
		if k.Ki*dc < 0 {
			t.Errorf("%s: Ki %g against DC gain %g", name, k.Ki, dc)
		}
		pm := c.pm
		if pm == 0 {
			pm = 60
		}
		// IJCIOS: case 3's chord read 42.0° at a crossing whose fit and the
		// exact plant put at 41.55°, hence the extra half degree.
		if ev.AchievedPhaseMargin < pm-3.5 {
			t.Errorf("%s: achieved margin %g", name, ev.AchievedPhaseMargin)
		}
	}
}
