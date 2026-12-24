package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// TunePIDFRD on data of a stable plant (no unstable poles given) returned
// unstable loops whose characteristic polynomial has the same sign at both
// ends, so the DC test passed them: complex right-half-plane pairs and
// pairs of real unstable roots, continuous and discrete. The sampled
// Nyquist count rejects them; each case now errors or returns a stable
// loop. Oracles: companion roots (pidClosedLoopMaxRe), exact Schur–Cohn.
func TestTunePIDFRDNyquistRejectsUnstable(t *testing.T) {
	t.Parallel()
	skipSlowUnderRace(t)
	for i, c := range []struct {
		num, den []float64
		dt, top  float64
		n        int
		family   PidtuneType
		o        PIDTuningOptions
	}{
		{[]float64{-0.08453928824668518, 0.2574695851608255}, []float64{1, 3.55383559509827, 6.460274164969173}, 0, 1e3, 300, PidtunePD, PIDTuningOptions{PhaseMargin: 60}},
		{[]float64{-0.0656377000689616, -0.01066360857208608}, []float64{1, 10.283360851860468, 17.856421377229974}, 0, 1e3, 100, PidtunePD, PIDTuningOptions{PhaseMargin: 45}},
		{[]float64{4.3574105659571165, 0.9572857556693883}, []float64{1, 22.18446797058865, 51.17212458330976}, 0, 1e3, 600, PidtunePD, PIDTuningOptions{PhaseMargin: 30}},
		{[]float64{0.3355294200395295, 0.10987817852881804, -0.004844131095246884}, []float64{1, 7.862167723141873, 13.260352393551456, 0.7241889333781578}, 0, 1e3, 300, PidtunePID, PIDTuningOptions{}},
		{[]float64{11.96462207800562, -2.3659406182814235}, []float64{1, 1.7040182460022628, 0.09440729841430065}, 0, 1e3, 600, PidtunePID, PIDTuningOptions{}},
		{[]float64{0.21329576228258076, -0.022659778889879287}, []float64{1, 9.107333175618313, 0.5042560152064186}, 0, 1e3, 100, PidtunePID, PIDTuningOptions{}},
		{[]float64{1.169886169471443, -0.3351601299654014}, []float64{1, 8.583042549565267, 12.864155054613956}, 0, 1e3, 100, PidtunePDF, PIDTuningOptions{}},
		{[]float64{2}, []float64{1, -0.9}, 0.1, .99 * math.Pi / .1, 400, PidtunePD, PIDTuningOptions{}},
		{[]float64{0.3, 0.1}, []float64{1, -1.2, 0.5}, 0.1, .99 * math.Pi / .1, 400, PidtunePD, PIDTuningOptions{}},
		{[]float64{-0.4}, []float64{1, -1, 0.21}, 0.1, .99 * math.Pi / .1, 400, PidtunePDF, PIDTuningOptions{}},
		{[]float64{-0.2663672599168507}, []float64{1, 0.11429480673807586}, 1, .99 * math.Pi, 300, PidtunePD, PIDTuningOptions{PhaseMargin: 30}},
		{[]float64{-1.5922915627578975}, []float64{1, 0.48084657842224776, -0.229647666493918, -0.24499938323157466}, .1, .95 * math.Pi / .1, 100, PidtunePIDF, PIDTuningOptions{PhaseMargin: 60, IFormula: Trapezoidal, DFormula: ForwardEuler}},
		{[]float64{0.1414054834811695}, []float64{1, 0.339647109509878}, .1, .95 * math.Pi / .1, 300, PidtunePID, PIDTuningOptions{IFormula: BackwardEuler, DFormula: Trapezoidal}},
	} {
		name := fmt.Sprintf("case %d %s", i, c.family)
		frd := pidExactFRD(t, c.num, c.den, 1e-3, c.top, c.n)
		if c.dt > 0 {
			for k, w := range frd.Omega {
				z := cmplx.Exp(complex(0, w*c.dt))
				frd.Response[k][0][0] = pidPolyAt(c.num, z) / pidPolyAt(c.den, z)
			}
			frd.Dt = c.dt
		}
		r, err := pidTuneFRDKept(t, context.Background(), frd, c.family, c.o)
		if err != nil {
			if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		k := *r.Controller
		if c.dt > 0 {
			if !pidtuneExactSchur(&PID{IFormula: k.IFormula, DFormula: k.DFormula, Kp: k.Kp, Ki: k.Ki, Kd: k.Kd, Tf: k.Tf, Dt: k.Dt}, c.num, c.den, c.dt) {
				t.Errorf("%s: %+v unstable, reported margin %g", name, k, r.Evidence.AchievedPhaseMargin)
			}
		} else if re := pidClosedLoopMaxRe(c.num, c.den, k); re >= 0 {
			t.Errorf("%s: %+v closed-loop root at Re %g, reported margin %g", name, k, re, r.Evidence.AchievedPhaseMargin)
		}
	}
}
