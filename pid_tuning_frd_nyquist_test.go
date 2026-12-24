package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// pidRandomStableTest returns a random stable plant num/den of order 1..3
// with poles (continuous: in the left half plane with magnitudes in
// [mLo, mHi]; discrete: inside |z| < 0.95) and zeros of either side.
func pidRandomStableTest(rng *rand.Rand, discrete bool, mLo, mHi float64) (num, den []float64) {
	root := func(stable bool) []float64 {
		if discrete {
			r := .95 * rng.Float64()
			if !stable {
				r = 2 * rng.Float64()
			}
			if rng.IntN(2) == 0 {
				return []float64{1, -r * math.Cos(math.Pi*rng.Float64())}
			}
			th := math.Pi * rng.Float64()
			return []float64{1, -2 * r * math.Cos(th), r * r}
		}
		m := math.Exp(math.Log(mLo) + rng.Float64()*math.Log(mHi/mLo))
		sign := 1.
		if !stable && rng.IntN(2) == 0 {
			sign = -1
		}
		if rng.IntN(2) == 0 {
			return []float64{1, sign * m}
		}
		z := .1 + .9*rng.Float64()
		return []float64{1, sign * 2 * z * m, m * m}
	}
	den = []float64{1}
	for len(den) < 2+rng.IntN(3) {
		den = polyMulTest(den, root(true))
	}
	num = []float64{math.Exp(4 * (rng.Float64() - .5))}
	if rng.IntN(2) == 0 {
		num[0] = -num[0]
	}
	if len(den) > 2 && rng.IntN(2) == 0 {
		num = polyMulTest(num, root(false)[:2])
	}
	return num, den
}

// pidRandomControllerTest returns a random PID2 of random gain signs and
// scales, filtered and discrete formulas as a tuning candidate may have
// them: a discrete forward-Euler filter pole stays inside the unit circle.
// An unfiltered trapezoidal derivative, whose pole is z = −1, is kept.
func pidRandomControllerTest(rng *rand.Rand, dt float64) PID2 {
	gain := func() float64 {
		if rng.IntN(3) == 0 {
			return 0
		}
		g := math.Exp(6 * (rng.Float64() - .5))
		if rng.IntN(2) == 0 {
			g = -g
		}
		return g
	}
	c := PID2{Kp: gain(), Ki: gain(), Kd: gain(), B: 1, C: 1, Dt: dt}
	if c.Kd != 0 && rng.IntN(2) == 0 {
		c.Tf = math.Exp(4 * (rng.Float64() - .5))
	}
	if dt > 0 {
		c.IFormula, c.DFormula = PIDFormula(rng.IntN(3)), PIDFormula(rng.IntN(3))
		if c.Kd != 0 && (c.DFormula == ForwardEuler || c.DFormula == Trapezoidal && (c.Tf != 0 || rng.IntN(2) == 0)) {
			c.Tf = math.Max(c.Tf, .51*dt+rng.Float64()*dt)
		}
	}
	return c
}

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

// Data that stop at 0.3π/Dt leave this PI loop at |L| ≈ 1.005 and falling
// at the top sample. Taking the loop to roll off there keeps base's stable
// design (|S| about 2.9); treating the end as unknown rejected it. Its
// loop also crosses 0 dB at 7.33 rad/s with L within 3° of +1, a margin
// of −178° wrapped, which the step's fits read and the chord, 10° off,
// put at 172°; every crossing stays at least 42° from −1.
// Oracles: exact Schur–Cohn and a dense margin sweep of the exact plant.
func TestTunePIDFRDNyquistKeepsFallingTop(t *testing.T) {
	num, den := []float64{0.9023903264994049}, []float64{1, -0.8012602517942834, 0.42575814095814646, 0.03842946865883065, 0.0055779329529266905}
	dt := .1
	frd := pidExactFRD(t, num, den, 1e-3, .3*math.Pi/dt, 100)
	for k, w := range frd.Omega {
		z := cmplx.Exp(complex(0, w*dt))
		frd.Response[k][0][0] = pidPolyAt(num, z) / pidPolyAt(den, z)
	}
	frd.Dt = dt
	r, err := pidTuneFRDKept(t, context.Background(), frd, PidtunePI, PIDTuningOptions{PhaseMargin: 45})
	if err != nil {
		t.Fatal(err)
	}
	k := *r.Controller
	if !pidtuneExactSchur(&PID{IFormula: k.IFormula, DFormula: k.DFormula, Kp: k.Kp, Ki: k.Ki, Kd: k.Kd, Tf: k.Tf, Dt: k.Dt}, num, den, dt) {
		t.Errorf("%+v unstable", k)
	}
	if m := r.Evidence.PhaseMargins[0]; m < 42-1e-6 {
		t.Errorf("margin %g at wc", m)
	}
	least, n, prev := 180., 0, 0.
	for i := 0; i <= 200000; i++ {
		w := 1e-3 * math.Pow(.3*math.Pi/dt/1e-3, float64(i)/200000)
		z := cmplx.Exp(complex(0, w*dt))
		l := pidPolyAt(num, z) / pidPolyAt(den, z) * pidTuningFeedback(k, w)
		if e := cmplx.Abs(l) - 1; i > 0 && e*prev < 0 {
			least, n = math.Min(least, 180-math.Abs(cmplx.Phase(l))*180/math.Pi), n+1
		}
		prev = cmplx.Abs(l) - 1
	}
	if n < 2 || least < 42 {
		t.Errorf("dense margin %g over %d crossings", least, n)
	}
	for i, m := range r.Evidence.PhaseMargins {
		if math.Abs(m) < 42-1e-6 {
			t.Errorf("margin %g at %g", m, r.Evidence.GainCrossovers[i])
		}
	}
}
