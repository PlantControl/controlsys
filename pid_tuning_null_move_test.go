package controlsys

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

// pidNullMoveOracle checks k on the raw coefficients: a stable closed loop,
// every 0 dB crossing at least floor from −1 and |S| <= 4.
func pidNullMoveOracle(t *testing.T, name string, num, den []float64, tau, dt float64, p *System, k PID2, wc, floor float64) {
	t.Helper()
	var L func(float64) complex128
	lo, hi := wc/1e4, wc*1e4
	switch {
	case dt > 0:
		L = func(w float64) complex128 {
			z := cmplx.Exp(complex(0, w*dt))
			c := complex(k.Kp, 0) + complex(k.Ki*dt, 0)/(z-1) + complex(k.Kd, 0)*(z-1)/(complex(k.Tf, 0)*(z-1)+complex(dt, 0))
			return c * pidPolyAt(num, z) / pidPolyAt(den, z)
		}
		hi = math.Pi / dt
		// (z−1)(Tf(z−1)+dt)·den + [Kp(z−1)(Tf(z−1)+dt) + Ki·dt(Tf(z−1)+dt) + Kd(z−1)²]·num.
		zm1, f := []float64{1, -1}, []float64{k.Tf, dt - k.Tf}
		cn := Poly(polyMulTest(zm1, f)).Scale(k.Kp).Add(Poly(f).Scale(k.Ki * dt)).Add(Poly(polyMulTest(zm1, zm1)).Scale(k.Kd))
		roots, err := Poly(polyMulTest(polyMulTest(zm1, f), den)).Add(Poly(polyMulTest(cn, num))).Roots()
		if err != nil {
			t.Fatal(err)
		}
		for _, q := range roots {
			if cmplx.Abs(q) >= 1 {
				t.Errorf("%s: %+v closed-loop root %v", name, k, q)
			}
		}
	case tau > 0:
		L = func(w float64) complex128 {
			s := complex(0, w)
			return pidPolyAt(num, s) / pidPolyAt(den, s) * cmplx.Exp(-s*complex(tau, 0)) * pidTuningFeedback(k, w)
		}
		pp, err := p.Pade(10)
		if err != nil {
			t.Fatal(err)
		}
		cs, err := mustPID(t, k.Kp, k.Ki, k.Kd, k.Tf, 0).System()
		if err != nil {
			t.Fatal(err)
		}
		l, err := Series(cs, pp)
		if err != nil {
			t.Fatal(err)
		}
		cl, err := Feedback(l, nil, -1)
		if err != nil {
			t.Fatal(err)
		}
		poles, err := cl.Poles()
		if err != nil {
			t.Fatal(err)
		}
		for _, q := range poles {
			if real(q) >= 0 {
				t.Errorf("%s: %+v closed-loop root %v", name, k, q)
			}
		}
	default:
		L = func(w float64) complex128 {
			s := complex(0, w)
			return pidPolyAt(num, s) / pidPolyAt(den, s) * pidTuningFeedback(k, w)
		}
		if re := pidClosedLoopMaxRe(num, den, k); re >= 0 {
			t.Errorf("%s: %+v closed-loop root at Re %g", name, k, re)
		}
	}
	if dt == 0 {
		if wind := pidWindingDeg(L, 1e-7*wc, 1e12*wc); math.Abs(wind-90) > 1 {
			t.Errorf("%s: %+v arg(1+L) changes by %g°, want 90° for a stable loop", name, k, wind)
		}
	}
	for _, m := range denseLoopMargins(L, lo, hi) {
		if math.Min(m, 360-m) < floor-1e-6 {
			t.Errorf("%s: %+v crossing %g° from −1, floor %g", name, k, math.Min(m, 360-m), floor)
		}
	}
	const n = 1000000
	peak := 0.
	for i := 0; i <= n; i++ {
		peak = math.Max(peak, 1/cmplx.Abs(1+L(lo*math.Pow(hi/lo, float64(i)/n))))
	}
	if peak > 4*(1+1e-4) {
		t.Errorf("%s: %+v max|S| %g", name, k, peak)
	}
}

// At the default crossover the PIDF coordinate search left |S| above 4, so
// the back-off lowered it to 1.73 rad/s; the re-solving polish finds a
// design within the bound there, as MATLAB keeps its default crossover
// when it can (TUEC2L). Oracles as above.
func TestTunePIDPolishKeepsDefaultCrossover(t *testing.T) {
	num, den, tau := []float64{-44.2286770948797}, []float64{1, 7.749038297474921, 14.735484830381466, 7.445267248583522}, 0.45705013361688546
	p := pidPlantDelayed(t, num, den, tau)
	r, err := TunePID(context.Background(), p, PidtunePIDF, PIDTuningOptions{PhaseMargin: 45})
	if err != nil {
		t.Fatal(err)
	}
	e := r.Evidence
	const wc = 2.4400555398549475
	if math.Abs(e.AchievedCrossover-wc) > 1e-6*wc || pidHasWarning(r, "lowered") {
		t.Errorf("crossover %g, want default %g; warnings %q", e.AchievedCrossover, wc, e.Warnings)
	}
	pidNullMoveOracle(t, "default crossover", num, den, tau, 0, p, *r.Controller, e.AchievedCrossover, 42)
}
