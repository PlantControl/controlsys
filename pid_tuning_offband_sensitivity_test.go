package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"strings"
	"testing"
)

// pidOffbandLoop returns L(jω) of k on num/den with lag samples of input
// delay, the plant evaluated from its coefficients, a discrete one in
// 256-bit arithmetic, with k's integrator and derivative formulas.
func pidOffbandLoop(k *PID2, num, den Poly, dt float64, lag int) func(float64) complex128 {
	return func(w float64) complex128 {
		if dt > 0 {
			h := math.Sin(w * dt / 2)
			zm1 := complex(-2*h*h, math.Sin(w*dt))
			c := complex(k.Kp, 0) + complex(k.Ki*dt, 0)*(1/zm1+complex(pidFormulaWeight(k.IFormula), 0))
			if k.Kd != 0 {
				c += complex(k.Kd, 0) / (complex(k.Tf, 0) + complex(dt, 0)*(1/zm1+complex(pidFormulaWeight(k.DFormula), 0)))
			}
			return c * pidtuneBigEval(num, 1+zm1) / pidtuneBigEval(den, 1+zm1) * cmplx.Exp(complex(0, -w*dt*float64(lag)))
		}
		s := complex(0, w)
		c := complex(k.Kp, 0) + complex(k.Ki, 0)/s + complex(k.Kd, 0)*s/(complex(k.Tf, 0)*s+1)
		return c * num.Eval(s) / den.Eval(s)
	}
}

// d40's P loop has a gain crossover only for Kp in [1/|G(1)|, 1/|G(−1)|]
// ≈ [43.3, 58.0], and every such Kp keeps |S| > 4 somewhere below Nyquist,
// so its default design must fail rather than claim the bound.
func TestTunePIDOffbandP40Infeasible(t *testing.T) {
	skipSlowUnderRace(t)
	num, den, dt := Poly{0.019742253670921476}, Poly{1, -0.14539455905586565}, 0.10463990694240013
	lo, hi := 1/cmplx.Abs(num.Eval(1)/den.Eval(1)), 1/cmplx.Abs(num.Eval(-1)/den.Eval(-1))
	for kp := lo; kp <= hi; kp += (hi - lo) / 200 {
		L := pidOffbandLoop(&PID2{Kp: kp, Dt: dt}, num, den, dt, 2)
		peak := 0.
		for w := 1e-4; w <= math.Pi/dt; w *= 1.001 {
			peak = math.Max(peak, 1/cmplx.Abs(1+L(w)))
		}
		if peak <= pidTuningMaxSensitivity {
			t.Fatalf("Kp %g keeps |S| %g; d40 has a feasible P design", kp, peak)
		}
	}
	_, err := TunePID(context.Background(), pidtuneBackoffPlant(t, num, den, dt, 2), PidtuneP, PIDTuningOptions{})
	if te, ok := errors.AsType[*PIDTuningError](err); !ok || !slices.ContainsFunc(te.Evidence.Warnings, func(w string) bool { return strings.Contains(w, "sensitivity peak") }) {
		t.Errorf("want an |S| tuning error, got %v", err)
	}
}
