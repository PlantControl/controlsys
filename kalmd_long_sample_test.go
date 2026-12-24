package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Over a sample time far longer than the plant's dynamics the state forgets
// its past: the prior covariance is that of Lyap(A, B·Qn·Bᵀ).
func TestKalmdLongSampleTime(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{-1, 2, 0, -3})
	sys, err := New(A, mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	one := mat.NewDense(1, 1, []float64{1})
	want := mat.NewDense(2, 2, []float64{1. / 6, 1. / 12, 1. / 12, 1. / 6})
	for _, dt := range []float64{30, 1000, 1e6} {
		res, err := Kalmd(sys, one, one, dt, nil)
		if err != nil {
			t.Fatalf("dt=%g: %v", dt, err)
		}
		if !mat.EqualApprox(res.X, want, 1e-12) {
			t.Errorf("dt=%g: X = %v, want %v", dt, mat.Formatted(res.X), mat.Formatted(want))
		}
	}
}

// Holding u for a long dt on x' = -x + u gives Φ = 0, Γ = 1 and the sampled
// weights Q = N = 1/2, R = 2·dt − 3/2.
func TestLqrdLongSampleTime(t *testing.T) {
	A, one := mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1})
	for _, dt := range []float64{50, 1000} {
		res, err := Lqrd(A, one, one, one, dt, nil)
		if err != nil {
			t.Fatalf("dt=%g: %v", dt, err)
		}
		x := res.X.At(0, 0)
		r := 2*dt - 1.5 + x
		if math.Abs(x-(0.5-0.25/r)) > 1e-13 || math.Abs(res.K.At(0, 0)-0.5/r) > 1e-13 {
			t.Errorf("dt=%g: X = %g, K = %g, want K = %g", dt, x, res.K.At(0, 0), 0.5/r)
		}
	}
	if _, err := Lqrd(one, one, one, one, 1000, nil); !errors.Is(err, ErrOverflow) {
		t.Errorf("unstable plant over dt=1000: %v, want ErrOverflow", err)
	}
}

func TestSampledIntensityMatchesOneStep(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{0, 1, -4, -0.4})
	Q := mat.NewDense(2, 2, []float64{0, 0, 0, 1})
	const dt, steps = 7.0, 1 << 14
	Phi, W, err := sampledIntensity("test", A, Q, dt)
	if err != nil {
		t.Fatal(err)
	}
	// Simpson's rule on e^(As)·Q·e^(Aᵀs).
	var e, term mat.Dense
	sum := mat.NewDense(2, 2, nil)
	for i := range steps + 1 {
		var as mat.Dense
		as.Scale(dt*float64(i)/steps, A)
		e.Exp(&as)
		term.Product(&e, Q, e.T())
		w := 2 + 2*float64(i%2)
		if i == 0 || i == steps {
			w = 1
		}
		term.Scale(w*dt/(3*steps), &term)
		sum.Add(sum, &term)
	}
	if !mat.EqualApprox(W, sum, 1e-11) || !mat.EqualApprox(Phi, &e, 1e-13) {
		t.Errorf("Φ, W = %v, %v; want %v, %v", mat.Formatted(Phi), mat.Formatted(W), mat.Formatted(&e), mat.Formatted(sum))
	}
}
