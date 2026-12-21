package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestTunePIDDescriptorIdealStored(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{0x1.6b2e6e45b4a68p-02, 0x1.02101b0fd42d4p+01, -0x1.316cd29fd0437p-01, 0x1.720549749135ap-04, -0x1.01702efee14ccp-02, 0x1.ba274657d190ap-04, -0x1.e4f9b6799efc2p-01, -0x1.afbb98690913ap+00, -0x1.c4d679d8f981cp-01})
	B := mat.NewDense(3, 1, []float64{0x1.5f698dcd7776cp-02, 0x1.ad7916b22e21fp-02, -0x1.985588a29bf8bp+00})
	C := mat.NewDense(1, 3, []float64{0x1.1d62a615341c8p+00, -0x1.140e11d7acbeap+01, 0x1.74d890fd2135ap-01})
	D := mat.NewDense(1, 1, []float64{-0x1.1481f5a83890cp-04})
	E := mat.NewDense(3, 3, []float64{0x1.8252c40e3f977p-01, -0x1.7b3d6f8b7017cp-03, 0x1.87aa56f6f3813p-01, -0x1.272bba8dad73cp-01, 0x1.5f37280243c9ap-03, -0x1.493e363fa49c3p-02, -0x1.d117f81bcc2d1p-01, 0x1.ccac55cc4a659p-02, 0x1.115392cf061a2p+00})
	plant, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	v, err := TunePID(context.Background(), plant, PidtunePID, PIDTuningOptions{})
	if err != nil || v == nil || v.Controller == nil {
		t.Fatalf("ideal derivative returned %v, %v", v, err)
	}
	if !strings.Contains(strings.Join(v.Evidence.Warnings, " "), "singular E") {
		t.Errorf("missing rank witness warning: %v", v.Evidence.Warnings)
	}
	c := v.Controller
	if v.Evidence.Stability != PIDStabilityClosedLoopPoles || !(c.Kp < 0 && c.Ki < 0) || !allFinite([]float64{c.Kp, c.Ki, c.Kd}) {
		t.Fatalf("got %+v, stability %v", c, v.Evidence.Stability)
	}
}

func TestPIDDescriptorIdealHiddenMode(t *testing.T) {
	for _, h := range []float64{-3, 1} {
		// G=1/(s+2) and an unobservable pole at h. CE⁻¹B=1 while CB=2.
		plant, err := NewDescriptor(mat.NewDense(2, 2, []float64{-4, h, 0, h}), mat.NewDense(2, 1, []float64{2, 0}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{2, 1, 0, 1}), 0)
		if err != nil {
			t.Fatal(err)
		}
		screen, err := newPIDStabilityScreen(plant, nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, kd := range []float64{-0.75, -1, 1} {
			c := &PID2{Kp: 1, Ki: .5, Kd: kd}
			want := 1 / (1 + kd)
			if v := screen.returnSensitivity(c); v != want {
				t.Errorf("Kd %g sensitivity %g want %g", kd, v, want)
			}
			ok, err := screen.closedLoopPoles(c)
			if err != nil || ok != (h < 0 && kd > -1) {
				t.Errorf("hidden %g Kd %g stability %v, %v", h, kd, ok, err)
			}
		}
	}
}

func TestPIDDescriptorIdealRouth(t *testing.T) {
	const w = 0x1p-6
	e := mat.NewDense(2, 2, []float64{2, 1, 0, 2})
	var a, b mat.Dense
	a.Mul(e, mat.NewDense(2, 2, []float64{0, 1, -w * w, -w}))
	b.Mul(e, mat.NewDense(2, 1, []float64{0, 1}))
	plant, err := NewDescriptor(&a, &b, mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	screen, err := newPIDStabilityScreen(plant, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	// s³+2ws²+2w²s+Ki has a conjugate pair on the axis at Ki=4w³.
	for _, x := range []float64{-6e-13, 0, 6e-13} {
		c := &PID2{Kp: w * w, Ki: 4*w*w*w + x, Kd: w}
		ok, err := screen.closedLoopPoles(c)
		if err != nil || ok != (x < 0) {
			t.Errorf("delta Ki %g, stable %v, %v", x, ok, err)
		}
	}
}

func TestPIDDescriptorComputedPoles(t *testing.T) {
	const dt, n = .05, 25
	rng := rand.New(rand.NewPCG(n<<8|uint64(sweepCascade)<<1|1<<20|1<<21, 2627))
	plant, _ := randomSweepRealization(rng, sweepCascade, dt, true, n, 1, 1)
	plant.D.Set(0, 0, 0.5+rng.Float64())
	eval, err := newSISOEval(plant)
	if err != nil {
		t.Fatal(err)
	}
	gain := 3 / cmplx.Abs(eval.at(1))
	plant.C.Scale(gain, plant.C)
	plant.D.Scale(gain, plant.D)
	if !pidTuningExplicitPlant(plant).IsDescriptor() {
		t.Fatal("fixture lost its descriptor")
	}
	p, err := Pidtune(plant, PidtunePI, 0, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || p == nil || !isFinite(p.Kp) || !isFinite(p.Ki) || p.Ki == 0 {
		t.Fatalf("Pidtune returned %+v, %v", p, err)
	}
	v, err := TunePID(context.Background(), plant, PidtunePI, PIDTuningOptions{})
	if !errors.Is(err, ErrAccuracyUnverified) || v == nil || v.Controller == nil || v.Evidence.Stability != PIDStabilityClosedLoopPoles || len(v.Evidence.Warnings) == 0 {
		t.Fatalf("TunePID returned %+v, %v", v, err)
	}
}

func TestPIDDescriptorPoleBitBudget(t *testing.T) {
	for _, exponent := range []int{-1, -1000} {
		const n = 6
		e, a := eyeDense(n), eyeDense(n)
		a.Scale(-1, a)
		e.Set(0, 1, math.Ldexp(1, exponent))
		b, c := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
		b.Set(0, 0, 1)
		c.Set(0, 0, 1)
		plant, err := NewDescriptor(a, b, c, mat.NewDense(1, 1, nil), e, 0)
		if err != nil {
			t.Fatal(err)
		}
		screen, err := newPIDStabilityScreen(plant, nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		p := &PID{Kp: 1}
		got, err := screen.pidtuneVerdict(p)
		if got != p || exponent == -1 && err != nil || exponent == -1000 && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("exponent %d: %v, %v", exponent, got, err)
		}
	}
}

func TestPIDDescriptorIdealAlgebraic(t *testing.T) {
	// x2=u and (2s+4)x1=-su. Feedthrough cancels, leaving G=1/(s+2).
	plant, err := NewDescriptor(mat.NewDense(2, 2, []float64{-4, 1, 0, -1}), mat.NewDense(2, 1, []float64{-1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, []float64{-.5}), mat.NewDense(2, 2, []float64{2, 1, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := newPIDStabilityScreen(plant, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, kd := range []float64{-.5, -1} {
		c := &PID2{Kp: 1, Ki: .5, Kd: kd}
		if got, want := s.returnSensitivity(c), 1/(1+kd); got != want {
			t.Errorf("Kd %g sensitivity %v want %v", kd, got, want)
		}
		stable, err := s.closedLoopPoles(c)
		if err != nil || stable != (kd > -1) {
			t.Errorf("Kd %g stable %v, %v", kd, stable, err)
		}
	}
}

func TestPIDDescriptorIdealSampled(t *testing.T) {
	const dt = .25
	for _, h := range []float64{-.5, 1.5} {
		// G=1/(z-1/4) and a hidden pole h. The derivative is z-1.
		plant, err := NewDescriptor(mat.NewDense(2, 2, []float64{.5, h, 0, h}), mat.NewDense(2, 1, []float64{2, 0}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{2, 1, 0, 1}), dt)
		if err != nil {
			t.Fatal(err)
		}
		s, err := newPIDStabilityScreen(plant, nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct {
			kp   float64
			want bool
		}{
			{1, true}, {3.25 - 0x1p-30, true}, {3.25 - 0x1p-34, false}, {3.25, false}, {4, false},
		} {
			c := &PID2{Kp: tc.kp, Kd: dt, Dt: dt, DFormula: ForwardEuler}
			ok, err := s.closedLoopPoles(c)
			if err != nil || ok != (tc.want && h < 1) {
				t.Errorf("hidden %v Kp %g stability %v, %v", h, tc.kp, ok, err)
			}
			if unverified, rankWitness := s.descriptorEvidence(pidFeedbackController(c)); ok && (unverified || rankWitness) {
				t.Errorf("lost certificate for %v", tc)
			}
		}
	}
}

func TestPIDDescriptorIdealOrderLimit(t *testing.T) {
	const n = marginCountMaxOrder + 1
	a, e := eyeDense(n), eyeDense(n)
	a.Scale(-1, a)
	e.Set(0, 1, .25)
	plant, err := NewDescriptor(a, mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 1, nil), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := newPIDStabilityScreen(plant, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err = s.at(1, PidtunePID); !errors.Is(err, ErrDescriptorUnsupported) {
		t.Fatalf("PID error %v", err)
	}
	if _, _, err = s.at(1, PidtunePIDF); err != nil {
		t.Fatalf("PIDF error %v", err)
	}
}
