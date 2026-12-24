package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestTunePIDFRDMatchesAnalyticSystem(t *testing.T) {
	p := makePlant(t, []float64{1}, []float64{1, 1})
	omega := make([]float64, 1001)
	for k := range omega {
		omega[k] = math.Exp(math.Log(.01) + float64(k)*math.Log(10000)/1000)
	}
	response, err := p.FreqResponse(omega)
	if err != nil {
		t.Fatal(err)
	}
	values := make([][][]complex128, len(omega))
	for k := range values {
		values[k] = [][]complex128{{response.At(k, 0, 0)}}
	}
	frd, err := NewFRD(values, omega, 0)
	if err != nil {
		t.Fatal(err)
	}
	o := PIDTuningOptions{CrossoverFrequency: 1, PhaseMargin: 60, Weights: &PIDTuningWeights{}}
	a, err := TunePID(context.Background(), p, PidtunePI, o)
	if err != nil {
		t.Fatal(err)
	}
	b, err := pidTuneFRDKept(t, context.Background(), frd, PidtunePI, o)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(a.Controller.Kp-b.Controller.Kp) > 1e-3 || math.Abs(a.Controller.Ki-b.Controller.Ki) > 1e-3 {
		t.Fatalf("system %+v FRD %+v", a.Controller, b.Controller)
	}
	if b.Evidence.Stability != PIDStabilitySampledOnly || len(b.Evidence.Warnings) < 2 {
		t.Fatal("missing frequency-only/unknown poles evidence")
	}
	if math.Abs(b.Evidence.AchievedPhaseMargin-60) > 3.000001 {
		t.Fatal("target missed")
	}
}

func TestTunePIDFRDRejectsMalformedCoverage(t *testing.T) {
	makeFRD := func() *FRD {
		return &FRD{Omega: []float64{.1, 1, 10}, Response: [][][]complex128{{{1}}, {{.5 - .5i}}, {{.01 - .1i}}}}
	}
	for _, edit := range []func(*FRD){func(f *FRD) { f.Omega[0] = 0 }, func(f *FRD) { f.Omega[1] = .1 }, func(f *FRD) { f.Response[1][0][0] = complex(math.NaN(), 0) }, func(f *FRD) { f.Response[1] = nil }, func(f *FRD) { f.Dt = math.NaN() }} {
		f := makeFRD()
		edit(f)
		if _, err := TunePIDFRD(context.Background(), f, PidtunePI, PIDTuningOptions{CrossoverFrequency: 1}); err == nil {
			t.Fatal("accepted malformed FRD")
		}
	}
	for _, wc := range []float64{.01, .1, 10, 100} {
		if _, err := TunePIDFRD(context.Background(), makeFRD(), PidtunePI, PIDTuningOptions{CrossoverFrequency: wc}); err == nil {
			t.Fatal("accepted out-of-band or endpoint crossover")
		}
	}
	withDC := func(g complex128) *FRD {
		f := makeFRD()
		f.Omega = append([]float64{0}, f.Omega...)
		f.Response = append([][][]complex128{{{g}}}, f.Response...)
		return f
	}
	for _, f := range []*FRD{func() *FRD { f := makeFRD(); f.Omega[0] = -1; return f }(), withDC(1 + .1i), func() *FRD { f := withDC(1); f.Omega, f.Response = f.Omega[:3], f.Response[:3]; return f }()} {
		if _, err := TunePIDFRD(context.Background(), f, PidtunePI, PIDTuningOptions{CrossoverFrequency: 1}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Omega %v: %v, want ErrInvalidArgument", f.Omega, err)
		}
	}
	if _, err := TunePIDFRD(context.Background(), withDC(1), PidtunePI, PIDTuningOptions{CrossoverFrequency: 1}); errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("rejected a real DC sample: %v", err)
	}
}

func TestTunePIDFRDExactDelayedSystemAgreement(t *testing.T) {
	p := makePlant(t, []float64{1}, []float64{1, 1})
	if err := p.SetInputDelay([]float64{.2}); err != nil {
		t.Fatal(err)
	}
	omega := make([]float64, 2001)
	for k := range omega {
		omega[k] = math.Exp(math.Log(.01) + float64(k)*math.Log(10000)/2000)
	}
	response, err := p.FreqResponse(omega)
	if err != nil {
		t.Fatal(err)
	}
	values := make([][][]complex128, len(omega))
	for k := range values {
		values[k] = [][]complex128{{response.At(k, 0, 0)}}
	}
	frd, err := NewFRD(values, omega, 0)
	if err != nil {
		t.Fatal(err)
	}
	known := 0
	o := PIDTuningOptions{CrossoverFrequency: 1, PhaseMargin: 60, UnstablePoles: &known}
	sysOpts := o
	sysOpts.UnstablePoles = nil
	a, err := TunePID(context.Background(), p, PidtunePI, sysOpts)
	if err != nil {
		t.Fatal(err)
	}
	b, err := pidTuneFRDKept(t, context.Background(), frd, PidtunePI, o)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(a.Evidence.AchievedCrossover-b.Evidence.AchievedCrossover) > .05 || math.Abs(a.Evidence.AchievedPhaseMargin-b.Evidence.AchievedPhaseMargin) > 3 {
		t.Fatal("delayed FRD/System disagreement")
	}
	if b.Evidence.Stability != PIDStabilitySampledOnly {
		t.Fatal("known pole count promoted finite FRD to global certificate")
	}
}

// pidClosedLoopMaxRe returns the largest real part among the roots of
// den·Cd + num·Cn for continuous C = Cn/Cd, from companion eigenvalues.
func pidClosedLoopMaxRe(num, den []float64, c PID2) float64 {
	cn, cd := []float64{c.Kd, c.Kp}, []float64{1}
	switch {
	case c.Ki != 0 && c.Tf != 0:
		cn = []float64{c.Kp*c.Tf + c.Kd, c.Kp + c.Ki*c.Tf, c.Ki}
		cd = []float64{c.Tf, 1, 0}
	case c.Ki != 0:
		cn, cd = []float64{c.Kd, c.Kp, c.Ki}, []float64{1, 0}
	case c.Tf != 0:
		cn, cd = []float64{c.Kp*c.Tf + c.Kd, c.Kp}, []float64{c.Tf, 1}
	}
	a, b := polyMulTest(den, cd), polyMulTest(num, cn)
	f := make([]float64, max(len(a), len(b)))
	for i, v := range a {
		f[len(f)-len(a)+i] += v
	}
	for i, v := range b {
		f[len(f)-len(b)+i] += v
	}
	for len(f) > 1 && f[0] == 0 {
		f = f[1:]
	}
	n := len(f) - 1
	comp := mat.NewDense(n, n, nil)
	for j := range n {
		comp.Set(0, j, -f[j+1]/f[0])
	}
	for i := 1; i < n; i++ {
		comp.Set(i, i-1, 1)
	}
	var e mat.Eigen
	if !e.Factorize(comp, mat.EigenNone) {
		return math.Inf(1)
	}
	worst := math.Inf(-1)
	for _, z := range e.Values(nil) {
		worst = math.Max(worst, real(z))
	}
	return worst
}

// pidExactSensitivityPeak returns max |1/(1+P·C)| of the exact continuous
// model on a dense log grid over [lo, hi] and at ω → ∞.
func pidExactSensitivityPeak(num, den []float64, c PID2, lo, hi float64) float64 {
	peak := 0.
	for k := 0; k <= 20000; k++ {
		w := lo * math.Pow(hi/lo, float64(k)/20000)
		s := complex(0, w)
		peak = math.Max(peak, 1/cmplx.Abs(1+pidPolyAt(num, s)/pidPolyAt(den, s)*pidTuningFeedback(c, w)))
	}
	if c.Kd != 0 && c.Tf == 0 && len(den) == len(num)+1 {
		peak = math.Max(peak, 1/math.Abs(1+c.Kd*num[0]/den[0]))
	}
	return peak
}

// pidExactFRD samples num/den at n log-spaced points on [lo, hi].
func pidExactFRD(t *testing.T, num, den []float64, lo, hi float64, n int) *FRD {
	t.Helper()
	omega := make([]float64, n)
	values := make([][][]complex128, n)
	for k := range omega {
		omega[k] = math.Exp(math.Log(lo) + float64(k)*math.Log(hi/lo)/float64(n-1))
		s := complex(0, omega[k])
		values[k] = [][]complex128{{pidPolyAt(num, s) / pidPolyAt(den, s)}}
	}
	frd, err := NewFRD(values, omega, 0)
	if err != nil {
		t.Fatal(err)
	}
	return frd
}

// pidFRDStrictWithDC is frd with the exact sample of num/den at ω = 0
// prepended.
func pidFRDStrictWithDC(t *testing.T, frd *FRD, num, den []float64) *FRD {
	t.Helper()
	x := complex128(0)
	if frd.Dt > 0 {
		x = 1
	}
	out, err := NewFRD(append([][][]complex128{{{pidPolyAt(num, x) / pidPolyAt(den, x)}}}, frd.Response...), append([]float64{0}, frd.Omega...), frd.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// pidFRDStrictData samples num/den, continuous or at dt (in z), at n log
// points on [lo, hi].
func pidFRDStrictData(t *testing.T, num, den []float64, dt, lo, hi float64, n int) *FRD {
	t.Helper()
	omega := make([]float64, n)
	values := make([][][]complex128, n)
	for k := range omega {
		omega[k] = math.Exp(math.Log(lo) + float64(k)*math.Log(hi/lo)/float64(n-1))
		x := complex(0, omega[k])
		if dt > 0 {
			x = cmplx.Exp(complex(0, omega[k]*dt))
		}
		values[k] = [][]complex128{{pidPolyAt(num, x) / pidPolyAt(den, x)}}
	}
	frd, err := NewFRD(values, omega, dt)
	if err != nil {
		t.Fatal(err)
	}
	return frd
}
