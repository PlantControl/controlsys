package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pidtuneLoopPlant returns a random SISO plant of order n with sample time
// dt, scrambled by a non-orthogonal similarity so A is not Hessenberg, and
// with feedthrough d.
func pidtuneLoopPlant(t *testing.T, rng *rand.Rand, n int, dt, d float64) *System {
	t.Helper()
	if n == 0 {
		s, err := NewGain(mat.NewDense(1, 1, []float64{d}), dt)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range n {
		for j := range n {
			a.Set(i, j, 2*(rng.Float64()-0.5))
		}
		a.Set(i, i, a.At(i, i)-0.5)
		b.Set(i, 0, 2*rng.Float64()-1)
		c.Set(0, i, 2*rng.Float64()-1)
	}
	if dt > 0 {
		a.Scale(0.5, a)
	}
	s, err := New(a, b, c, mat.NewDense(1, 1, []float64{d}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// pidtuneLoopController returns a random controller of kind k (P, I, PI,
// PDF, PIDF, ideal PD) sampled at dt.
func pidtuneLoopController(rng *rand.Rand, k int, dt float64) PID2 {
	g := func() float64 { return 4 * (rng.Float64() - 0.5) }
	f := []PIDFormula{ForwardEuler, BackwardEuler, Trapezoidal}
	c := PID2{Kp: g(), Dt: dt, IFormula: f[rng.IntN(3)], DFormula: f[rng.IntN(3)]}
	switch k {
	case 1:
		c.Kp, c.Ki = 0, g()
	case 2:
		c.Ki = g()
	case 3:
		c.Kd, c.Tf = g(), 0.01+rng.Float64()
	case 4:
		c.Ki, c.Kd, c.Tf = g(), g(), 0.01+rng.Float64()
	case 5:
		c.Kd = g()
	}
	return c
}

// pidtuneLoop must give closedLoopPoles's verdict and, when it forms the
// loop itself, the eigenvalues of Feedback(model, C, −1) bit for bit.
// Oracle: the generic Feedback and IsStable path it replaces, on scrambled
// plants with feedthrough, discrete delays, every controller structure
// (fallbacks included) and ill-posed loops.
func TestPidtuneLoopMatchesFeedback(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 29))
	fast, unstable := 0, 0
	for trial := range 400 {
		n := trial % 6
		dt := 0.0
		if trial%3 == 1 {
			dt = 0.1
		}
		d := 0.0
		if trial%4 == 2 {
			d = 2*rng.Float64() - 1
		}
		plant := pidtuneLoopPlant(t, rng, n, dt, d)
		if dt > 0 && trial%5 == 1 {
			if err := plant.SetInputDelay([]float64{2}); err != nil {
				t.Fatal(err)
			}
		}
		eval, err := newSISOEval(plant)
		if err != nil {
			t.Fatal(err)
		}
		screen, err := newPIDStabilityScreen(plant, eval, 1)
		if err != nil {
			t.Fatal(err)
		}
		loop := newPidtuneLoop(screen.model)
		if loop == nil {
			t.Fatalf("trial %d: no loop for a delay-free standard model", trial)
		}
		for k := range 12 {
			c := pidtuneLoopController(rng, k%6, dt)
			if k == 11 && d != 0 {
				c = PID2{Kp: -1 / d, Dt: dt}
			}
			want, wantErr := screen.closedLoopPoles(&c)
			loop.poles = nil
			got, gotErr := loop.stable(screen, &c)
			if got != want || (gotErr == nil) != (wantErr == nil) || gotErr != nil && gotErr.Error() != wantErr.Error() {
				t.Fatalf("trial %d, %+v: stable = %v, %v; want %v, %v", trial, c, got, gotErr, want, wantErr)
			}
			if !want {
				unstable++
			}
			if len(loop.poles) == 0 {
				continue
			}
			fast++
			cs, err := (&PID{Kp: c.Kp, Ki: c.Ki, Kd: c.Kd, Tf: c.Tf, Dt: c.Dt, IFormula: c.IFormula, DFormula: c.DFormula}).System()
			if err != nil {
				t.Fatal(err)
			}
			cl, err := Feedback(screen.model, cs, -1)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := cl.Poles()
			if err != nil {
				t.Fatal(err)
			}
			if len(ref) != len(loop.poles) {
				t.Fatalf("trial %d, %+v: %d poles, want %d", trial, c, len(loop.poles), len(ref))
			}
			for i, p := range ref {
				q := loop.poles[i]
				if math.Float64bits(real(p)) != math.Float64bits(real(q)) || math.Float64bits(imag(p)) != math.Float64bits(imag(q)) {
					t.Fatalf("trial %d, %+v: pole %d = %v, want %v", trial, c, i, q, p)
				}
			}
		}
	}
	if fast < 2000 || unstable < 500 {
		t.Fatalf("corpus too thin: %d fast-path loops, %d unstable", fast, unstable)
	}
}

// Models outside pidtuneLoop's scope get no loop: Pidtune then screens
// with closedLoopPoles or the Nyquist test.
func TestPidtuneLoopScope(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 1))
	delayed := pidtuneLoopPlant(t, rng, 2, 0, 0)
	if err := delayed.SetInputDelay([]float64{0.5}); err != nil {
		t.Fatal(err)
	}
	descriptor := pidtuneLoopPlant(t, rng, 2, 0, 0)
	descriptor.E = mat.NewDense(2, 2, []float64{2, 0, 0, 1})
	for name, s := range map[string]*System{"delayed": delayed, "descriptor": descriptor} {
		if newPidtuneLoop(s) != nil {
			t.Errorf("%s: got a loop", name)
		}
	}
}

// pidtunePlantPoint must return evalPlantAt bit for bit, at a pole (the pole
// limit), repeated frequencies, with I/O delays and on descriptor and
// internally delayed models (which fall back).
func TestPidtunePlantPointMatchesEvalPlantAt(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 13))
	integ := makePlant(t, []float64{1, 2}, []float64{1, 0, 4})
	plants := []*System{integ}
	for trial := range 60 {
		dt := 0.0
		if trial%2 == 1 {
			dt = 0.1
		}
		s := pidtuneLoopPlant(t, rng, 1+trial%7, dt, float64(trial%3)/2)
		switch trial % 5 {
		case 1:
			delay := 0.3
			if dt > 0 {
				delay = 3
			}
			if err := s.SetInputDelay([]float64{delay}); err != nil {
				t.Fatal(err)
			}
		case 2:
			if dt == 0 {
				n, _, _ := s.Dims()
				e := eyeDense(n)
				e.Set(0, 0, 1.5)
				s.E = e
			}
		case 3:
			k, err := NewGain(mat.NewDense(1, 1, []float64{0.2}), dt)
			if err != nil {
				t.Fatal(err)
			}
			delay := 0.4
			if dt > 0 {
				delay = 2
			}
			if err := s.SetInputDelay([]float64{delay}); err != nil {
				t.Fatal(err)
			}
			if s, err = Feedback(s, k, -1); err != nil {
				t.Fatal(err)
			}
		}
		plants = append(plants, s)
	}
	for i, s := range plants {
		pt := &pidtunePlantPoint{}
		ws := []float64{2, 0.5, 0.5, 1.3, 2, 1e-3, 7}
		if s.Dt > 0 {
			ws = append(ws, 31)
		}
		for _, w := range ws {
			want, wantErr := evalPlantAt(s, w)
			got, gotErr := pt.at(s, w)
			if (gotErr == nil) != (wantErr == nil) || gotErr != nil && gotErr.Error() != wantErr.Error() {
				t.Fatalf("plant %d, w=%g: err %v, want %v", i, w, gotErr, wantErr)
			}
			if math.Float64bits(real(got)) != math.Float64bits(real(want)) || math.Float64bits(imag(got)) != math.Float64bits(imag(want)) {
				t.Fatalf("plant %d, w=%g: %v, want %v", i, w, got, want)
			}
		}
	}
}

// The k-cycle's uniform mode contributes (k−1/2)(k−5/4)/k to the
// residue at zero. DCGain certifies +Inf for k=16 and leaves k=24
// unverified. Scaling the separate lag also exceeds the exact work budget
// but keeps the singular cycle small enough to prove. The first evaluation
// and the cached fast path must agree, including after input delays.
func TestPidtunePlantPointUnverifiedAndDC(t *testing.T) {
	type step struct {
		w      float64
		re, im uint64
		err    error
		text   string
		near   bool
	}
	unv := func(w float64) step {
		return step{w: w, err: ErrAccuracyUnverified, text: fmt.Sprintf("at ω = %g: response not certified within the rounding of the model's terms", w)}
	}
	unverifiedDC := step{w: 0, err: ErrAccuracyUnverified, text: "at ω = 0: DCGain: unverified pole at or near DC (order 17)"}
	exact := func(w float64, re, im uint64) step { return step{w: w, re: re, im: im} }
	val := func(w float64, re, im uint64) step { return step{w: w, re: re, im: im, near: true} }
	dc := exact(0, 0x7ff0000000000000, 0)
	cyc2 := val(2, 0x3fc66aed22909459, 0xc01e5f21bf835a20)
	cyc05 := val(0.5, 0x3feb8f0fb3e65f19, 0xc03d284c4e64190f)
	wide := cycleLaplacianModel(t, 16)
	wide.B.Set(16, 0, 0x1p-720)
	large := cycleLaplacianModel(t, 24)
	largeDelayed := cycleLaplacianModel(t, 24)
	if err := largeDelayed.SetInputDelay([]float64{0.3}); err != nil {
		t.Fatal(err)
	}
	delayed := cycleLaplacianModel(t, 16)
	if err := delayed.SetInputDelay([]float64{0.3}); err != nil {
		t.Fatal(err)
	}
	disc, err := NewFromSlices(2, 1, 1, []float64{0.5, 0.1, 0, 0.8}, []float64{1, 1}, []float64{1, -0.5}, []float64{0}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	nan, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	nan.A.Set(0, 0, math.NaN())
	invalid := func(w float64) step { return step{w: w, err: ErrInvalidArgument, text: "FreqResponse: A[0,0] is NaN"} }
	lag := firstOrderLag(t, 0)
	lag.InputDelay = []float64{10}
	overflow := step{w: 1e308, err: ErrOverflow, text: "I/O delay factor"}
	cases := []struct {
		name  string
		plant *System
		steps []step
	}{
		{"cycle after certified", cycleLaplacianModel(t, 16), []step{cyc2, cyc05, unv(1e-18), unv(1e-18), dc, cyc2}},
		{"cycle unverified first", cycleLaplacianModel(t, 16), []step{unv(1e-18), cyc2, unv(1e-18), dc, dc, cyc05}},
		{"cycle DC first", cycleLaplacianModel(t, 16), []step{dc, cyc05, dc, unv(1e-18)}},
		{"cycle delayed", delayed, []step{val(2, 0xc01092271cca6fda, 0xc019765b64cf48ec), unv(1e-18), dc, val(0.5, 0xc00c0ba55dacc473, 0xc03cf56dc42b8302)}},
		{"wide cycle", wide, []step{unverifiedDC, unv(1e-18), unverifiedDC}},
		{"large cycle after certified", large, []step{val(2, 0x3fc66aed3f5cf2a4, 0xc0272f90df0cecfc), unv(1e-18), unv(0), unv(0), val(0.5, 0x3feb9040f52cb4f8, 0xc046941ef4c13f28)}},
		{"large cycle DC first", large, []step{unv(0), unv(1e-18), unv(0)}},
		{"large cycle delayed", largeDelayed, []step{val(2, 0xc0199aeda712ccbc, 0xc02355774125983f), unv(1e-18), unv(0), val(0.5, 0xc01796094ea77cda, 0xc04663b14a64811e)}},
		{"integrator", makePlant(t, []float64{1}, []float64{1, 1, 0}), []step{val(2, 0xbfc999999999999a, 0xbfb999999999999a), exact(0, 0x7ff0000000000000, 0), val(0.5, 0xbfe999999999999a, 0xbff999999999999a)}},
		{"stable DC", makePlant(t, []float64{1, 2}, []float64{1, 3, 2}), []step{val(2, 0x3fc9999999999999, 0xbfd999999999999a), exact(0, 0x3ff0000000000000, 0), val(0.5, 0x3fe999999999999a, 0xbfd999999999999a)}},
		{"discrete DC", disc, []step{val(2, 0x3fe8951f9cd819a2, 0xbf9ed21f61ff64c0), val(0, 0x3fe0000000000000, 0), val(0.5, 0x3fe11c256c7ebac8, 0x3fb0d2d6ea124ef0)}},
		{"non-finite", nan, []step{invalid(2), invalid(0.5), invalid(1)}},
		{"delay overflow", lag, []step{val(1, 0xbfc2e21b26323798, 0x3fe62125bf7fdd39), overflow, overflow}},
	}
	for _, c := range cases {
		pt := &pidtunePlantPoint{}
		for i, st := range c.steps {
			want, wantErr := evalPlantAt(c.plant, st.w)
			got, gotErr := pt.at(c.plant, st.w)
			for _, r := range []struct {
				who string
				h   complex128
				err error
			}{{"evalPlantAt", want, wantErr}, {"pt.at", got, gotErr}} {
				if st.err == nil && r.err != nil || st.err != nil && (!errors.Is(r.err, st.err) || !strings.Contains(r.err.Error(), st.text)) {
					t.Fatalf("%s step %d w=%g: %s err %v, want %v (%q)", c.name, i, st.w, r.who, r.err, st.err, st.text)
				}
				ref := complex(math.Float64frombits(st.re), math.Float64frombits(st.im))
				if st.near && !(cmplx.Abs(r.h-ref) <= 1e-13*cmplx.Abs(ref)) || !st.near && (math.Float64bits(real(r.h)) != st.re || math.Float64bits(imag(r.h)) != st.im) {
					t.Fatalf("%s step %d w=%g: %s = %v, want bits %x %x", c.name, i, st.w, r.who, r.h, st.re, st.im)
				}
			}
			if gotErr != nil && gotErr.Error() != wantErr.Error() {
				t.Fatalf("%s step %d w=%g: err %q, want %q", c.name, i, st.w, gotErr, wantErr)
			}
			if math.Float64bits(real(got)) != math.Float64bits(real(want)) || math.Float64bits(imag(got)) != math.Float64bits(imag(want)) {
				t.Fatalf("%s step %d w=%g: pt.at = %v, evalPlantAt %v", c.name, i, st.w, got, want)
			}
		}
		if c.plant != nan && pt.point == nil {
			t.Fatalf("%s: single-point fast path not taken", c.name)
		}
	}
}

// Every back-off step of an automatic I design on 1/((s−2)(s+1)) is
// closed-loop unstable. Reusing the loop buffers keeps the ~61 failing
// designs within a few allocations each (about 10000 before).
func TestPidtuneScreenBoundBackoffAllocs(t *testing.T) {
	plant := makePlant(t, []float64{1}, []float64{1, -1, -2})
	if _, err := Pidtune(plant, PidtuneI, 0, nil); !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("err = %v, want ErrPIDTuningTargetUnattainable", err)
	}
	if raceEnabled {
		t.Skip("race detector inflates allocation counts")
	}
	if a := testing.AllocsPerRun(5, func() { _, _ = Pidtune(plant, PidtuneI, 0, nil) }); a > 1500 {
		t.Fatalf("%g allocations, want <= 1500", a)
	}
}

// pidtuneUnstableError must read as the fmt.Errorf it replaces.
func TestPidtuneUnstableErrorText(t *testing.T) {
	for _, wc := range []float64{0.7, 1e-5, 123456789, 3.0000000000000004, 1e21} {
		want := fmt.Errorf("%s design at wc=%g gives an unstable closed loop: %w", PidtunePIDF, wc, ErrPIDTuningTargetUnattainable)
		got := &pidtuneUnstableError{pidType: PidtunePIDF, wc: wc}
		if got.Error() != want.Error() || !errors.Is(got, ErrPIDTuningTargetUnattainable) {
			t.Errorf("wc=%g: %q, want %q", wc, got, want)
		}
	}
}
