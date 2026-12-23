package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func checkDelayPeak(t *testing.T, sys *System, want float64) float64 {
	t.Helper()
	h, w, err := HinfNorm(sys)
	if err != nil || !(math.Abs(h-want) < 1e-8) {
		t.Errorf("HinfNorm = %.14g at %.14g, %v, want %.14g", h, w, err, want)
	}
	if l, err := Norm(sys, math.Inf(1)); err != nil || !(math.Abs(l-want) < 1e-8) {
		t.Errorf("Norm(+Inf) = %.14g, %v, want %.14g", l, err, want)
	}
	if err == nil {
		sv, err := sys.Sigma([]float64{w}, 0)
		if err != nil || !(math.Abs(sv.At(0, 0)-h) < 1e-8) {
			t.Errorf("Sigma at %.14g = %v, %v, want %.14g", w, sv, err, h)
		}
	}
	return w
}

func TestPeakGainIODelay(t *testing.T) {
	for _, dt := range []float64{0, 0.25} {
		for _, tc := range []struct {
			p, m        int
			gain, delay []float64
		}{
			{2, 2, []float64{1, 1, 1, -1}, []float64{0, 0, 0, 1}},
			{2, 3, []float64{1, 1, 1, 1, -1, -1}, []float64{0, 0, 0, 0, 1, 1}},
			{3, 2, []float64{1, 1, 1, -1, 1, -1}, []float64{0, 0, 0, 1, 0, 1}},
		} {
			sys := mustOK(NewGain(mat.NewDense(tc.p, tc.m, tc.gain), dt))
			delay := mat.NewDense(tc.p, tc.m, tc.delay)
			if err := sys.SetDelay(delay); err != nil {
				t.Fatal(err)
			}
			w := checkDelayPeak(t, sys, math.Sqrt(float64(tc.p*tc.m)))
			phase := w
			if dt > 0 {
				phase *= dt
			}
			if !(math.Abs(math.Cos(phase)+1) < 1e-7) {
				t.Errorf("dt=%g %d×%d peak at %g, want opposite phases", dt, tc.p, tc.m, w)
			}
			if !mat.Equal(sys.Delay, delay) || sys.HasInternalDelay() {
				t.Fatal("mutated I/O delay model")
			}
		}
	}
}

func TestPeakGainIODelayPeriod(t *testing.T) {
	sys := mustOK(NewGain(mat.NewDense(2, 3, []float64{1, 1, 1, 1, -1, -1}), 0))
	for _, delays := range [][]float64{
		{0, 0, 0, 0, 0.25, 0.75},
		{2, 4, 3, 11, 13.25, 12.75},
	} {
		if err := sys.SetDelay(mat.NewDense(2, 3, delays)); err != nil {
			t.Fatal(err)
		}
		w := checkDelayPeak(t, sys, math.Sqrt(6))
		if !(math.Abs(w-4*math.Pi) < 1e-6) {
			t.Errorf("peak at %g, want 4π", w)
		}
	}
	// Rounding these two delays to equality can hide a phase reversal.
	sys = mustOK(NewGain(mat.NewDense(2, 3, []float64{1, 1, 1, 1, -1, 1}), 0))
	if err := sys.SetDelay(mat.NewDense(2, 3, []float64{0, 0, 0, 0, 1, math.Nextafter(1, 2)})); err != nil {
		t.Fatal(err)
	}
	if _, _, err := HinfNorm(sys); !errors.Is(err, ErrDelayUnsupported) {
		t.Errorf("HinfNorm for unequal delays: got %v, want ErrDelayUnsupported", err)
	}
	if _, err := Norm(sys, math.Inf(1)); !errors.Is(err, ErrDelayUnsupported) {
		t.Errorf("Norm for unequal delays: got %v, want ErrDelayUnsupported", err)
	}
}

func TestPeakGainIODelayedLag(t *testing.T) {
	sys := mustOK(NewFromSlices(2, 2, 2, []float64{-100, 0, 0, -100}, []float64{100, 0, 0, 100}, []float64{1, 1, 1, -1}, make([]float64, 4), 0))
	if err := sys.SetDelay(mat.NewDense(2, 2, []float64{0, 0, 0, 1})); err != nil {
		t.Fatal(err)
	}
	// On [0,π] the leading singular value is 2 cos((π-w)/4) times
	// the lag magnitude. Beyond π the lag alone bounds it by its value at π.
	lo, hi := 0., math.Pi
	for range 60 {
		w := (lo + hi) / 2
		if math.Tan((math.Pi-w)/4)/4 > w/(1e4+w*w) {
			lo = w
		} else {
			hi = w
		}
	}
	want := 200 * math.Cos((math.Pi-lo)/4) / math.Hypot(100, lo)
	if w := checkDelayPeak(t, sys, want); !(math.Abs(w-lo) < 1e-5) {
		t.Errorf("peak at %g, want %g", w, lo)
	}
}

func TestPeakGainSeparableDelay(t *testing.T) {
	for _, dt := range []float64{0, 0.5} {
		sys := mustOK(NewGain(mat.NewDense(2, 2, []float64{1, 1, 1, -1}), dt))
		if err := sys.SetDelay(mat.NewDense(2, 2, []float64{2, 4, 3, 5})); err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{1 << 60, 3}); err != nil {
			t.Fatal(err)
		}
		if err := sys.SetOutputDelay([]float64{5, 7}); err != nil {
			t.Fatal(err)
		}
		checkDelayPeak(t, sys, math.Sqrt2)
		if dt > 0 {
			if h, err := H2Norm(sys); err != nil || math.Abs(h-2) > 1e-14 {
				t.Errorf("H2Norm %g, %v, want 2", h, err)
			}
		}
	}
}

func TestPeakGainTinyDelayDifference(t *testing.T) {
	sys := mustOK(NewGain(mat.NewDense(2, 2, []float64{1, -1, 1, 1}), 0))
	last := math.Nextafter(5, 6)
	if err := sys.SetDelay(mat.NewDense(2, 2, []float64{2, 3, 4, last})); err != nil {
		t.Fatal(err)
	}
	h, w, err := HinfNorm(sys)
	if err != nil || !(math.Abs(h-2) < 1e-14) || !(math.Abs(w*(last-5)-math.Pi) < 1e-14) {
		t.Errorf("peak %g at %g, %v, want 2 at π/(delay difference)", h, w, err)
	}
}
