package controlsys

import (
	"context"
	"math"
	"testing"
)

// N4MOKA: on lightly damped plants sampled too sparsely to resolve their
// resonance, TunePIDFRD returned unstable loops, the first certified on
// data with a DC sample, as between two samples near the resonance 1 + L
// wound round 0 the other way from the count's chord. Each now comes back
// stable or fails. Oracles: companion roots and exact Schur–Cohn.
func TestTunePIDFRDUnresolvedResonanceUnstable(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		name     string
		num, den []float64
		dt       float64
		n        int
		dc       bool
		family   PidtuneType
		pm       float64
	}{
		{"certified PIDF", []float64{-6.006874817954687, -9.631465973111077}, []float64{1, 0.6088284763961694, 5.978223314083145, 3.2080336945155454, 1.8717858124577227}, 0, 100, true, PidtunePIDF, 45},
		{"discrete PI", []float64{0.4891912612244529}, []float64{1, -1.7586444654047826, 2.041729217124253, -1.630513640922947, 0.6034105725149826}, 0.1, 300, false, PidtunePI, 60},
		{"PIDF PM60", []float64{0.001348299300117877, 0.0007419624806788853}, []float64{1, 0.08362777027875495, 0.013745941805154576, 0.00044306410898299256, 4.070900776672517e-05}, 0, 100, false, PidtunePIDF, 60},
		{"PIDF PM45", []float64{-0.004282306877400522}, []float64{1, 0.012825341410483975, 0.008421686701150677, 9.50863435000853e-05}, 0, 100, false, PidtunePIDF, 45},
	} {
		hi := 1e3
		if c.dt > 0 {
			hi = .99 * math.Pi / c.dt
		}
		frd := pidFRDStrictData(t, c.num, c.den, c.dt, 1e-3, hi, c.n)
		if c.dc {
			frd = pidFRDStrictWithDC(t, frd, c.num, c.den)
		}
		r, err := pidTuneFRDKept(t, context.Background(), frd, c.family, PIDTuningOptions{PhaseMargin: c.pm})
		if err != nil {
			continue
		}
		if !pidFRDStrictStable(c.num, c.den, *r.Controller) {
			t.Errorf("%s: unstable %+v (certified %v)", c.name, *r.Controller, !pidHasWarning(r, "not certified"))
		}
	}
}
