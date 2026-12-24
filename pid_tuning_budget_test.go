package controlsys

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
)

// pidCountingContext counts Err calls. TunePID checks the context once on
// entry, once per search (±3° attempt, moved crossover or floor band) and
// once per counted candidate evaluation, so Err calls − 1 − Evaluations is
// the number of searches run.
type pidCountingContext struct {
	context.Context
	errs atomic.Int64
}

func (c *pidCountingContext) Err() error {
	c.errs.Add(1)
	return c.Context.Err()
}

func pidTuneCounted(t *testing.T, plant *System, family PidtuneType, o PIDTuningOptions) (r *PIDTuningResult, ev PIDTuningEvidence, searches int, err error) {
	t.Helper()
	ctx := &pidCountingContext{Context: context.Background()}
	r, err = TunePID(ctx, plant, family, o)
	var te *PIDTuningError
	switch {
	case err == nil:
		ev = r.Evidence
	case errors.As(err, &te):
		ev = te.Evidence
	default:
		t.Fatalf("%s: %v", family, err)
	}
	return r, ev, int(ctx.errs.Load()) - 1 - ev.Evaluations, err
}

func pidDelayedLag(t *testing.T, a, tau float64) *System {
	t.Helper()
	p := makePlant(t, []float64{1}, []float64{1, a})
	if tau > 0 {
		if err := p.SetInputDelay([]float64{tau}); err != nil {
			t.Fatal(err)
		}
	}
	return p
}

// 1/(s+10)e^{-0.3s} PDF: the floor bands above the default margin miss the
// |S| bound by more as the margin rises, so the floor stops after the first
// bands rather than searching all of them.
func TestTunePIDFloorStopsWhenSensitivityWorsens(t *testing.T) {
	skipSlowUnderRace(t)
	_, ev, searches, err := pidTuneCounted(t, pidDelayedLag(t, 10, .3), PidtunePDF, PIDTuningOptions{})
	if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("err %v", err)
	}
	if searches > 8 || ev.Evaluations >= 2000 {
		t.Fatalf("%d searches, %d evaluations", searches, ev.Evaluations)
	}
}
