package controlsys

import (
	"fmt"
	"math"
)

// Keep the whole pencil. A transfer function reduction can discard an
// unstable state invisible to the controller.
type pidIdealPencil struct{ num, den []dyadic }

func (s *pidStabilityScreen) idealPencil() *pidIdealPencil {
	if s.pencil != nil {
		return s.pencil
	}
	p := &pidIdealPencil{}
	s.pencil = p
	if s.model.n() > pidTuningExactLagOrder {
		return p
	}
	lp := exactLoopPolys(s.rational, true)
	if lp == nil {
		return p
	}
	k := lp.k
	if lp.dt > 0 {
		k = 0
	}
	coeffs := func(f ipoly) []dyadic {
		f = f.trim()
		a := make([]dyadic, len(f))
		for i, v := range f {
			a[len(f)-1-i] = dyadic{v, k * i}
		}
		return a
	}
	p.num, p.den = coeffs(lp.numZ), coeffs(lp.denZ)
	return p
}

func (p *pidIdealPencil) highReturn(kd float64) float64 {
	switch {
	case len(p.den) == 0:
		return math.NaN()
	case len(p.num) >= len(p.den):
		return math.Inf(1)
	case len(p.num) == 0 || len(p.num)+1 < len(p.den):
		return 1
	}
	u, v := p.num[0].mul(newDyadic(kd)), p.den[0]
	return dyadicQuoFloat64(u.m, v.m, u.e-v.e, 1)
}

func (p *pidIdealPencil) stable(c *PID2, lag int) (bool, error) {
	if len(p.den) == 0 {
		return false, fmt.Errorf("ideal derivative outside exact pencil limits: %w", ErrDescriptorUnsupported)
	}
	return pidTuningDyadicStable(pidIdealClosedLoop(p.den, p.num, c, lag), c.Dt == 0), nil
}

func pidFeedbackController(c *PID2) *PID {
	return &PID{Kp: c.Kp, Ki: c.Ki, Kd: c.Kd, Tf: c.Tf, Dt: c.Dt, IFormula: c.IFormula, DFormula: c.DFormula}
}

// Recheck just the winning design. A rejected candidate may have
// exceeded the exact check's budget even when the winner fits.
func (s *pidStabilityScreen) descriptorEvidence(pid *PID) (unverified, rankWitness bool) {
	if !s.model.IsDescriptor() || s.model.HasDelay() {
		return false, false
	}
	cs, err := pid.explicitSystem()
	if err != nil {
		if pid.Kd == 0 || pid.Tf != 0 {
			return true, false
		}
		c := pidtuneGateController(pid)
		stable, err := s.idealPencil().stable(&c, s.lag)
		return err != nil || !stable, false
	}
	stable, ok, rankWitness := pidTuningExactEvidence(s.model, cs)
	return !ok || !stable, rankWitness
}

func (s *pidStabilityScreen) pidtuneVerdict(pid *PID) (*PID, error) {
	if unverified, _ := s.descriptorEvidence(pid); unverified {
		return pid, fmt.Errorf("Pidtune: descriptor closed-loop stability not certified: %w", ErrAccuracyUnverified)
	}
	return pid, nil
}
