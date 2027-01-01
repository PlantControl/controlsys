package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// pidStabilityScreen tests the closed-loop stability of PID candidates on a
// SISO plant: by closed-loop poles when the model is delay-free, discrete
// delays absorbed, and by a Nyquist test for continuous delays. maxTail
// bounds limsup |L(jω)| of a delayed loop: 1 accepts every stable loop,
// pidTuningMaxTail adds TunePID's robustness margin.
type pidStabilityScreen struct {
	plant, model *System
	eval         *sisoEval
	maxTail      float64
	eig          mat.Eigen
	poles        []complex128
}

// pidTuningExplicitPlant returns plant with E folded in when E is the
// identity or well conditioned (normExplicitForm), else plant: the search,
// screens and tails read A, B, C as an explicit realization.
func pidTuningExplicitPlant(plant *System) *System {
	if plant.E == nil {
		return plant
	}
	if !plant.IsDescriptor() {
		cp := plant.Copy()
		cp.E = nil
		return cp
	}
	if ex, err := normExplicitForm(plant, "TunePID"); err == nil {
		return ex
	}
	return plant
}

func newPIDStabilityScreen(plant *System, eval *sisoEval, maxTail float64) (*pidStabilityScreen, error) {
	model := plant
	if plant.Dt > 0 && plant.HasDelay() {
		var err error
		if model, err = plant.absorbDelay(AbsorbAll); err != nil {
			return nil, err
		}
	}
	return &pidStabilityScreen{plant: plant, model: model, eval: eval, maxTail: maxTail}, nil
}

// at returns the stability test for family tuned at wc and its evidence
// kind, or a nil test with PIDStabilitySampledOnly when the loop is outside
// the scope of both tests.
func (s *pidStabilityScreen) at(wc float64, family PidtuneType) (func(*PID2) (bool, error), PIDStabilityEvidence, error) {
	if !s.model.HasDelay() {
		return s.closedLoopPoles, PIDStabilityClosedLoopPoles, nil
	}
	stable, ok, err := pidTuningDelayStability(s.plant, s.eval, wc, pidTuningIdealDerivative(family), s.maxTail)
	if err != nil || !ok {
		return nil, PIDStabilitySampledOnly, err
	}
	return stable, PIDStabilityNyquist, nil
}

// pidTuningIdealReturnTol is the least 1+L(∞) treated as positive: below it
// cancellation in 1+Kd·CB leaves its sign unresolved.
const pidTuningIdealReturnTol = 0x1p-26

// returnSensitivity returns |S(∞)| = 1/(1+Kd·CB) of a continuous delay-free
// strictly proper plant under an ideal derivative, +Inf when 1+L(∞) is not
// positive, and 0 for other loops. A loop with 1+L(∞) ≤ 0 can pass the pole
// test, but any derivative filter or unmodelled roll-off Tf adds a root near
// −(1+L(∞))/Tf in the right half-plane.
func (s *pidStabilityScreen) returnSensitivity(c *PID2) float64 {
	m := s.model
	if c.Kd == 0 || c.Tf != 0 || m.Dt != 0 || m.HasDelay() || m.IsDescriptor() || m.D.At(0, 0) != 0 {
		return 0
	}
	if n, _, _ := m.Dims(); n == 0 {
		return 1
	}
	r := 1 + c.Kd*mat.Dot(m.C.RowView(0), m.B.ColView(0))
	if !(r >= pidTuningIdealReturnTol) {
		return math.Inf(1)
	}
	return 1 / r
}

// closedLoopPoles reports whether every pole of the loop, hidden plant modes
// included, passes the tolerance of IsStable.
func (s *pidStabilityScreen) closedLoopPoles(c *PID2) (bool, error) {
	if !allFinite([]float64{c.Kp, c.Ki, c.Kd, c.Tf}) || math.IsInf(s.returnSensitivity(c), 1) {
		return false, nil
	}
	if s.model.IsDescriptor() {
		cs, err := pidFeedbackController(c).System()
		if err != nil {
			return false, err
		}
		loop, err := Feedback(s.model, cs, -1)
		if err != nil {
			return false, nil
		}
		poles, err := loop.storedPencilPoles()
		if err != nil {
			return false, nil
		}
		return pidPolesStable(poles, s.model.IsContinuous()), nil
	}
	a, ok := pidLoopMatrix(s.model, c)
	if !ok || !allFiniteDense(a) {
		return false, nil
	}
	n, _ := a.Dims()
	if n == 0 {
		return true, nil
	}
	if !s.eig.Factorize(a, mat.EigenNone) {
		return false, fmt.Errorf("closed-loop poles: %w", ErrSchurFailed)
	}
	s.poles = s.eig.Values(slices.Grow(s.poles[:0], n)[:n])
	return pidPolesStable(s.poles, s.model.IsContinuous()), nil
}

// resolvedPoles is closedLoopPoles that also needs every pole of the loop to
// stay stable, to first order, when the loop matrix is rounded. Rounding moves
// clustered poles far: with seven plant poles near z = 1, loops with a pole at
// |z| = 1.0003 read as stable. A descriptor loop has no such test.
func (s *pidStabilityScreen) resolvedPoles(c *PID2) (bool, error) {
	if s.model.IsDescriptor() {
		return s.closedLoopPoles(c)
	}
	if !allFinite([]float64{c.Kp, c.Ki, c.Kd, c.Tf}) || math.IsInf(s.returnSensitivity(c), 1) {
		return false, nil
	}
	a, ok := pidLoopMatrix(s.model, c)
	if !ok || !allFiniteDense(a) {
		return false, nil
	}
	n, _ := a.Dims()
	if n == 0 {
		return true, nil
	}
	poles, yax, yx, ok := eigenvalueRoundingTerms(a, n)
	if !ok {
		return false, fmt.Errorf("closed-loop poles: %w", ErrSchurFailed)
	}
	continuous := s.model.IsContinuous()
	for k, p := range poles {
		if yax[k] > 0 && !poleInsideStabilityBoundary(p, continuous, 4*float64(n)*eps()*yax[k]/yx[k]) {
			return false, nil
		}
	}
	return pidPolesStable(poles, continuous), nil
}

func pidPolesStable(poles []complex128, continuous bool) bool {
	return !slices.ContainsFunc(poles, func(p complex128) bool {
		return cmplx.IsNaN(p) || !poleInsideStabilityBoundary(p, continuous, poleStabilityTolerance(p))
	})
}

// pidLoopMatrix returns the state matrix of the negative feedback loop of the
// explicit delay-free SISO plant and c. The controller is kd·λ + d2 plus
// first-order modes c2/(λ−a2), λ = s or z, with kd ≠ 0 only for an ideal
// derivative. ok is false for an algebraic loop.
func pidLoopMatrix(plant *System, c *PID2) (a *mat.Dense, ok bool) {
	d2, kd := c.Kp, 0.0
	var a2, c2 [2]float64
	n2 := 0
	mode := func(pole, residue float64) {
		a2[n2], c2[n2] = pole, residue
		n2++
	}
	if c.Ki != 0 {
		if c.Dt == 0 {
			mode(0, c.Ki)
		} else {
			mode(1, c.Ki*c.Dt)
			d2 += c.Ki * c.Dt * pidFormulaWeight(c.IFormula)
		}
	}
	if c.Kd != 0 {
		step, q, unit := 1.0, c.Tf, 0.0
		if c.Dt > 0 {
			step, q, unit = c.Dt, c.Tf+c.Dt*pidFormulaWeight(c.DFormula), 1
		}
		if q == 0 {
			kd = c.Kd / step
			d2 -= unit * kd
		} else {
			mode(unit-step/q, -c.Kd/q*(step/q))
			d2 += c.Kd / q
		}
	}
	n1, _, _ := plant.Dims()
	d := plant.D.At(0, 0)
	n, cb := n1+n2, 0.0
	for i := range n1 {
		cb += plant.C.At(0, i) * plant.B.At(i, 0)
	}
	// u = −g·[x; ξ]/den, or λu for an ideal derivative on a biproper plant.
	den, order := 1+d2*d+kd*cb, n
	if kd != 0 && d != 0 {
		den, order = kd*d, n+1
	}
	if math.Abs(den) <= 0x1p-50 {
		return nil, false
	}
	if order == 0 {
		return &mat.Dense{}, true
	}
	g := make([]float64, order)
	for j := range n1 {
		ca := 0.0
		if kd != 0 {
			for i := range n1 {
				ca += plant.C.At(0, i) * plant.A.At(i, j)
			}
		}
		g[j] = -(d2*plant.C.At(0, j) + kd*ca) / den
	}
	for j := range n2 {
		g[n1+j] = -c2[j] / den
	}
	if order > n {
		g[n] = -(1 + d2*d + kd*cb) / den
	}
	a = mat.NewDense(order, order, nil)
	in := func(i int) float64 {
		if i < n1 {
			return plant.B.At(i, 0)
		}
		return d
	}
	for i := range n {
		row := a.RawRowView(i)
		if i < n1 {
			copy(row, plant.A.RawRowView(i))
		} else {
			for j := range n1 {
				row[j] = plant.C.At(0, j)
			}
			row[i] = a2[i-n1]
		}
		if order > n {
			row[n] = in(i)
			continue
		}
		for j, v := range g {
			row[j] += in(i) * v
		}
	}
	if order > n {
		copy(a.RawRowView(n), g)
	}
	return a, true
}

func pidFeedbackController(c *PID2) *PID {
	return &PID{Kp: c.Kp, Ki: c.Ki, Kd: c.Kd, Tf: c.Tf, Dt: c.Dt, IFormula: c.IFormula, DFormula: c.DFormula}
}
