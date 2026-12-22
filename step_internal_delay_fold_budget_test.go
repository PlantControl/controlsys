package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStepInternalDelayStiffDescriptorOverChainBudget(t *testing.T) {
	const tf = 120
	sys := stiffQZFoldCases[0].system(t)
	step, err := Step(sys, tf)
	if err != nil {
		t.Fatal(err)
	}
	initial, err := Initial(sys, mat.NewVecDense(3, []float64{.7, -.4, 1.1}), tf)
	if err != nil {
		t.Fatal(err)
	}
	if len(step.T) != 100001 || len(initial.T) != 100001 || step.T[1] != tf/100000. || initial.T[1] != step.T[1] {
		t.Fatal("response grid changed")
	}
	// Invert the Laplace transform of each delay wave by partial
	// fractions at 94 and 142 digits. At the jump take the right limit.
	for _, ref := range []struct {
		k             int
		step, initial float64
	}{
		{1, 1.1667807174326068, -.2387452354475967},
		{249, .9583707750600359, .008252566970506168},
		{250, .9909026247765315, -.08823043052804398},
		{251, -.2637799363757359, .5688439802537979},
		{501, .8272003259094731, -.10158007741452715},
		{1058, .594374346956101, -.014385271458307817},
	} {
		x, y := step.Y.At(0, ref.k), initial.Y.At(0, ref.k)
		if !(math.Abs(x-ref.step) <= 1e-10 && math.Abs(y-ref.initial) <= 1e-10) {
			t.Errorf("sample %d: Step %.15g Initial %.15g, want %.15g %.15g", ref.k, x, y, ref.step, ref.initial)
		}
	}
}

// Over 20000 delay intervals the chain and collocation both exceed
// the work limit. Step and Initial must use the ZOH discretization of
// the generalized Schur parts, with the hold gate's verdict.
func TestStepInternalDelayStiffDescriptorKeepsPartsWhenFoldChainOverBudget(t *testing.T) {
	const tf = 6000
	tc := stiffQZFoldCases[0]
	if tc.seed != 50 {
		t.Fatalf("stiffQZFoldCases[0] is seed %d, want 50", tc.seed)
	}
	sys := tc.system(t)
	x0 := mat.NewVecDense(tc.n, []float64{0.7, -0.4, 1.1})

	form, err := sys.zeroStateResponseForm()
	zs := form.sys
	if err != nil {
		t.Fatal(err)
	}
	explicit, tau, ok := delayChainModel(zs)
	if !ok {
		t.Fatal("fold outside the delay chain class")
	}
	tg, dt, err := newTimeResponsePlanner(zs).grid(tf, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := newDelayChain(explicit, tau, []int{0}, dt, len(tg), delayShiftCount(zs)); ok {
		t.Fatal("Step: fold chain within budget")
	}
	sim, _, _, err := sys.timeResponseForm(x0)
	if err != nil {
		t.Fatal(err)
	}
	free := sim.Copy()
	free.InputDelay, free.Delay = nil, nil
	explicit, tau, _ = delayChainModel(free)
	tg, dt, err = newTimeResponsePlanner(free).grid(tf, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := newDelayChain(explicit, tau, nil, dt, len(tg), delayShiftCount(free)); ok {
		t.Fatal("Initial: fold chain within budget")
	}

	ex, ok := stiffLFTExplicit(sys)
	if !ok {
		t.Fatal("stiffLFTExplicit: no split")
	}
	plan, err := prepareAutoTimeResponse(ex, tf, 0)
	if err != nil {
		t.Fatal(err)
	}
	want, err := plan.allInputResponse(t.Context(), stepResponse)
	if err != nil {
		t.Fatal(err)
	}
	st, err := Step(sys, tf)
	requireStiffLFTResponse(t, "Step", st, err, false)
	if len(st.T) != len(want.T) || !mat.Equal(st.Y, want.Y) {
		t.Error("Step is not the ZOH step response of the parts")
	}

	exi, xt, ok := stiffLFTExplicitState(sys, x0)
	if !ok {
		t.Fatal("stiffLFTExplicitState: no split")
	}
	simi, simX0, _, err := exi.timeResponseForm(xt)
	if err != nil {
		t.Fatal(err)
	}
	freei := simi.Copy()
	freei.InputDelay, freei.Delay = nil, nil
	plani, err := prepareAutoTimeResponse(freei, tf, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, m, _ := plani.sim.Dims()
	u := mat.NewDense(m, plani.steps, nil)
	resp, err := plani.sim.simulate(t.Context(), u, simX0, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Simulate can rescale a decaying tail after a subnormal product.
	// Initial uses the unscaled recurrence of the discretized parts.
	trial, err := plani.sim.Simulate(u, simX0, nil)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatal(err)
	}
	if trial == nil || trial.Y == nil || !allFiniteDense(trial.Y) || !mat.EqualApprox(trial.Y, resp.Y, 1e-12) {
		t.Fatalf("Simulate disagrees with the parts: %v", err)
	}
	wanti := plani.response(resp.Y)
	in, err := Initial(sys, x0, tf)
	requireStiffLFTResponse(t, "Initial", in, err, false)
	if len(in.T) != len(wanti.T) || !mat.Equal(in.Y, wanti.Y) {
		t.Error("Initial is not the ZOH free response of the parts")
	}
}
