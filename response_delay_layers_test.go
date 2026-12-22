package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStiffDelayLayersWithShifts(t *testing.T) {
	const rate, tau, beta = 16384., .25, .5
	dense := func(a, b, c, d float64) *mat.Dense { return mat.NewDense(2, 2, []float64{a, b, c, d}) }
	// Premultiply two independent equations by [1 1/4; -1/2 1].
	// Store the state in coordinates where the slow and fast components
	// are x[0]-x[1] and x[0]+x[1]. Only the fast component feeds the delay.
	mix := func(a *mat.Dense) *mat.Dense {
		var v mat.Dense
		v.Mul(a, dense(1, -1, 1, 1))
		return &v
	}
	a := dense(-1, -.25, .5, -1)
	e := dense(1, .25/rate, -.5, 1/rate)
	b := dense(1.5, -1.75, 1.5, 2)
	c := dense(1, 2, -.5, .25)
	d := dense(.125, -.375, .25, 0)
	sys, err := NewDescriptor(mix(a), b, mix(c), d, mix(e), 0)
	if err != nil {
		t.Fatal(err)
	}
	f := mat.NewDense(2, 1, []float64{.25 * beta, beta})
	g := mat.NewDense(1, 2, []float64{1, 1})
	h := mat.NewDense(2, 1, []float64{.75, -.5})
	j := mat.NewDense(1, 2, []float64{.25, -.125})
	if err := sys.SetInternalDelay([]float64{tau}, f, g, h, j, mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	sys.InputDelay = []float64{.2, 0}
	sys.OutputDelay = []float64{.1, 0}
	step, err := Step(sys, 120)
	if err != nil {
		t.Fatal(err)
	}
	initial, err := Initial(sys, mat.NewVecDense(2, []float64{.125, -.875}), 120)
	if err != nil {
		t.Fatal(err)
	}

	// In wave k the initial response is exp(-z) z^k/k!, z=rate*(t-k*tau).
	// The step integrates it. Terms past k=55 weigh less than 3e-17.
	wave := func(tm float64) (float64, float64) {
		var forced, free float64
		weight := 1.
		for k := range 56 {
			u := tm - float64(k)*tau
			if u < -1e-12 {
				break
			}
			z := rate * math.Max(0, u)
			term := math.Exp(-z)
			sum := term
			for l := 1; l <= k; l++ {
				term *= z / float64(l)
				sum += term
			}
			forced += weight * (1 - sum)
			free += weight * term
			weight *= beta
		}
		return forced, free
	}
	for input := -1; input < 2; input++ {
		resp := step
		if input < 0 {
			resp = initial
		}
		if len(resp.T) != 100001 || math.Abs(resp.T[100000]-120) > 1e-12 {
			t.Fatalf("grid size %d", len(resp.T))
		}
		for output := range 2 {
			shift := sys.OutputDelay[output]
			if input >= 0 {
				shift += sys.InputDelay[input]
			}
			for k, v := range resp.T {
				tm := v - shift
				if k%503 != 0 && k != 100000 && math.Abs(math.Remainder(tm, tau)) > 2*resp.T[1] {
					continue
				}
				want := 0.
				if tm >= -1e-12 {
					forced, free := wave(tm)
					prev, last := wave(tm - tau)
					slow, fast, delay, direct := math.Exp(-tm), -.75*free, -.75*last, 0.
					if input >= 0 {
						drive := [2]float64{2, 1}[input]
						push := j.At(0, input)
						prev2, _ := wave(tm - 2*tau)
						slow = -math.Expm1(-tm) * [2]float64{1, -2}[input]
						fast = drive*forced + beta*push*prev
						delay = drive*prev + beta*push*prev2
						if tm >= tau-1e-12 {
							delay += push
						}
						direct = d.At(output, input)
					}
					want = c.At(output, 0)*slow + c.At(output, 1)*fast + h.At(output, 0)*delay + direct
				}
				got := resp.Y.At(2*max(0, input)+output, k)
				if !(math.Abs(got-want) <= 1e-9*math.Max(1, math.Abs(want))) {
					t.Fatalf("input %d output %d t %.17g: got %.17g want %.17g", input, output, v, got, want)
				}
			}
		}
	}
}

func TestGrowingFeedbackPulse(t *testing.T) {
	const rate, tau, gain = 6400., .3137, 1.18
	s, err := NewFromSlices(1, 1, 1, []float64{-rate}, []float64{rate}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	scalar := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	if err := s.SetInternalDelay([]float64{tau}, scalar(gain*rate), scalar(1), scalar(0), scalar(0), scalar(0)); err != nil {
		t.Fatal(err)
	}
	s.InputDelay = []float64{.13331}
	s.OutputDelay = []float64{.09281}
	step, err := Step(s, 120)
	if err != nil {
		t.Fatal(err)
	}
	initial, err := Initial(s, mat.NewVecDense(1, []float64{1}), 120)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []*TimeResponse{step, initial} {
		if len(r.T) != 100001 || r.T[1] != .0012 {
			t.Fatal("grid changed")
		}
		shift := s.OutputDelay[0]
		if r == step {
			shift += s.InputDelay[0]
		}
		// Each feedback traversal adds a delayed exponential convolution.
		// Wave j of the free response peaks j/rate after its delay.
		for _, j := range []int{1, 17, 193, 381} {
			middle := int(math.Round((shift + float64(j)*(tau+1/rate)) / r.T[1]))
			for k := middle - 4; k <= middle+4; k++ {
				tm := r.T[k] - shift
				power, want := 1., 0.
				for l := 0; float64(l)*tau <= tm; l++ {
					z := rate * (tm - float64(l)*tau)
					term := math.Exp(-z)
					sum := term
					for a := 1; a <= l; a++ {
						term *= z / float64(a)
						sum += term
					}
					if r == step {
						want += power * (1 - sum)
					} else {
						want += power * term
					}
					power *= gain
				}
				got := r.Y.At(0, k)
				if !(math.Abs(got-want) <= 1e-8*math.Max(1, math.Abs(want))) {
					t.Errorf("step=%t wave %d at %.7g: got %.12g want %.12g", r == step, j, r.T[k], got, want)
					break
				}
			}
		}
	}
}
