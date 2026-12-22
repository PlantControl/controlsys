package controlsys

import (
	"context"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// With w=(1,1,0), Aw=-7w, Ew=15w and B=15w. This keeps the state in
// a scalar subspace even when E⁻¹A rounds away much of the slow rate.
func separatedTimePlant(t *testing.T, b, m float64) *System {
	t.Helper()
	plant, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-7 - m, m, 1 - m, m, -7 - m, m, -m, m, -7 - m}),
		mat.NewDense(3, 1, []float64{15, 15, 0}),
		mat.NewDense(1, 3, []float64{1, 0, 0}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(3, 3, []float64{15 - b, b, -b, b, 15 - b, b, -b, b, 15 - b}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return plant
}

func TestTimeFoldSeparatedMode(t *testing.T) {
	plant := separatedTimePlant(t, 5-0x1p-8, 0x1p26)
	const alpha = 7. / 15
	const tau = .27
	const end = .5
	const gain = .25
	x0 := mat.NewVecDense(3, []float64{1, 1, 0})
	ts := make([]float64, 21)
	u := mat.NewDense(len(ts), 1, nil)
	for i := range ts {
		ts[i] = float64(i) / 40
		u.Set(i, 0, 1)
	}
	for _, path := range []string{"plain", "input", "feedback"} {
		sys := plant.Copy()
		switch path {
		case "input":
			sys.InputDelay = []float64{tau}
		case "feedback":
			delayed := mat.DenseCopyOf(sys.B)
			delayed.Scale(gain, delayed)
			err := sys.SetInternalDelay([]float64{tau}, delayed, denseCopy(sys.C), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
			if err != nil {
				t.Fatal(err)
			}
		}
		check := func(api string, resp *TimeResponse, err error) {
			t.Helper()
			if err != nil {
				t.Errorf("%s %s: %v", path, api, err)
			}
			if resp == nil || len(resp.T) == 0 || resp.Y == nil {
				t.Fatalf("%s %s returned no samples", path, api)
			}
			for k, at := range resp.T {
				lag := at - tau
				drive := at
				if path == "input" {
					drive = max(0, lag)
				}
				step := -math.Expm1(-alpha*drive) / alpha
				initial := math.Exp(-alpha * at)
				pulse := math.Exp(-alpha * drive)
				if path == "input" && lag < 0 {
					pulse = 0
				}
				if path == "feedback" && lag > 0 {
					h := math.Exp(-alpha * lag)
					initial += gain * lag * h
					pulse = initial
					step += gain * (-math.Expm1(-alpha*lag)/alpha - lag*h) / alpha
				}
				var want float64
				switch api {
				case "Step", "Lsim":
					want = step
				case "Impulse":
					want = pulse
				case "Initial":
					want = initial
				case "LsimX0":
					want = step + initial
				}
				if y := resp.Y.At(0, k); !(math.Abs(y-want) <= 1e-8) {
					t.Errorf("%s %s at %g: got %.15g, want %.15g", path, api, at, y, want)
					break
				}
			}
		}
		r, e := Step(sys, end)
		check("Step", r, e)
		r, e = Initial(sys, x0, end)
		check("Initial", r, e)
		r, e = Impulse(sys, end)
		check("Impulse", r, e)
		r, e = Lsim(sys, u, ts, nil)
		check("Lsim", r, e)
		r, e = Lsim(sys, u, ts, x0)
		check("LsimX0", r, e)
	}
}

// The method of steps gives the fundamental solution on each interval
// as a finite sum of delayed exponentials times powers of elapsed time.
// Integrating each term gives the step response.
func delayedScalarResponse(at, alpha, tau, gain float64) (free, step float64) {
	scale := 1.
	for k := 0; at >= 0; k, at = k+1, at-tau {
		term, sum := 1., 1.
		for j := 1; j <= k; j++ {
			term *= alpha * at / float64(j)
			sum += term
		}
		decay := math.Exp(-alpha * at)
		free += scale * term * decay
		step += scale * (1 - sum*decay) / alpha
		scale *= gain / alpha
	}
	return free, step
}

func TestTimeFoldRepeatedFeedback(t *testing.T) {
	const alpha = 7. / 15
	const tau = .926
	const gain = .25
	const inner = .2
	const outer = .5
	sys := separatedTimePlant(t, 5-0x1p-4, 0x1p25)
	b2 := denseCopy(sys.B)
	b2.Scale(gain, b2)
	if err := sys.SetInternalDelay([]float64{tau}, b2, denseCopy(sys.C), mat.NewDense(1, 1, []float64{outer}), mat.NewDense(1, 1, []float64{inner}), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}

	drive := func(at float64) float64 {
		if at < 0 {
			return 0
		}
		if at < 4 {
			return 1
		}
		return -.5
	}
	forced := func(at float64) float64 {
		_, start := delayedScalarResponse(at, alpha, tau, gain)
		_, change := delayedScalarResponse(at-4, alpha, tau, gain)
		return start - 1.5*change
	}
	state := func(at float64) float64 {
		free, _ := delayedScalarResponse(at, alpha, tau, gain)
		return free + forced(at) + gain*inner*forced(at-tau)
	}
	tt := make([]float64, 13)
	u := mat.NewDense(len(tt), 1, nil)
	for k := range tt {
		tt[k] = float64(k)
		u.Set(k, 0, drive(tt[k]))
	}
	r, err := Lsim(sys, u, tt, mat.NewVecDense(3, []float64{1, 1, 0}))
	if err != nil {
		t.Fatal(err)
	}
	for k, at := range tt {
		want := state(at) + outer*(state(at-tau)+inner*drive(at-tau))
		if y := r.Y.At(0, k); !(math.Abs(y-want) <= 1e-8) {
			t.Errorf("at %g: got %.15g, want %.15g", at, y, want)
		}
	}
}

func TestTimeFoldCompleteDelayChain(t *testing.T) {
	const f = 0x1p32
	const gain = .25
	const tau = 1.18
	const dt = 6e-5
	sys, err := New(
		mat.NewDense(4, 4, []float64{-1, 0, 0, 0, 0, -2, 0, 0, 0, 0, -f, 4 * f, 0, 0, 0, -2 * f}),
		mat.NewDense(4, 1, []float64{1, 0, 0, 0}),
		mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	b2 := mat.NewDense(4, 1, []float64{gain, 0, 0, 0})
	if err := sys.SetInternalDelay([]float64{tau}, b2, denseCopy(sys.C), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	// The fast pair makes the norm bound inconclusive. Five delayed
	// terms contribute and their entire chain fits.
	tt := make([]float64, 100001)
	for k := range tt {
		tt[k] = float64(k) * dt
	}
	ys, ok, err := delayChainStandardResponse(context.Background(), sys, tt, dt, stepResponse)
	if err != nil || !ok {
		t.Fatalf("step chain: ok=%v, err=%v", ok, err)
	}
	x0 := mat.NewVecDense(4, []float64{1, 0, 0, 0})
	yf, ok, err := delayChainForcedResponse(context.Background(), sys, x0, nil, dt, len(tt))
	if err != nil || !ok {
		t.Fatalf("free response: ok=%v, err=%v", ok, err)
	}
	for _, k := range []int{0, 1, 19666, 19667, 25000, 50000, 75000, 100000} {
		free, step := delayedScalarResponse(tt[k], 1, tau, gain)
		if y := ys.At(0, k); !(math.Abs(y-step) <= 1e-8) {
			t.Errorf("step at %g: got %.15g, want %.15g", tt[k], y, step)
		}
		if y := yf.At(0, k); !(math.Abs(y-free) <= 1e-8) {
			t.Errorf("free at %g: got %.15g, want %.15g", tt[k], y, free)
		}
	}
}

func TestTimeFoldAlignedOutput(t *testing.T) {
	const dt = .1
	const rate = 0x1p52
	s, err := New(mat.NewDense(1, 1, []float64{-rate}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	x := mat.NewVecDense(1, []float64{1})
	ts := make([]float64, 6)
	for i := range ts {
		ts[i] = float64(i) * dt
	}
	u := mat.NewDense(len(ts), 1, nil)
	for _, tc := range []struct{ tau, arrival float64 }{{.3, 1}, {math.Nextafter(.3, 0), 1}, {.3 - 1e-6, 0}} {
		tau := tc.tau
		s.OutputDelay = []float64{tau}
		r, err := Lsim(s, u, ts, x)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range r.Y.RawRowView(0) {
			want := 0.
			if i == 3 {
				want = tc.arrival
			}
			if v != want {
				t.Errorf("tau=%g k=%d: got %g, want %g", tau, i, v, want)
			}
		}
	}
}

// A = E·F and B = -A·e₁ with F = [-1-k,k; 2k,-1-2k]. The slow
// input is bounded even though both entries of B grow with k.
func TestTimeFoldSmallDrive(t *testing.T) {
	const k = 0x1p43
	s, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-k - 3, k - 1, 5*k - 1, -5*k - 3}),
		mat.NewDense(2, 1, []float64{k + 3, 1 - 5*k}),
		mat.NewDense(1, 2, []float64{0, 1}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{3, 1, 1, 3}), 0)
	if err != nil {
		t.Fatal(err)
	}
	ts := []float64{0, .125, .25, .375, .5}
	u := mat.NewDense(len(ts), 1, []float64{1, 1, 1, 1, 1})
	r, err := Lsim(s, u, ts, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range ts {
		want := 2. / 3 * (math.Exp(-(1+3*k)*x) - math.Exp(-x))
		if v := r.Y.At(0, i); !(math.Abs(v-want) <= 1e-10) {
			t.Errorf("sample %d = %g, want %g", i, v, want)
		}
	}
}

// Both the input and initial state excite just w = (1,1) with
// Aw = −Ew. Rounding the slow eigenvector before multiplying by C
// amplifies one ulp of error by k.
func TestTimeFoldSmallOutput(t *testing.T) {
	for _, tc := range []struct {
		e    []float64
		k, r float64
	}{
		{[]float64{3, 1, 1, 3}, 0x1p42, 2},
		{[]float64{19, 23, 14, 17}, 0x1p44, 3},
		{[]float64{19, 23, 14, 17}, 0x1p25, .5},
	} {
		a, b, c, d := tc.e[0], tc.e[1], tc.e[2], tc.e[3]
		k, r := tc.k, tc.r
		x, y := k*(b*r-a), k*(d*r-c)
		sys, err := NewDescriptor(
			mat.NewDense(2, 2, []float64{x - a, -x - b, y - c, -y - d}),
			mat.NewDense(2, 1, []float64{a + b, c + d}),
			mat.NewDense(1, 2, []float64{k, 1 - k}),
			mat.NewDense(1, 1, nil), mat.NewDense(2, 2, tc.e), 0)
		if err != nil {
			t.Fatal(err)
		}
		ts := []float64{0, .125, .25, .375, .5}
		for _, free := range []bool{false, true} {
			u := mat.NewDense(len(ts), 1, nil)
			var x0 *mat.VecDense
			if free {
				x0 = mat.NewVecDense(2, []float64{1, 1})
			} else {
				for j := range ts {
					u.Set(j, 0, 1)
				}
			}
			resp, err := Lsim(sys, u, ts, x0)
			if err != nil {
				t.Fatal(err)
			}
			for j, z := range ts {
				want := -math.Expm1(-z)
				if free {
					want = math.Exp(-z)
				}
				if got := resp.Y.At(0, j); !(math.Abs(got-want) <= 1e-10) {
					t.Errorf("k=%g free=%v t=%g got %g, want %g", k, free, z, got, want)
					break
				}
			}
		}
	}
}
