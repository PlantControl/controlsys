package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestC2DImpulseFractionalStiffMode(t *testing.T) {
	// A(1,1,0) = -E(1,1,0). The fast third state must not change the slow response.
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-2, 1, 1, 1, -2, -1, 1, -1, -0x1p31}),
		mat.NewDense(3, 1, []float64{1, 1, 0}),
		mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, nil),
		mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 0x1p-18}), 0)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(1, 12, nil)
	u.Set(0, 0, 1)
	for _, location := range []string{"input", "output", "path", "combined"} {
		src := sys.Copy()
		switch location {
		case "input":
			err = src.SetInputDelay([]float64{1.21})
		case "output":
			err = src.SetOutputDelay([]float64{1.21})
		case "path":
			src.Delay = mat.NewDense(1, 1, []float64{1.21})
		case "combined":
			src.InputDelay = []float64{.25}
			src.OutputDelay = []float64{.5}
			src.Delay = mat.NewDense(1, 1, []float64{.46})
		}
		if err != nil {
			t.Fatal(err)
		}
		for _, format := range []C2DDelayModeling{C2DDelayModelingInternal, C2DDelayModelingState} {
			q, err := src.C2D(1, C2DOptions{Method: C2DMethodImpulse, DelayModeling: format})
			if err != nil {
				t.Fatal(err)
			}
			r, err := q.Simulate(u, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			for k := range 12 {
				want := 0.
				if k >= 2 {
					want = math.Exp(1.21 - float64(k))
				}
				if got := r.Y.At(0, k); !(math.Abs(got-want) <= 1e-12) {
					t.Errorf("%s %s sample %d: got %g, want %g", location, format, k, got, want)
					break
				}
			}
		}
	}
}

func TestC2DImpulseGrowingBandMode(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(4, 4, []float64{0.7331242473232957, -0.11818691064973202, 0.2986451546505564, -0.9227763826729172,
			-1.3825979935013275, 0.3573788884909509, -0.3927358435757866, -0.15786933456592278,
			-0.2893749365856195, 0.06404082752356717, -0.05605904852612703, -0.3973939736604164,
			-0.23941909715861476, 0.01094724883070114, -0.9610854007818395, -0.11124817159592737}),
		mat.NewDense(4, 1, []float64{-0.15269829722528647,
			-0.4495401114018986,
			2.0017757856447336,
			1.736691605281112}),
		mat.NewDense(1, 4, []float64{0.06478403485590645, 1.001906146433455, 0.36290300164085787, -0.6934172383697834}),
		mat.NewDense(1, 1, []float64{0.7363747485981543}),
		mat.NewDense(4, 4, []float64{0.09958891131195233, 0.7255146104292749, 0.42159589364645406, -0.18328766818731135,
			0.07396998910125932, -0.14896797580459123, -0.22564575187011313, 0.3589511554309097,
			0.09360211821172654, 0.18781852593559725, -0.25952088683314284, 0.6061584667591196,
			-0.3837463126179669, -0.07069408748075341, -0.31408924816751477, 0.041467006364518014}), 0)
	if err != nil {
		t.Fatal(err)
	}
	opt := C2DOptions{Method: C2DMethodImpulse}
	q, err := sys.C2D(1, opt)
	if err != nil {
		t.Fatal(err)
	}
	mapped, g, err := sys.C2DMap(1, opt)
	if err != nil || g == nil || mapped == nil || !bitsEqualSystem(q, mapped) {
		t.Fatalf("inconsistent impulse map: %v", err)
	}
	// C exp(k E⁻¹A) E⁻¹B from the stored matrices at 96 and 144 decimal digits.
	want := []float64{20561.620869757047, 2.313363239092689e+31, -4.168768666118427e+59, -2.2507008714919707e+87, 1.28236922250455e+114, 6.096718728362232e+142, 2.1347122297954443e+170, -6.529522325032708e+197, -7.920024560350461e+225, -1.5671401857170332e+253, 1.3333903789734274e+281}
	v := mat.DenseCopyOf(q.B)
	for k, h := range want {
		got := q.D.At(0, 0)
		if k > 0 {
			if k > 1 {
				v.Mul(q.A, v)
			}
			got = mat.Dot(q.C.RowView(0), v.ColView(0))
		}
		if !(math.Abs(got-h) <= 1e-7*math.Abs(h)) {
			t.Fatalf("sample %d: got %.17g, want %.17g", k, got, h)
		}
	}
}

func TestC2DImpulseRotatedSlowModes(t *testing.T) {
	// v = (1,-1,1), E = 15 I - (5-q) vvᵀ, A = -7 I - m vvᵀ.
	// Both inputs lie in v⊥ where the pole is -7/15. Rounding E⁻¹A
	// before exponentiation perturbs this pole in the low bits of m/q.
	const b = 5 - 0x1p-14
	const m = 0x1p29
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-7 - m, m, -m, m, -7 - m, m, -m, m, -7 - m}),
		mat.NewDense(3, 2, []float64{15, 15, 15, 0, 0, -15}),
		mat.NewDense(2, 3, []float64{1, 0, 0, 0, 1, 2}),
		mat.NewDense(2, 2, nil),
		mat.NewDense(3, 3, []float64{15 - b, b, -b, b, 15 - b, b, -b, b, 15 - b}), 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, delayed := range []bool{false, true} {
		src := sys.Copy()
		if delayed {
			src.InputDelay = []float64{.5, .25}
			src.OutputDelay = []float64{.875, .25}
			src.Delay = mat.NewDense(2, 2, []float64{0, .125, .25, .25})
		}
		opts := C2DOptions{Method: C2DMethodImpulse}
		disc, err := src.C2D(1, opts)
		if err != nil {
			t.Fatal(err)
		}
		if !delayed {
			mapped, g, err := src.C2DMap(1, opts)
			if err != nil || mapped == nil || g == nil || !bitsEqualSystem(disc, mapped) {
				t.Fatalf("map: %v", err)
			}
			for i := range 3 {
				for j := range 5 {
					want := 0.
					if i == j {
						want = 1
					}
					if g.At(i, j) != want {
						t.Fatalf("map [%d,%d] = %g", i, j, g.At(i, j))
					}
				}
			}
		}
		for j := range 2 {
			u := mat.NewDense(2, 11, nil)
			u.Set(j, 0, 1)
			got, err := disc.Simulate(u, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i := range 2 {
				tau := 0.
				if delayed {
					tau = []float64{1.375, 1.25, 1, .75}[2*i+j]
				}
				for k := range 11 {
					want := 0.
					if x := float64(k) - tau; x >= 0 {
						want = []float64{1, 1, 1, -2}[2*i+j] * math.Exp(-7*x/15)
					}
					if y := got.Y.At(i, k); !(math.Abs(y-want) < 1e-11) {
						t.Fatalf("delay %g channel %d,%d at %d: got %g want %g", tau, i, j, k, y, want)
					}
				}
			}
		}
	}
}

func TestC2DImpulseAlignedTotalDelay(t *testing.T) {
	// The two fractional delays add to three sample periods. Subtracting
	// rounded times here can advance a fast mode by a quarter time constant.
	sys, err := New(mat.NewDense(1, 1, []float64{-0x1p52}),
		mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	const dt = .1
	u := mat.NewDense(1, 6, nil)
	u.Set(0, 0, 1)
	for _, side := range []float64{.15, math.Nextafter(.15, 1), math.Nextafter(.15, 0)} {
		for _, combined := range []bool{false, true} {
			q := sys.Copy()
			q.InputDelay = []float64{side + .15}
			if combined {
				q.InputDelay = []float64{side}
				q.OutputDelay = []float64{.15}
			}
			for _, mode := range []C2DDelayModeling{C2DDelayModelingInternal, C2DDelayModelingState} {
				disc, err := q.C2D(dt, C2DOptions{Method: C2DMethodImpulse, DelayModeling: mode})
				if err != nil {
					t.Fatal(err)
				}
				r, err := disc.Simulate(u, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				for k := range 6 {
					want := 0.
					if k == 3 {
						want = dt
					}
					if got := r.Y.At(0, k); got != want {
						t.Errorf("%s combined %t input %.17g sample %d: got %.17g want %g", mode, combined, side, k, got, want)
					}
				}
			}
		}
	}
}
