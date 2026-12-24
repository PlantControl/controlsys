package controlsys

import (
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDelayFeedbackHorizon(t *testing.T) {
	const kp, ki = .09725398852603483, .15722870877128942
	s, err := NewFromSlices(2, 1, 1, []float64{-.1, 0, .065, 0}, []float64{0, 0}, []float64{kp, ki}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	err = s.SetInternalDelay([]float64{5}, mat.NewDense(2, 1, []float64{1, 0}), mat.NewDense(1, 2, []float64{-kp, -ki}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil))
	if err != nil {
		t.Fatal(err)
	}
	// Invert the first delayed powers of −(.09725… s + .065 ki)/(s(s+.1)) by partial fractions.
	for _, count := range []int{401, 501} {
		grid := make([]float64, count)
		u := mat.NewDense(count, 1, nil)
		for i := range grid {
			grid[i] = float64(i)
			u.Set(i, 0, 1)
		}
		resp, err := Lsim(s, u, grid, nil)
		if err != nil {
			t.Fatal(err)
		}
		y := resp.Y.RawRowView(0)
		if peak := slices.Max(y); peak != y[24] || !(math.Abs(peak-1.054565626298593) < 1e-11) {
			t.Errorf("Lsim, %d samples: peak %.17g at 24 s %.17g", count, peak, y[24])
		}
	}
	for _, end := range []float64{3600, 86400} {
		resp, err := Step(s, end)
		if err != nil {
			t.Fatal(err)
		}
		y := resp.Y.RawRowView(0)
		if got, final := slices.Max(y), y[len(y)-1]; math.Abs(got-1.0546) > 1e-4 || math.Abs(final-1) > 1e-9 {
			t.Errorf("Step to %g s: peak %.17g, final %.17g", end, got, final)
		}
	}
}

func TestDelayFeedbackLaterTerms(t *testing.T) {
	s, err := NewFromSlices(1, 1, 1, []float64{-100}, []float64{0}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	d := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := s.SetInternalDelay([]float64{.01}, d(99.5), d(1), d(0), d(0), d(0)); err != nil {
		t.Fatal(err)
	}
	// At t=1, sum exp(-100v)(99.5v)^j/j! with v=1−.01j. The fourth term is tiny.
	for _, count := range []int{3, 1001} {
		grid := make([]float64, count)
		for i := range grid {
			grid[i] = float64(i)
		}
		resp, err := Lsim(s, mat.NewDense(count, 1, nil), grid, mat.NewVecDense(1, []float64{1}))
		if err != nil {
			t.Fatal(err)
		}
		if got := resp.Y.At(0, 1); !(math.Abs(got-.38970546757666685) < 1e-11) {
			t.Errorf("Lsim, %d samples: y(1) %.17g", count, got)
		}
	}
}

func TestDelayHistoryInputChanges(t *testing.T) {
	const count = 513
	const dt = .25
	grid := make([]float64, count)
	u := mat.NewDense(count, 1, nil)
	for i := range grid {
		grid[i] = float64(i) * dt
		u.Set(i, 0, float64((i*5)%7-3)/4)
	}
	for _, tau := range []float64{.0625, .625} {
		s, err := NewFromSlices(1, 1, 1, []float64{0}, []float64{1.5}, []float64{.75}, []float64{.375}, 0)
		if err != nil {
			t.Fatal(err)
		}
		d := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
		if err := s.SetInternalDelay([]float64{tau}, d(1), d(-.25), d(.5), d(.25), d(0)); err != nil {
			t.Fatal(err)
		}
		const x0 = .75
		resp, err := Lsim(s, u, grid, mat.NewVecDense(1, []float64{x0}))
		if err != nil {
			t.Fatal(err)
		}
		// Fundamental solution of x' = −x(t−τ)/4 and its integral on each interval.
		kernel := func(time float64, integrate bool) float64 {
			var sum float64
			for j := 0; float64(j)*tau <= time; j++ {
				r := time - float64(j)*tau
				f := 1.
				for i := 1; i <= j; i++ {
					f *= (-.25 * r) / float64(i)
				}
				if integrate {
					f *= r / float64(j+1)
				}
				sum += f
			}
			return sum
		}
		state := func(time float64) (x, input float64) {
			x = x0 * kernel(time, false)
			for k := 0; float64(k)*dt <= time; k++ {
				r := time - float64(k)*dt
				next := u.At(k, 0)
				x += (next - input) * (1.5*kernel(r, true) + .25*kernel(r-tau, true))
				input = next
			}
			return x, input
		}
		for i, tm := range grid[:17] {
			x, v := state(tm)
			xd, vd := state(tm - tau)
			want := .75*x + .375*v + .5*(-.25*xd+.25*vd)
			if got := resp.Y.At(0, i); !(math.Abs(got-want) < 2e-12) {
				t.Fatalf("delay %g at %g: got %.17g want %.17g", tau, tm, got, want)
			}
		}
	}
}

func TestDelayHistoryDescriptor(t *testing.T) {
	// The reference expands the original pencil at 99 and 125 decimal digits.
	r := stiffLFTRow{
		name: "sact/108", n: 5, m: 1, p: 1, tau: .05,
		a:   []float64{-0.05780190530692558, -0.7118596875313676, -0.062390155169128735, 0.5101801639244178, -0.0016056852607376675, 0.8039948410513962, -0.7055517640255184, 1.052244508358628, -0.47951991938383315, 0.8312422777889924, -0.9564474408858691, 0.0894692487777976, 0.07684941051395378, -0.13461824745883114, 0.31402598817026767, -0.015990036289043517, -0.17501537687879642, -1.6630144395902329, 0.23584418229699894, -0.12636017667653332, 0.14296822142292606, 0.6032851880130663, -1.563839195427569, -0.04066400952813733, 0.4663626579844393},
		b:   []float64{0.292645626965543, 1.8086806138883758, 1.6103773001545334, 1.0885162726815822, 0.09180007509658986},
		c:   []float64{-0.768153966336126, -1.998547459287848, 0.6660965628509933, 1.5848260268089114, 0.021942621391597472},
		d:   []float64{0},
		e:   []float64{0.015038150551425686, -0.00037916284190535305, 0.04756129890212405, -0.004726563183703491, -0.020705913541872057, 0.1631294434933611, 0.2708114246641658, -0.2648318497170892, 0.4000811711140279, -0.6283870847898518, 0.18653160373224936, 0.1356166954167812, 0.1920385627282366, 0.17185641525034978, -0.4628186843485437, 0.09917167086562782, -0.09715528349820066, 0.583730284299094, -0.1864958688875428, 0.0024800390648459093, 0.20002786553877575, -0.011990594661144062, 0.6538018920705396, -0.07413894132801052, -0.2651949272165779},
		b2:  []float64{0.03940146792169652, 0.3670111317367446, 0.7652068201463413, 0.013863959615972588, 0.3167309014558606},
		c2:  []float64{-0.21974628897311357, -0.22949046543461038, -0.5138446666872681, 0.2225802283849139, -0.49382607500933007},
		d12: []float64{0.3},
		d21: []float64{0},
		x0:  []float64{-1.031727732409553, 0.4646068734234654, -0.1951207191571802, 0.9296437471845858, 0.1485805962979167},
	}
	sys := r.system(t)
	tt := make([]float64, 101)
	u := mat.NewDense(len(tt), 1, nil)
	for i := range tt {
		tt[i] = .01 * float64(i)
		u.Set(i, 0, 1)
	}
	idx := []int{0, 1, 4, 5, 6, 8, 10, 11, 15, 25, 51, 79, 99, 100}
	for _, tc := range []struct {
		name string
		x0   *mat.VecDense
		want []float64
	}{
		{"forced", nil, []float64{0, 0.028218021904594416, 0.01276304299203745, 0.007746293097573113, -0.05061228136291186, -0.05861077603609636, -0.06632688695904665, -0.06964911845914822, -0.0843526763584235, -0.11707440704022876, -0.1818474015995201, -0.23026971175223704, -0.25640550330994694, -0.2575738722857156}},
		{"mixed", mat.NewVecDense(r.n, r.x0), []float64{1.2106014769786242, -0.20171205742976778, -0.19930220524059558, -0.09249265159929516, -0.2364952453689309, -0.2349256981633529, -0.23357283927223685, -0.23266107833352725, -0.23096549027656166, -0.22960217754681814, -0.2386304564731719, -0.25771809294126724, -0.27289299269107115, -0.2736508903579931}},
	} {
		y, err := Lsim(sys, u, tt, tc.x0)
		requireStiffLFTResponse(t, tc.name, y, err, false)
		if rel := stiffLFTRowRel(t, tc.name, y, idx, tc.want); !(rel <= 1e-7) {
			t.Errorf("%s relative error %g", tc.name, rel)
		}
	}
}

func TestDelayHistoryInputDecay(t *testing.T) {
	const h = 0x1p80
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{h}, []float64{1 / h}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	err = sys.SetInternalDelay([]float64{4}, mat.NewDense(1, 1, []float64{.125}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
	if err != nil {
		t.Fatal(err)
	}
	step, err := Step(sys, 2)
	if err != nil {
		t.Fatal(err)
	}
	forced, err := Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []*TimeResponse{step, forced} {
		for j, s := range r.T {
			want := -math.Expm1(-s)
			if v := r.Y.At(0, j); !(math.Abs(v-want) <= 2e-12) {
				t.Fatalf("before the first delay at %g got %.17g want %.17g", s, v, want)
			}
		}
	}
}

func TestDelayHistoryLargeDrive(t *testing.T) {
	const g = 0x1p-40
	sys, err := NewFromSlices(3, 1, 1, []float64{-1, 0, 0, 0, -1, 0, 0, 0, -1}, []float64{0x1p80, 0, 0}, []float64{0, 0, 1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	b := mat.NewDense(3, 3, []float64{0, 0, 0, g, 0, 0, 0, g, 0})
	c := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1})
	err = sys.SetInternalDelay([]float64{1, 1, 1}, b, c, mat.NewDense(1, 3, nil), mat.NewDense(3, 1, nil), mat.NewDense(3, 3, nil))
	if err != nil {
		t.Fatal(err)
	}
	grid := make([]float64, 65)
	u := mat.NewDense(len(grid), 1, nil)
	for i := range grid {
		grid[i] = float64(i)
		u.Set(i, 0, 1)
	}
	r, err := Lsim(sys, u, grid, nil)
	if err != nil {
		t.Fatal(err)
	}
	// The two delays leave the unit step of 1/(s+1)^3 after t=2.
	for j, s := range grid {
		x := max(0., s-2)
		want := 1 - math.Exp(-x)*(1+x+.5*x*x)
		if y := r.Y.At(0, j); !(math.Abs(y-want) <= 2e-12) {
			t.Fatalf("at t=%g got %.17g want %.17g", s, y, want)
		}
	}
}
