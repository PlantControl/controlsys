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
	resp, err := Step(s, 86400)
	if err != nil {
		t.Fatal(err)
	}
	if got := slices.Max(resp.Y.RawRowView(0)); !(math.Abs(got-1.054611829415967) < 1e-11) {
		t.Errorf("one-day Step peak %.17g", got)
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
	const count = 4097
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

func TestDelayHistoryWeakPath(t *testing.T) {
	const n = 6
	const g = 0x1p-40
	a, x, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	tau := make([]float64, n)
	b2, c2 := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for i := range n {
		a[i*(n+1)] = -1
		tau[i] = 1
		c2.Set(i, i, 1)
		if i > 0 {
			b2.Set(i, i-1, g)
		}
	}
	// Five delayed couplings precede the first nonzero output.
	for _, scale := range []string{"initial", "output", "input", "drive"} {
		c[n-1] = 1
		x[0] = 1
		if scale == "output" {
			c[n-1] = 0x1p200
		}
		if scale == "initial" {
			x[0] = 0x1p200
		}
		forced := scale == "input" || scale == "drive"
		b := make([]float64, n)
		if forced {
			b[0] = 1
		}
		if scale == "drive" {
			b[0] = 0x1p200
		}
		sys, err := NewFromSlices(n, 1, 1, a, b, c, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		err = sys.SetInternalDelay(tau, b2, c2, mat.NewDense(1, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(n, n, nil))
		if err != nil {
			t.Fatal(err)
		}
		for _, count := range []int{65, 2001} {
			tt := make([]float64, count)
			u := mat.NewDense(count, 1, nil)
			x0 := mat.NewVecDense(n, x)
			for i := range tt {
				tt[i] = float64(i)
				if forced {
					x0 = nil
					u.RawRowView(i)[0] = 1
					if scale == "input" {
						u.RawRowView(i)[0] = 0x1p200
					}
				}
			}
			y, err := Lsim(sys, u, tt, x0)
			if err != nil {
				t.Fatal(err)
			}
			for i := range 24 {
				h := max(0., float64(i-5))
				want := math.Exp(-h) * math.Pow(h, 5) / 120
				if forced {
					f, sum := 1., 1.
					for j := 1; j <= 5; j++ {
						f *= h / float64(j)
						sum += f
					}
					want = 1 - math.Exp(-h)*sum
				}
				if v := y.Y.At(0, i); !(math.Abs(v-want) <= 1e-12) {
					t.Errorf("%s at %d (%d samples) got %.17g want %.17g", scale, i, count, v, want)
					break
				}
			}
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

func TestDelayHistorySlowProjection(t *testing.T) {
	// The reference expands the original pencil at 99 and 125 decimal digits.
	r := stiffLFTRow{
		name: "sact/212", n: 5, m: 1, p: 1, tau: .05,
		a:   []float64{198970177.51681653, -479632181.6369241, -21962824.882622615, 62461510.35563678, -641989042.7295446, -1022814093.6906656, -2896770383.434383, -406587783.5345012, 358898114.6751553, 1319355271.611586, -220147017.1172013, -318524208.3385125, -57968229.67319423, 38575975.40572042, 396626377.1378149, -776921480.0199325, 1348233972.4035053, 34937498.30881594, -177372145.28459692, 2313001978.1348033, -519409022.65229374, 804931822.3319539, 14015820.353692379, -106354099.32004179, 1510732542.1889973},
		b:   []float64{1.3300796344910983, 0.8703690842608509, 0.13051769234879046, 0.15337522003857454, -0.6238135134856144},
		c:   []float64{-1.0976489418828497, 0.11452932841110788, -0.7697446470049096, 1.0425905030438118, 0.021818553439660757},
		d:   []float64{0},
		e:   []float64{0.5392586807535715, 0.03250490212269046, -0.20826378201632287, 0.7453040716517204, 0.2224958647832755, -0.022539180058379772, 0.0006747539315022802, -0.010481166315747786, -0.03299491324344498, -0.010335356541970313, 0.04503366872167685, -0.022491321232937973, 0.22400223616609174, 0.08516431042890897, 0.031380961174203185, 0.14568206541716308, -0.04425765127270853, 0.4513847313009758, 0.2494704470969086, 0.08700905283692367, 0.014002068694304122, 0.08688443054057687, -0.829246128911333, -0.058775287237898814, -0.03794488217541957},
		b2:  []float64{0.6531441260792492, 0.4774370523743313, 1.0008312008836158, 1.206536178263995, 1.698073056002329},
		c2:  []float64{0.5957617017548729, 0.07476382303791725, 0.03434479562591851, -0.344315548262669, -0.05095519293793944},
		d12: []float64{0.3},
		d21: []float64{0},
		x0:  []float64{-0.9702925111728202, 0.8152373030774615, 0.022553319701013486, 0.4699457445758657, -1.1927304622685435},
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
		{"forced", nil, []float64{0, -0.2623240265800851, -0.2620008686637098, -0.26193259922245515, -0.0843760176859253, -0.0804734183217747, -0.07676028167184121, -0.17125258377965102, -0.16822383596315904, -0.13542614772807895, -0.11256624973414939, -0.10705170445286219, -0.10606611104400157, -0.10605167079386645}},
		{"mixed", mat.NewVecDense(r.n, r.x0), []float64{1.6049861488213313, -0.3296382914285312, -0.3228976407933399, -0.5060170277741362, -0.17490960175747933, -0.16669052053568897, -0.1588662394687321, -0.23313750602707828, -0.22330990647186624, -0.1802294060194014, -0.13467517371377993, -0.11621131340719039, -0.11044788142642409, -0.11025798570165453}},
	} {
		y, err := Lsim(sys, u, tt, tc.x0)
		requireStiffLFTResponse(t, tc.name, y, err, false)
		if rel := stiffLFTRowRel(t, tc.name, y, idx, tc.want); !(rel <= 1e-7) {
			t.Errorf("%s relative error %g", tc.name, rel)
		}
	}
}
