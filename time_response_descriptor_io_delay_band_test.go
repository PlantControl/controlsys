package controlsys

import (
	"errors"
	"math"
	"reflect"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// ioDelayBandRow is a delay-free descriptor core of the 6PQQWO census
// (FW6QOL's kf2Active generator) and the input delay put on it.
type ioDelayBandRow struct {
	name       string
	a, b, c, d *mat.Dense
	e          *mat.Dense
	tau        float64
}

func (r ioDelayBandRow) core(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(r.a, r.b, r.c, r.d, r.e, 0)
	if err != nil {
		t.Fatalf("%s: %v", r.name, err)
	}
	return sys
}

func (r ioDelayBandRow) delayed(t *testing.T, output bool) *System {
	t.Helper()
	sys := r.core(t)
	var err error
	if output {
		err = sys.SetOutputDelay([]float64{r.tau})
	} else {
		err = sys.SetInputDelay([]float64{r.tau})
	}
	if err != nil {
		t.Fatalf("%s: %v", r.name, err)
	}
	return sys
}

// hio/108 (6PQQWO): LU cond(E) 4.4e5, in the band [1e4, 1e6), with
// ε·‖E⁻¹A‖ = 1.8e-2; its line, the core's DC bar relative, is 6.24e-7.
// Before 6PQQWO the LU fold returned Step 243× (485× on Rosetta) and
// Initial 1372× (800×) over the line with a nil error.
var ioDelayBandCertifiedRow = ioDelayBandRow{
	name: "hio/108",
	a:    mat.NewDense(3, 3, []float64{-5.882442446390478e+07, -2.4303883697461882e+08, 3.669466565226447e+07, 3.455781122128817e+06, 1.427789649467781e+07, -2.155717599794357e+06, 1.7362346663066637e+07, 7.173423494591935e+07, -1.083063078035377e+07}),
	b:    mat.NewDense(3, 1, []float64{0.33986937504046655, 0.3873269862177917, 0.38349099573074996}),
	c:    mat.NewDense(1, 3, []float64{0.010749710324544828, -0.17962130410497573, -0.6056905134914834}),
	d:    mat.NewDense(1, 1, []float64{-0.5483921185349411}),
	e:    mat.NewDense(3, 3, []float64{0.274586180878363, -0.05635930122538562, 0.06687811300638216, -0.012915787355503559, 0.15209735073616296, 0.9866787409945827, 0.9328784227359939, -0.22123245629344393, 0.030200422664819766}),
	tau:  1.02,
}

// Fold rows whose split of the core does not apply (diagonal E, the
// equilibrated E well conditioned), each over the line with nil before
// 6PQQWO on Step, Impulse, Initial and Lsim: dio/108 in the band (cond
// 3.0e5; Step 432×, Impulse 1063×, Initial 657×) and gio/5 above it (cond
// 1.5e11, MC63MV; Step 2.1e5×), whose delay-free core was already
// unverified.
var ioDelayFoldRows = []ioDelayBandRow{
	{
		name: "dio/108",
		a:    mat.NewDense(3, 3, []float64{-1.6954257463732398, -0.39194878363207847, -0.28437760298064024, -0.10126528543708781, -2.2810505510439567, -0.1717322456543967, 0.19229000729608647, -0.43443214853407175, -2.6393122145113584e+08}),
		b:    mat.NewDense(3, 1, []float64{-0.11065326001599374, -0.6018492595462339, -0.1952743070170772}),
		c:    mat.NewDense(1, 3, []float64{-0.4105533283527685, 0.47319660384019163, 0.08228794557274655}),
		d:    mat.NewDense(1, 1, []float64{0.567475974027386}),
		e:    mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 3.3256613580355377e-06}),
		tau:  1.06,
	},
	{
		name: "gio/5",
		a:    mat.NewDense(4, 4, []float64{-1.567087917064721, -0.3620507417428619, 0.09034645120436523, 0.947972321137367, -0.16090118015172408, -3.810051984220611, 0.4543344413558299, 0.03552022921071141, 0.24654798167705358, -0.16322274143237125, -1.864437705055555e+08, 2.1223933392205948e+08, 0.19886886523003108, 0.11207141347555472, 0.09474717024223178, -2.4237690165722218e+08}),
		b:    mat.NewDense(4, 1, []float64{0.8817908898586684, -1.0384905835892262, 1.2038930095197613, 2.748483954502802}),
		c:    mat.NewDense(1, 4, []float64{1.3819630095192406, 2.4479472781306657, -1.0862112520926728, -0.8105624258026456}),
		d:    mat.NewDense(1, 1, []float64{0.03688377878946755}),
		e:    mat.NewDense(4, 4, []float64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.03267661287437603, 0, 0, 0, 0, 6.499949939886731e-12}),
		tau:  0.978,
	},
}

// ioDelayPeakRel is max|got − want| / max|want| over the samples s where
// want(s) is defined.
func ioDelayPeakRel(t *testing.T, what string, resp *TimeResponse, want func(s int) (float64, bool)) float64 {
	t.Helper()
	worst, peak := 0.0, 0.0
	n := 0
	for s := range resp.T {
		w, ok := want(s)
		if !ok {
			continue
		}
		n++
		worst = math.Max(worst, math.Abs(resp.Y.At(0, s)-w))
		peak = math.Max(peak, math.Abs(w))
	}
	if n == 0 || peak == 0 {
		t.Fatalf("%s: no sample scored", what)
	}
	return worst / peak
}

// A band descriptor with only I/O delays (6PQQWO) is simulated from the
// certified split of its delay-free core, as without delays: Step,
// Impulse, Initial and Lsim (from rest and from x0) return nil within the
// line, against the shifted 320-bit pencil response. The LU fold E⁻¹A
// these took before is off by ε·‖E⁻¹A‖, which cond(E) does not bound.
func TestTimeResponseIODelayBandDescriptorCertifiedParts(t *testing.T) {
	r := ioDelayBandCertifiedRow
	const line = 6.238e-07
	core := r.core(t)
	pol, err := core.Poles()
	if err != nil {
		t.Fatal(err)
	}
	modes, ok := newStepOracleModes(core, pol)
	if !ok {
		t.Fatal("oracle did not resolve the poles")
	}
	x0 := mat.NewVecDense(3, []float64{-0.3945200848954711, 1.0342421023126387, 0.3676484331452414})
	free := freeOracle(t, core, modes, x0)
	d := core.D.At(0, 0)
	check := func(what string, resp *TimeResponse, err error, want func(s int) (float64, bool)) {
		t.Helper()
		if err != nil {
			t.Errorf("%s: %v", what, err)
			return
		}
		if rel := ioDelayPeakRel(t, what, resp, want); rel > line {
			t.Errorf("%s: off the shifted pencil by %.3g, line %.3g", what, rel, line)
		}
	}
	for _, output := range []bool{false, true} {
		sys := r.delayed(t, output)
		name := r.name + " input delay"
		outShift := 0.0
		if output {
			name, outShift = r.name+" output delay", r.tau
		}
		resp, err := Step(sys, 0)
		check(name+" Step", resp, err, func(s int) (float64, bool) {
			return shiftedAt(resp.T[s], r.tau, &d, func(x float64) float64 { return modes.step(0, 0, x) })
		})
		imp, err := Impulse(sys, 0)
		check(name+" Impulse", imp, err, func(s int) (float64, bool) {
			return shiftedAt(imp.T[s], r.tau, nil, func(x float64) float64 { return modes.impulse(0, 0, x) })
		})
		ini, err := Initial(sys, x0, 0)
		y0 := free(0, 0)
		check(name+" Initial", ini, err, func(s int) (float64, bool) {
			return shiftedAt(ini.T[s], outShift, &y0, func(x float64) float64 { return free(0, x) })
		})
		const dt = 0.01
		tt := makeTimeVector(401, dt)
		u := mat.NewDense(len(tt), 1, nil)
		for s := range tt {
			u.Set(s, 0, 1)
		}
		for _, xx := range []*mat.VecDense{nil, x0} {
			ls, err := Lsim(sys, u, tt, xx)
			check(name+" Lsim", ls, err, func(s int) (float64, bool) {
				if math.Abs(tt[s]-r.tau) < 1e-9 {
					return 0, false
				}
				want, ok := shiftedAt(tt[s], r.tau, &d, func(x float64) float64 { return modes.step(0, 0, x) })
				if xx != nil {
					f, okf := shiftedAt(tt[s], outShift, &y0, func(x float64) float64 { return free(0, x) })
					want, ok = want+f, ok && okf
				}
				return want, ok
			})
		}
	}
}

// Where the split of the core does not apply (a diagonal E), Step,
// Impulse, Initial and Lsim of a descriptor with only I/O delays return
// the LU fold's response with an error wrapping ErrAccuracyUnverified, in
// the band (6PQQWO, C6 of FW6QOL) as at a condition estimate of 1e6 or
// more (MC63MV), as without delays there. Both rows were over the line by
// two orders or more with nil before.
func TestTimeResponseIODelayDescriptorFoldUnverified(t *testing.T) {
	for _, r := range ioDelayFoldRows {
		sys := r.delayed(t, false)
		n, _, _ := sys.Dims()
		x0 := onesVec(n)
		tt := makeTimeVector(201, 0.01)
		u := mat.NewDense(len(tt), 1, nil)
		for s := range tt {
			u.Set(s, 0, 1)
		}
		calls := map[string]func() (*TimeResponse, error){
			"Step":    func() (*TimeResponse, error) { return Step(sys, 0) },
			"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 0) },
			"Initial": func() (*TimeResponse, error) { return Initial(sys, x0, 0) },
			"Lsim":    func() (*TimeResponse, error) { return Lsim(sys, u, tt, nil) },
			"LsimX0":  func() (*TimeResponse, error) { return Lsim(sys, u, tt, x0) },
		}
		for api, f := range calls {
			resp, err := f()
			if !errors.Is(err, ErrAccuracyUnverified) {
				t.Errorf("%s %s: err = %v, want ErrAccuracyUnverified", r.name, api, err)
			}
			if resp == nil || resp.Y == nil {
				t.Errorf("%s %s: no response", r.name, api)
			}
		}
	}
}

// ioDelayBandRoute keeps only certified parts: a band row whose split
// does not apply is unverified; hio/108's parts are kept.
func TestIODelayBandRouteVerdict(t *testing.T) {
	kept := ioDelayBandCertifiedRow.delayed(t, false)
	if !ioDelayBand(kept) {
		t.Fatal("hio/108 not in the band")
	}
	if r := ioDelayBandRoute(kept); !r.keep || r.fold.uncertified || r.fold.refused != nil {
		t.Errorf("hio/108: route %+v, want kept", r)
	}
	fold := ioDelayFoldRows[0].delayed(t, false)
	if r := ioDelayBandRoute(fold); r.keep || !r.fold.uncertified {
		t.Errorf("dio/108: route %+v, want the fold unverified", r)
	}
	if _, ok, err := stiffDescriptorExplicit(kept, C2DMethodZOH, 0, nil); ok || !errors.As(err, new(bandSplitRefused)) {
		t.Errorf("hio/108 split refused at ζ″ limit 0: ok %v, err %v, want bandSplitRefused", ok, err)
	}
	if ioDelayBand(ioDelayFoldRows[1].delayed(t, false)) || ioDelayBand(ioDelayBandCertifiedRow.core(t)) {
		t.Error("ioDelayBand true off the band or without delays")
	}
}

// Step and Lsim discretize the model the band route assembled instead of
// splitting the core again; it must be the model the split would give,
// bit for bit, including with the I/O delays Lsim from a nonzero x0 moves
// out of a delay matrix (splitIODelayForInitialState).
func TestIODelayBandRouteModelDiscretizesAsSplit(t *testing.T) {
	r := ioDelayBandCertifiedRow
	sys := r.core(t)
	if err := sys.SetDelay(mat.NewDense(1, 1, []float64{r.tau})); err != nil {
		t.Fatal(err)
	}
	x0 := mat.NewVecDense(3, []float64{-0.3945200848954711, 1.0342421023126387, 0.3676484331452414})
	split, err := sys.splitIODelayForInitialState(x0)
	if err != nil {
		t.Fatal(err)
	}
	route := ioDelayBandRoute(sys)
	if route.explicit == nil {
		t.Fatal("hio/108 with a delay matrix: route kept no model")
	}
	for _, target := range []*System{sys, split} {
		for _, dt := range []float64{1e-2, 1} {
			got, err := timeResponsePlanner{sys: target, explicit: route.explicit}.discretize(dt)
			if err != nil {
				t.Fatal(err)
			}
			want, err := timeResponsePlanner{sys: target}.discretize(dt)
			if err != nil {
				t.Fatal(err)
			}
			if !bitEqualDense(got.A, want.A) || !bitEqualDense(got.B, want.B) || !bitEqualDense(got.C, want.C) || !bitEqualDense(got.D, want.D) {
				t.Errorf("dt %g, delay matrix %v: route model discretizes off the split's", dt, target.Delay != nil)
			}
			if !reflect.DeepEqual(got.Delay, want.Delay) || !reflect.DeepEqual(got.InputDelay, want.InputDelay) || !reflect.DeepEqual(got.OutputDelay, want.OutputDelay) {
				t.Errorf("dt %g, delay matrix %v: delays %v %v %v, want %v %v %v", dt, target.Delay != nil, got.Delay, got.InputDelay, got.OutputDelay, want.Delay, want.InputDelay, want.OutputDelay)
			}
		}
	}
}
