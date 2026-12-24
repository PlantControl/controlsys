package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// riccatiKinds are classes of random problems of up to 6 states.
var riccatiKinds = []struct {
	name    string
	costR   float64
	states  float64 // spread of the state units, a power of ten
	e, s    bool
	rankQ   bool
	integer bool // two integrators in A
}{
	{name: "plain", costR: 1},
	{name: "cheap control", costR: 1e-6},
	{name: "expensive control", costR: 1e6},
	{name: "badly scaled states", costR: 1, states: 5},
	{name: "descriptor", costR: 1, e: true},
	{name: "cross term", costR: 1, s: true},
	{name: "descriptor with cross term", costR: 0.1, e: true, s: true},
	{name: "low-rank Q", costR: 1, rankQ: true},
	{name: "integrators", costR: 1, integer: true},
}

// TestRiccatiRandomMatchesExact compares Care and Dare with 320-bit
// solutions.
func TestRiccatiRandomMatchesExact(t *testing.T) {
	for i := range 2 * 20 * len(riccatiKinds) {
		kind, continuous := riccatiKinds[i%len(riccatiKinds)], i/len(riccatiKinds)%2 == 0
		rng := rand.New(rand.NewPCG(uint64(i), 5))
		n, m := 2+rng.IntN(5), 1+rng.IntN(3)
		random := func(r, c int) *mat.Dense {
			d := mat.NewDense(r, c, nil)
			d.Apply(func(_, _ int, _ float64) float64 { return rng.NormFloat64() }, d)
			return d
		}
		A, B, C, D := random(n, n), random(n, m), random(n, n), random(m, m)
		if !continuous {
			A.Scale(1/math.Sqrt(float64(n)), A)
		}
		if kind.rankQ {
			C = mat.DenseCopyOf(C.Slice(0, 1, 0, n))
		}
		if kind.integer {
			for r := range 2 {
				for j := range n {
					A.Set(r, j, 0)
				}
				if !continuous {
					A.Set(r, r, 1)
				}
			}
			A.Set(0, 1, 1)
		}
		unit := make([]float64, n)
		for j := range unit {
			unit[j] = math.Pow(10, kind.states*(2*rng.Float64()-1))
		}
		A.Apply(func(i, j int, v float64) float64 { return v * unit[i] / unit[j] }, A)
		B.Apply(func(i, _ int, v float64) float64 { return v * unit[i] }, B)
		C.Apply(func(_, j int, v float64) float64 { return v / unit[j] }, C)
		Q, R := gram(C), gram(D)
		for j := range m {
			R.Set(j, j, R.At(j, j)+0.5)
		}
		R.Scale(kind.costR, R)
		opts := &RiccatiOpts{}
		if kind.s {
			p, _ := C.Dims()
			opts.S = mulDims(n, m, C.T(), random(p, m))
			opts.S.Scale(0.1*math.Sqrt(kind.costR), opts.S)
		}
		if kind.e {
			opts.E = random(n, n)
			for j := range n {
				opts.E.Set(j, j, opts.E.At(j, j)+3)
			}
		}
		solve := Dare
		if continuous {
			solve = Care
		}
		res, err := solve(A, B, Q, R, opts)
		if err != nil {
			t.Errorf("%d %s, continuous %t: %v", i, kind.name, continuous, err)
			continue
		}
		ref := riccatiExactReference(continuous, A, B, Q, R, opts.S, opts.E, riccatiExactPrec)
		if !ref.OK {
			t.Fatalf("%d %s: no reference", i, kind.name)
		}
		if ex, ek := relErr(res.X, ref.X), relErr(res.K, ref.K); !(ex <= 1e-9 && ek <= 1e-9) {
			t.Errorf("%d %s, continuous %t: X off by %.2g, K by %.2g", i, kind.name, continuous, ex, ek)
		}
		for _, l := range res.Eig {
			if poleStabilityMargin(l, continuous) <= 0 {
				t.Errorf("%d %s, continuous %t: closed-loop eigenvalue %v", i, kind.name, continuous, l)
			}
		}
	}
}

// TestRiccatiWithoutStabilizingSolution checks which cause the error names.
func TestRiccatiWithoutStabilizingSolution(t *testing.T) {
	d2 := func(v ...float64) *mat.Dense { return mat.NewDense(2, 2, v) }
	b := func(v ...float64) *mat.Dense { return mat.NewDense(2, 1, v) }
	for _, c := range []struct {
		name       string
		continuous bool
		A, B, Q, E *mat.Dense
		unsolvable bool // the pair is not stabilizable
	}{
		{"unstable mode without input", true, d2(1, 0, 1, -2), b(0, 1), eyeDense(2), nil, true},
		{"unstable mode without input", false, d2(1.5, 0, 1, 0.2), b(0, 1), eyeDense(2), nil, true},
		{"integrator without input", true, d2(0, 0, 1, -2), b(0, 1), eyeDense(2), nil, true},
		{"integrator without input", false, d2(1, 0, 1, 0.2), b(0, 1), eyeDense(2), nil, true},
		{"descriptor integrator without input", true, d2(0, 0, 1, -2), b(0, 1), eyeDense(2), d2(2, 0, 0, 3), true},
		{"integrator not in the cost", true, d2(0, 0, 0, -2), b(1, 1), d2(0, 0, 0, 1), nil, false},
		{"integrator not in the cost", false, d2(1, 0, 0, 0.2), b(1, 1), d2(0, 0, 0, 1), nil, false},
		{"oscillator not in the cost", true, d2(0, 1, -1, 0), b(0, 1), d2(0, 0, 0, 0), nil, false},
		{"oscillator not in the cost", false, d2(0.6, 0.8, -0.8, 0.6), b(0, 1), d2(0, 0, 0, 0), nil, false},
	} {
		solve := Dare
		if c.continuous {
			solve = Care
		}
		res, err := solve(c.A, c.B, c.Q, eyeDense(1), &RiccatiOpts{E: c.E})
		if res != nil || !errors.Is(err, ErrNoStabilizing) || errors.Is(err, ErrNotStabilizable) != c.unsolvable {
			t.Errorf("%s, continuous %t: %v", c.name, c.continuous, err)
		}
	}
}

func TestCareStiffFirstStep(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{-1, 1, 0, 0, -100, 1000, 0, 0, -1e4})
	b := mat.NewDense(3, 1, []float64{0, 0, 1e4})
	q := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 2, 0, 0, 0, 3})
	r := mat.NewDense(1, 1, []float64{0.5})
	ref := riccatiExactReference(true, a, b, q, r, nil, nil, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing matrix sign reference")
	}
	ws := NewRiccatiWorkspace(4, 2)
	for _, solve := range []struct {
		name string
		fn   func(*mat.Dense, *mat.Dense, *mat.Dense, *mat.Dense, *RiccatiOpts) (*RiccatiResult, error)
	}{{"Care", Care}, {"Lqr", Lqr}} {
		for _, opts := range []*RiccatiOpts{nil, {Workspace: ws}} {
			res, err := solve.fn(a, b, q, r, opts)
			if err != nil {
				t.Fatalf("%s: %v", solve.name, err)
			}
			if ex, ek := relErr(res.X, ref.X), relErr(res.K, ref.K); !(ex <= 1e-12 && ek <= 1e-12) {
				t.Errorf("%s workspace=%t: relative errors X=%g K=%g", solve.name, opts != nil, ex, ek)
			}
			product := complex(1, 0)
			for _, v := range res.Eig {
				if !(real(v) < 0) {
					t.Errorf("%s: unstable pole %v", solve.name, v)
				}
				product *= v
			}
			var loop mat.Dense
			loop.Mul(b, res.K)
			loop.Sub(a, &loop)
			if det := complex(mat.Det(&loop), 0); !(cmplx.Abs(product/det-1) <= 1e-10) {
				t.Errorf("%s: pole product %v, det(A-BK) %v", solve.name, product, det)
			}
		}
	}
}

func TestCareKleinmanGainSolve(t *testing.T) {
	a := mat.NewDense(1, 1, []float64{-1})
	b := mat.NewDense(1, 2, nil)
	r := mat.NewDense(2, 2, []float64{2, 2, 2, 2 + 0x1p-35})
	q := mat.NewDense(1, 1, []float64{4})
	s := mat.NewDense(1, 2, []float64{2, 2})
	for _, e := range []*mat.Dense{nil, eyeDense(1)} {
		res, err := Care(a, b, q, r, &RiccatiOpts{E: e, S: s})
		if err != nil {
			t.Fatal(err)
		}
		if !mat.EqualApprox(res.K, mat.NewDense(2, 1, []float64{1, 0}), 1e-13) {
			t.Errorf("gain %v", mat.Formatted(res.K))
		}
	}
}

func TestCare_NoCertificateIgnored(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{-1, 0.7, 0.2, -0.4, -0.5, 0.9, 0.3, -0.6, -1.2})
	B := mat.NewDense(3, 2, []float64{1, 0.2, -0.3, 0.8, 0.5, -0.6})
	want, err := Care(A, B, eyeDense(3), eyeDense(2), nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Care(A, B, eyeDense(3), eyeDense(2), &RiccatiOpts{NoCertificate: true})
	if err != nil {
		t.Fatalf("NoCertificate: %v, want nil", err)
	}
	if !mat.Equal(got.X, want.X) || !mat.Equal(got.K, want.K) {
		t.Error("NoCertificate: X or K differs from nil opts")
	}
}

// With Q = 0 and a stable model the solution is exactly 0.
func TestDareZeroSolutionExact(t *testing.T) {
	E := mat.NewDense(2, 2, []float64{2, 0.1, 0, 1})
	for _, c := range []struct {
		name string
		A, B *mat.Dense
		E    *mat.Dense
	}{
		{"stable", mat.NewDense(2, 2, []float64{0.5, 2, 0, 0.3}), mat.NewDense(2, 1, []float64{1, 0.3}), nil},
		{"stable E", mat.NewDense(2, 2, []float64{0.5, 2, 0.1, 0.3}), mat.NewDense(2, 1, []float64{1, 0.3}), E},
		{"near unit circle, B = I", mat.NewDense(2, 2, []float64{0.5, 0, 0, 1 - 1e-12}), eye(2), nil},
	} {
		_, m := c.B.Dims()
		res, err := Dare(c.A, c.B, mat.NewDense(2, 2, nil), eye(m), &RiccatiOpts{E: c.E})
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if !allZeroDense(res.X) {
			t.Errorf("%s: X = %v, want exactly 0", c.name, res.X.RawMatrix().Data)
		}
	}
}

// Two integrators cannot be driven by one input.
func TestLqiUnstabilizableIntegrators(t *testing.T) {
	E := mat.NewDense(2, 2, []float64{3, 1, -0.5, 2})
	A := mat.NewDense(2, 2, []float64{0.8, -0.7, -1.1, 0.4})
	B := mat.NewDense(2, 1, []float64{-0.7, -1})
	C := mat.NewDense(2, 2, []float64{-0.6, 0.4, -0.3, -1.4})
	for _, dt := range []float64{0, 1} {
		sys, err := NewDescriptor(A, B, C, mat.NewDense(2, 1, nil), E, dt)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Lqi(sys, eyeDense(4), eyeDense(1), nil); !errors.Is(err, ErrNoStabilizing) || !errors.Is(err, ErrNotStabilizable) {
			t.Errorf("dt=%v: %v, want ErrNoStabilizing and ErrNotStabilizable", dt, err)
		}
	}
}

// weakLargeModeRows have a large unstable mode, |λ| up to 1e10, whose input
// coupling is 1e-13 to 2e-7. The generator data differs by platform (FMA),
// so both literals are kept.
var weakLargeModeRows = []struct {
	name          string
	A, B, Q, R, E *mat.Dense
}{
	{"arm64 14385", mat.NewDense(2, 2, []float64{4.053320781814412e+06, -1.747177979005931e+07, -385578.42541098327, 1.6620250586239405e+06}), mat.NewDense(2, 2, []float64{-0.03592970924807539, -0.07829934900434467, -0.37770539630989186, -0.8231096273952332}), mat.NewDense(2, 2, []float64{3.8630755955539495, 1.911014773571193, 1.911014773571193, 1.0977265929040334}), mat.NewDense(2, 2, []float64{3.1624173136145233, 2.7569360221837065, 2.7569360221837065, 4.241551369897704}), mat.NewDense(2, 2, []float64{0.39387367442888815, -1.3576038239608188, 0.9990321057862509, -0.7301945007749169})},
	{"arm64 18188", mat.NewDense(2, 2, []float64{-10909.522143312726, -16432.21410691744, 64544.6760571181, 97203.86187909458}), mat.NewDense(2, 3, []float64{-0.1521447001161462, -0.6644711661570185, 0.29455692901928177, -0.025716578352342083, -0.11231358592818867, 0.049788076333250754}), mat.NewDense(2, 2, []float64{0.9999999999999996, 1.9974419535274522e-16, 1.9974419535274522e-16, 1}), mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), mat.NewDense(2, 2, []float64{0.729226184757612, -0.6842727317845254, 0.6842727317845253, 0.7292261847576121})},
	{"arm64 19389", mat.NewDense(3, 3, []float64{-0.12291270588982199, 1.2115281686981916, -0.4724849031477848, 5.810804529259979, 3.463576768083283, -5.394821363791087, -32.35487681800461, -17.529454438542267, 26.489822114331574}), mat.NewDense(3, 3, []float64{-0.09093001401244577, 0.7799621892924452, 1.4938442761013953, 0.09929462241952028, 1.7149472762142217, -0.7374259431159194, 0.01686329787841405, 0.30930791948524733, -0.11894945625955539}), mat.NewDense(3, 3, []float64{5.811042098707052, 1.6805237663953179, 3.289963385560951, 1.6805237663953179, 1.3027776449634996, 0.36816260387548516, 3.289963385560951, 0.36816260387548516, 2.8924595101208084}), mat.NewDense(3, 3, []float64{3.665478306278441, -2.0755158246492824, 0.45600873803303277, -2.0755158246492824, 4.0237462917465265, -2.067072520122152, 0.45600873803303277, -2.067072520122152, 2.0632537579783037}), mat.NewDense(3, 3, []float64{0.3127425302523104, -0.7886277735800937, -1.3000515560754735, -0.4322454694591962, -1.2069009967514919, 0.29426152697868396, -0.4828491075732775, -0.44180534912045094, 0.37818936498831046})},
	{"arm64 20424", mat.NewDense(2, 2, []float64{7.283563754107283e+06, -9.541657239938052e+06, -2.2888012538012997e+06, 2.9983900262195733e+06}), mat.NewDense(2, 2, []float64{0.21994303610934995, -0.15784321902343074, 0.6999163628974109, -0.5022984249140727}), mat.NewDense(2, 2, []float64{0.9999999999999996, -1.5307199956022323e-16, -1.5307199956022323e-16, 0.9999999999999999}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, []float64{0.4730477078231048, -0.2602394837290748, 0.0009678330666615414, 1.1426442541135364})},
	{"arm64 28254", mat.NewDense(2, 2, []float64{335125.2622847161, -1.3915629832840495e+07, 1013.4299827313074, -42107.17566863161}), mat.NewDense(2, 3, []float64{0.0019786217317467165, -0.001351816418799263, -0.0017886045053678071, -0.6538797627410236, 0.4467309054490138, 0.5910889622537826}), mat.NewDense(2, 2, []float64{1.0000000000000004, 4.63506802562077e-18, 4.63506802562077e-18, 1}), mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), mat.NewDense(2, 2, []float64{-0.021050511733855047, 0.9997784134275667, -0.9997784134275669, -0.02105051173385462})},
	{"arm64 10446", mat.NewDense(2, 2, []float64{-530024.4753728074, 336838.1043079228, 445015.38862351555, -282814.7031459713}), mat.NewDense(2, 3, []float64{0.023723120527710514, 0.2240559837153713, 1.011979046202939, 0.0282550645724029, 0.2668560375750562, 1.2052911611191484}), mat.NewDense(2, 2, []float64{0.9671927306551626, 0.46935733875484453, 0.46935733875484453, 1.005059519861373}), mat.NewDense(3, 3, []float64{2.944586708945433, 0.7847916525721048, 1.0471564730661367, 0.7847916525721048, 4.134006162456342, 0.8217542278106997, 1.0471564730661367, 0.8217542278106997, 5.367758075614983}), mat.NewDense(2, 2, []float64{0.4697970442939601, 0.09418018222589357, -1.404848242735194, 1.3605692901811768})},
	{"arm64 10470", mat.NewDense(2, 2, []float64{224832.4809596288, 821415.3166664019, 582471.7044280876, 2.128022238120167e+06}), mat.NewDense(2, 2, []float64{-0.596092810319285, -2.023485158522102, 0.23009139932426195, 0.7810637665545759}), mat.NewDense(2, 2, []float64{1.537354688306371, -0.2619877166925646, -0.2619877166925646, 1.0115361160953253}), mat.NewDense(2, 2, []float64{2.8191381722672544, 0.6294617497566282, 0.6294617497566282, 1.285047849477904}), mat.NewDense(2, 2, []float64{0.9948828603810962, 0.10103511330190373, -0.1010351133019038, 0.9948828603810961})},
	{"amd64 14385", mat.NewDense(2, 2, []float64{4.0533207818144127e+06, -1.747177979005931e+07, -385578.4254109834, 1.662025058623941e+06}), mat.NewDense(2, 2, []float64{-0.03592970924807539, -0.07829934900434467, -0.37770539630989186, -0.8231096273952332}), mat.NewDense(2, 2, []float64{3.8630755955539486, 1.9110147735711929, 1.9110147735711929, 1.0977265929040334}), mat.NewDense(2, 2, []float64{3.1624173136145237, 2.7569360221837065, 2.7569360221837065, 4.241551369897704}), mat.NewDense(2, 2, []float64{0.3938736744288882, -1.3576038239608188, 0.9990321057862509, -0.7301945007749168})},
	{"amd64 18188", mat.NewDense(2, 2, []float64{-10909.522143312732, -16432.21410691744, 64544.67605711814, 97203.86187909456}), mat.NewDense(2, 3, []float64{-0.1521447001161462, -0.6644711661570185, 0.29455692901928177, -0.025716578352342083, -0.11231358592818867, 0.049788076333250754}), mat.NewDense(2, 2, []float64{1.0000000000000009, -2.220446049250313e-16, -2.220446049250313e-16, 1}), mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), mat.NewDense(2, 2, []float64{0.7292261847576126, -0.6842727317845256, 0.6842727317845256, 0.729226184757612})},
	{"amd64 19389", mat.NewDense(3, 3, []float64{-0.12291270588982173, 1.2115281686981918, -0.47248490314778485, 5.810804529259979, 3.4635767680832834, -5.3948213637910865, -32.35487681800461, -17.52945443854227, 26.489822114331567}), mat.NewDense(3, 3, []float64{-0.09093001401244576, 0.7799621892924452, 1.4938442761013953, 0.09929462241952028, 1.7149472762142217, -0.7374259431159194, 0.01686329787841405, 0.30930791948524733, -0.11894945625955537}), mat.NewDense(3, 3, []float64{5.811042098707052, 1.6805237663953185, 3.289963385560952, 1.6805237663953185, 1.3027776449634996, 0.36816260387548605, 3.289963385560952, 0.36816260387548605, 2.892459510120809}), mat.NewDense(3, 3, []float64{3.665478306278441, -2.0755158246492824, 0.45600873803303277, -2.0755158246492824, 4.0237462917465265, -2.067072520122152, 0.45600873803303277, -2.067072520122152, 2.0632537579783037}), mat.NewDense(3, 3, []float64{0.3127425302523104, -0.7886277735800935, -1.3000515560754735, -0.4322454694591962, -1.2069009967514919, 0.2942615269786838, -0.4828491075732775, -0.441805349120451, 0.37818936498831035})},
	{"amd64 20424", mat.NewDense(2, 2, []float64{7.283563754107284e+06, -9.541657239938052e+06, -2.2888012538013007e+06, 2.9983900262195743e+06}), mat.NewDense(2, 2, []float64{0.21994303610934995, -0.15784321902343074, 0.6999163628974109, -0.5022984249140727}), mat.NewDense(2, 2, []float64{0.9999999999999996, -1.6653345369377348e-16, -1.6653345369377348e-16, 0.9999999999999998}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, []float64{0.4730477078231048, -0.2602394837290748, 0.0009678330666614832, 1.1426442541135367})},
	{"amd64 28254", mat.NewDense(2, 2, []float64{335125.2622847162, -1.3915629832840497e+07, 1013.4299827313127, -42107.17566863184}), mat.NewDense(2, 3, []float64{0.0019786217317467165, -0.001351816418799263, -0.0017886045053678071, -0.6538797627410236, 0.4467309054490138, 0.5910889622537826}), mat.NewDense(2, 2, []float64{1.0000000000000004, 3.469446951953614e-18, 3.469446951953614e-18, 1}), mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), mat.NewDense(2, 2, []float64{-0.021050511733855047, 0.9997784134275667, -0.9997784134275669, -0.021050511733854603})},
	{"amd64 10446", mat.NewDense(2, 2, []float64{-530024.4753728074, 336838.1043079229, 445015.38862351555, -282814.70314597135}), mat.NewDense(2, 3, []float64{0.023723120527710514, 0.2240559837153713, 1.011979046202939, 0.0282550645724029, 0.2668560375750562, 1.2052911611191484}), mat.NewDense(2, 2, []float64{0.9671927306551626, 0.4693573387548444, 0.4693573387548444, 1.005059519861373}), mat.NewDense(3, 3, []float64{2.944586708945433, 0.7847916525721048, 1.0471564730661367, 0.7847916525721048, 4.134006162456342, 0.8217542278106997, 1.0471564730661367, 0.8217542278106997, 5.367758075614982}), mat.NewDense(2, 2, []float64{0.4697970442939601, 0.09418018222589353, -1.4048482427351943, 1.360569290181177})},
	{"amd64 10470", mat.NewDense(2, 2, []float64{224832.48095962874, 821415.3166664018, 582471.7044280875, 2.1280222381201666e+06}), mat.NewDense(2, 2, []float64{-0.596092810319285, -2.023485158522102, 0.23009139932426195, 0.7810637665545759}), mat.NewDense(2, 2, []float64{1.537354688306371, -0.2619877166925646, -0.2619877166925646, 1.0115361160953253}), mat.NewDense(2, 2, []float64{2.8191381722672544, 0.6294617497566282, 0.6294617497566282, 1.285047849477904}), mat.NewDense(2, 2, []float64{0.9948828603810962, 0.1010351133019037, -0.10103511330190382, 0.994882860381096})},
}

// TestDareWeakLargeModeHonest holds Dare and Dlqr to their error contract
// on weakly controllable large modes: a nil error only with X and K
// honest (within max(1e-7, 100·spread) of the 320-bit Hewer solution from
// the returned K), ErrAccuracyUnverified with the result in full.
func TestDareWeakLargeModeHonest(t *testing.T) {
	for _, c := range weakLargeModeRows {
		for _, api := range []string{"Dare", "Dlqr"} {
			for _, ns := range []bool{false, true} {
				opts := &RiccatiOpts{E: c.E, NoScaling: ns}
				solve := Dare
				if api == "Dlqr" {
					solve = Dlqr
				}
				res, err := solve(c.A, c.B, c.Q, c.R, opts)
				switch {
				case errors.Is(err, ErrAccuracyUnverified):
					if res == nil || res.X == nil || res.K == nil {
						t.Errorf("%s %s ns=%v: unverified without result", c.name, api, ns)
					}
					continue
				case err != nil:
					continue
				}
				pr := nearSingularRiccati{A: c.A, B: c.B, Q: c.Q, R: c.R, E: c.E, generalized: api == "Dare"}
				if ex, ek, ok := pr.honest(t, res.X, res.K); !ok {
					t.Errorf("%s %s ns=%v: certified with K %.3g, X %.3g off the 320-bit solution", c.name, api, ns, ek, ex)
				}
			}
		}
	}
}
