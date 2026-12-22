package controlsys

import (
	"errors"
	"math"
	"runtime"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// bandLFTRows are internal-delay descriptors with LU cond(E) in the band
// [1e4, 1e6) from the FW6QOL census (arm64 generators), with 320-bit
// references as stiffLFTRows: strad1m-lft/336 (split of G
// near the error budget), hact/108 (active loop,
// ε·‖E⁻¹A‖ = 1.8e-2, the LU fold over the line by 1e2 to 7e2 with nil
// before FW6QOL) and dact/120 (diagonal E, the parts do not apply; the
// fold over by about 1e2) and strad1m-lft/408 (certified parts, Step off
// the chain budget: the hold's ZOH model fails the DC gate by 1.39 on arm64
// and Rosetta).
var bandLFTRows = []stiffLFTRow{
	// // strad1m-lft/336 (LU cond(E) 7.153e+05)
	{name: "strad1m-lft/336", n: 5, m: 1, p: 1, tau: 0.05,
		a:       []float64{-0.4453528484299744, 0.6825708047161252, -0.7271126741993472, 0.2646897337433998, -0.12023118018454759, 0.4303794513674352, -0.6203285668405963, 0.6771295281814265, 1.2785142036184598, 0.26777054352642926, 0.2980871361157898, -0.06782707138184357, 0.03630282393008578, 0.08395737681870649, 0.17274259885693227, -0.30068666464983596, -0.03227523256258574, 0.35132185372289565, 0.034097652029273305, -0.8463534156250716, 0.8948216495947099, 1.1923134354690645, -0.9045603672267101, -1.2091201920422319, -0.9443046011082717},
		b:       []float64{0.6633451190135965, -2.4917711355672374, -0.7877600192346597, -0.0028159741083941345, -3.5927910614678304},
		c:       []float64{0.00824275474978767, -0.2587831766781069, -2.306102607588045, 0.17683003509809866, 0.3844663442173054},
		d:       []float64{0},
		e:       []float64{0.14473365124151974, -0.032541108931142294, 0.09248795622097172, -0.03642415607141943, 0.36115489671910844, 0.03168374124781591, 0.2731923047074126, -0.2582362050517276, -0.1902563840807971, -0.263861507063789, -0.12679633643438068, -0.05690326360490118, 0.0038297954163587127, 0.08744368876972926, -0.21193693893248938, 0.43814143588471305, 0.2623657141354886, -0.07854004329900396, -0.34490135230447616, 0.6518876509887019, -0.10423096442701711, -0.4881375327985847, 0.4416314209014044, 0.35889330575457873, 0.36574590138784147},
		b2:      []float64{0.5466694799136802, 0.016837618733633097, 0.0698758144389589, 1.342709736882418, 0.061669348022691084},
		c2:      []float64{0, 0, 0, 0, 0},
		d12:     []float64{0.3},
		d21:     []float64{0},
		x0:      []float64{-0.2633492442251587, 3.1483935195078256, 1.048611896334478, -1.9269690278950669, -0.19631269437664828},
		line:    1e-07,
		stepIdx: []int{8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000, 1, 5000, 12500, 33333, 50000, 100000}, stepRef: []float64{-3124.785707538283, -3106.1819050137765, -3100.9138425375418, -3099.154094320803, -3098.444886635481, -3098.112601990119, -3097.942214667912, -3097.850804455683, -3097.8007557180263, -3097.7731204308207, -3097.757802734642, -3097.749298723904, 102.88966687903932, -3142.7672011619215, -3112.5241118910526, -3099.154094320803, -3098.112601990119, -3097.749298723904},
		initialIdx: []int{0, 8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000, 1, 5000, 12500, 33333, 50000, 100000}, initialRef: []float64{-3.6513502528955475, 0.47398459462490555, 0.11490405814594895, 0.029661539159411048, 0.008613868072397087, 0.0029751118531384977, 0.0012360971093907486, 0.0005909144939868817, 0.00030628150589723284, 0.00016510772913412347, 9.05834560740532e-05, 5.0070039584665596e-05, 2.776126056524174e-05, 0.36281346483896926, 0.8433860730147499, 0.23212462599898298, 0.008613868072397087, 0.0012360971093907486, 2.776126056524174e-05},
	},
	// // hact/108 (LU cond(E) 4.44e+05)
	{name: "hact/108", n: 3, m: 1, p: 1, tau: 1.02,
		a:       []float64{-5.882442446390478e+07, -2.4303883697461882e+08, 3.669466565226447e+07, 3.455781122128817e+06, 1.427789649467781e+07, -2.155717599794357e+06, 1.7362346663066637e+07, 7.173423494591935e+07, -1.083063078035377e+07},
		b:       []float64{0.33986937504046655, 0.3873269862177917, 0.38349099573074996},
		c:       []float64{0.010749710324544828, -0.17962130410497573, -0.6056905134914834},
		d:       []float64{-0.5483921185349411},
		e:       []float64{0.274586180878363, -0.05635930122538562, 0.06687811300638216, -0.012915787355503559, 0.15209735073616296, 0.9866787409945827, 0.9328784227359939, -0.22123245629344393, 0.030200422664819766},
		b2:      []float64{0.38935033504042904, 0.22776704216536087, 0.8260627688794857},
		c2:      []float64{-1.2406629641803688, -0.303911571179597, -1.0382311323246118},
		d12:     []float64{0.5},
		d21:     []float64{0},
		x0:      []float64{-0.3945200848954711, 1.0342421023126387, 0.3676484331452414},
		line:    1e-07,
		stepIdx: []int{8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000}, stepRef: []float64{-0.6175467152203825, -0.6475050681566932, -0.7538070167267247, -0.8227341593554094, -0.8429297443968117, -0.8133385122468666, -0.7826160244211983, -0.7683637599815896, -0.7744102077465443, -0.7869317385630229, -0.7952345282819104, -0.7955849815187591},
		initialIdx: []int{0, 8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000}, initialRef: []float64{-0.4126940600635896, -0.16519921306298785, -0.07968137839450685, 0.011581447858225298, 0.005145216319481453, -0.006337861368668281, -0.018159629808947916, -0.014330691329517089, -0.004669524525668308, 0.0031985459897018232, 0.005157810179024595, 0.002650043549250351, -0.0005138234641411358},
	},
	// // dact/120 (LU cond(E) 5.807e+04)
	{name: "dact/120", n: 3, m: 1, p: 1, tau: 1.67,
		a:       []float64{-0.9426517370901629, -0.5731845193519949, -0.3126163222540689, 0.08380442972770927, -3.0612616501034666, 0.28431572510455466, -0.2985907259947228, -0.2300437275968839, -6.805794494287606e+08},
		b:       []float64{0.37527157077686224, -0.13088576396462004, -0.11350739941435539},
		c:       []float64{3.3088270902750683, 0.09282048434477064, -0.4130181527697173},
		d:       []float64{0.7849363091787078},
		e:       []float64{1, 0, 0, 0, 1, 0, 0, 0, 1.7220971997125184e-05},
		b2:      []float64{0.536159453137268, 0.5034018934105632, 0.2345108708684474},
		c2:      []float64{-0.0032275198731945842, 0.7575656732226931, -0.14887266320740955},
		d12:     []float64{0.5},
		d21:     []float64{0},
		x0:      []float64{0.4477127047659858, 0.2075780682527597, 0.8125829625444201},
		line:    1e-07,
		stepIdx: []int{8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000}, stepRef: []float64{1.4772434417013494, 1.8289001230276325, 1.9746891641634057, 2.041310794256659, 2.074505161003795, 2.0890044293429217, 2.096237117598707, 2.0997761876841388, 2.1014818668297828, 2.1023566873557655, 2.1027947907163873, 2.1030184653705537},
		initialIdx: []int{0, 8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000}, initialRef: []float64{1.1650599088623497, 0.6531302684219138, 0.30862723039627926, 0.21392948925325544, 0.10616146139742631, 0.059556955710892784, 0.03256659616778236, 0.016939809957816902, 0.009361516196841134, 0.005000494539364061, 0.0026717539381133034, 0.0014442589559883348, 0.0007702699550849117},
	},
	// strad1m-lft/408 (LU cond(E) 4.685e+05)
	{name: "strad1m-lft/408", n: 5, m: 1, p: 1, tau: 0.05,
		a:       []float64{-0.34404512385832675, 1.4352075716097035, 0.45421449707494266, -0.3932689622022516, -0.39210040782651834, 0.4743347339685429, -0.2962701297710905, -0.3551233384967813, -0.10098640633619219, -0.5220248068438879, -0.7194836314344998, 0.15700869646410284, -0.5770807277674525, -0.13924846043974534, 0.3623824078936051, 0.34889367224568923, -1.5420071764023637, 1.0214876922462557, 0.6714307934873877, 0.7633980393928934, 0.3090234086169098, -0.3368303941027101, -0.011559598090439967, -0.7785711692000579, 0.3739986047354044},
		b:       []float64{-0.6132805778098812, -0.8691549613677807, 0.8118729320316119, 0.19533408459514748, 0.1326684240951387},
		c:       []float64{0.8505994642247536, -0.8288782144108058, 0.3845968430896788, 1.4848677937026082, -0.8330813354357289},
		d:       []float64{0},
		e:       []float64{0.18512898174794853, -0.4222739508989457, 0.09327244284879346, -0.09505071911851722, 0.31513260582154884, -0.009327866849790185, 0.028261761467469042, -0.04898387384879451, -0.07481680182616086, 0.05048492425757875, 0.04665390702388078, -0.13909930005761004, 0.23458270350725385, 0.3563466065049511, -0.2375923155754498, -0.27089107877007546, 0.6519895683564885, -0.35699965242286336, -0.2580068326651591, -0.13016436220605698, -0.08288943336421101, 0.14597598881774293, 0.2357750015109988, 0.5426230782660928, -0.5579512741147277},
		b2:      []float64{-1.3921649485441812, -1.1171105402958275, 0.3196439083575463, 1.2350740534190883, 0.44738634518145615},
		c2:      []float64{0, 0, 0, 0, 0},
		d12:     []float64{0.3},
		d21:     []float64{0},
		x0:      []float64{-0.2988769078616007, 0.9677044939970258, 0.3685932390539376, -0.10671314357143591, -0.26460530348867806},
		line:    1e-07,
		stepIdx: []int{8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000, 1, 5000, 12500, 33333, 50000, 100000}, stepRef: []float64{-0.003266764857595113, 0.4811877016342648, 0.7460305411806696, 0.8921735906281576, 0.9731559033042813, 1.0181102481329847, 1.043076294216565, 1.0569477741114093, 1.064656566390273, 1.0689397266099379, 1.0713199634750212, 1.072642836144313, 0.045781635251425576, -0.2980882157582548, 0.2757030697073424, 0.8921735906281576, 1.0181102481329847, 1.072642836144313},
		initialIdx: []int{0, 8333, 16666, 25000, 33333, 41666, 50000, 58333, 66666, 75000, 83333, 91666, 100000, 1, 5000, 12500, 33333, 50000, 100000}, initialRef: []float64{-0.8525910850937155, 0.02848255593015361, 0.08207914896399443, 0.060863172309389944, 0.03733430949059069, 0.02155603059891739, 0.012164539049750194, 0.006803010213834082, 0.0037904846597363586, 0.002108600092671451, 0.0011723305350317852, 0.0006516171078244239, 0.00036212397809030124, -0.8428125013075715, -0.07276182326388715, 0.0753047251288786, 0.03733430949059069, 0.012164539049750194, 0.00036212397809030124},
	},
}

func bandLFTRowNamed(t testing.TB, name string) stiffLFTRow {
	t.Helper()
	for _, r := range bandLFTRows {
		if r.name == name {
			return r
		}
	}
	return stiffLFTRowNamed(t, name)
}

// bandLsimStepRel is the largest error of Lsim of a unit step (from x0,
// nil for rest) on 201 samples at dt, relative to the peak of the 320-bit
// method of steps over the samples off the delay grid.
func bandLsimStepRel(t *testing.T, what string, sys *System, x0 []float64, dt float64) (float64, error) {
	t.Helper()
	const nt = 201
	tt := make([]float64, nt)
	u := mat.NewDense(nt, 1, nil)
	for k := range nt {
		tt[k] = float64(k) * dt
		u.Set(k, 0, 1)
	}
	var x *mat.VecDense
	if x0 != nil {
		x = mat.NewVecDense(len(x0), x0)
	}
	resp, err := Lsim(sys, u, tt, x)
	if resp == nil || resp.Y == nil {
		t.Fatalf("%s: no response: %v", what, err)
	}
	o := newLFTStepOracle(t, sys)
	worst, peak := 0.0, 0.0
	for k := 10; k < nt; k += 10 {
		ref, ok := lsimStepsOracle(o, sys, []lsimStep{{0, 0, 1}}, x0, tt[k])
		if !ok {
			continue
		}
		worst = math.Max(worst, math.Abs(resp.Y.At(0, k)-ref[0]))
		peak = math.Max(peak, math.Abs(ref[0]))
	}
	return worst / peak, err
}

// bandOracleRel is the worst error of resp at the samples idx against the
// modal oracle at resp.T (Step if x0 is nil, else Initial from x0), relative
// to the oracle's peak there; resp's grid follows the eigenvalues, which
// move between arm64 and Rosetta.
func bandOracleRel(t *testing.T, what string, sys *System, resp *TimeResponse, idx []int, x0 []float64) float64 {
	t.Helper()
	if resp == nil || resp.Y == nil {
		t.Fatalf("%s: no response", what)
	}
	o := newLFTStepOracle(t, sys)
	steps := []lsimStep{{0, 0, 1}}
	if x0 != nil {
		steps = nil
	}
	worst, peak := 0.0, 0.0
	for _, k := range idx {
		if k >= len(resp.T) {
			t.Fatalf("%s: %d samples, reference at %d", what, len(resp.T), k)
		}
		ref, ok := lsimStepsOracle(o, sys, steps, x0, resp.T[k])
		if !ok {
			continue
		}
		worst = math.Max(worst, math.Abs(resp.Y.At(0, k)-ref[0]))
		peak = math.Max(peak, math.Abs(ref[0]))
	}
	return worst / peak
}

// In the band, Step, Initial and Lsim of an internal-delay descriptor come
// from the certified parts of G (FW6QOL): strad1m-lft/212, the LU fold off
// its core by 1.2e-3 to 4.3e-3 with nil before, and hact/108 on an active
// loop, Lsim with and without x0, are nil within the line.
func TestTimeResponseInternalDelayBandDescriptorCertifiedParts(t *testing.T) {
	skipSlowUnderRace(t)
	r := stiffLFTRowNamed(t, "strad1m-lft/212")
	sys := r.system(t)
	st, err := Step(sys, 0)
	if err != nil {
		t.Fatalf("%s Step: %v", r.name, err)
	}
	if rel := stiffLFTRowRel(t, r.name+" Step", st, r.stepIdx, r.stepRef); rel > r.line {
		t.Errorf("%s: Step off the core by %.3g, line %.3g", r.name, rel, r.line)
	}
	rel, err := bandLsimStepRel(t, r.name+" Lsim", sys, nil, 1e-2)
	if err != nil || rel > r.line {
		t.Errorf("%s: Lsim dt 1e-2 err %v, off by %.3g, line %.3g", r.name, err, rel, r.line)
	}
	r = bandLFTRowNamed(t, "hact/108")
	sys = r.system(t)
	st, err = Step(sys, 0)
	if err != nil {
		t.Fatalf("%s Step: %v", r.name, err)
	}
	if rel := bandOracleRel(t, r.name+" Step", sys, st, r.stepIdx, nil); rel > r.line {
		t.Errorf("%s: Step off by %.3g, line %.3g", r.name, rel, r.line)
	}
	in, err := Initial(sys, mat.NewVecDense(r.n, r.x0), 0)
	if err != nil {
		t.Fatalf("%s Initial: %v", r.name, err)
	}
	if rel := bandOracleRel(t, r.name+" Initial", sys, in, r.initialIdx, r.x0); rel > r.line {
		t.Errorf("%s: Initial off by %.3g, line %.3g", r.name, rel, r.line)
	}
	for _, x0 := range [][]float64{nil, r.x0} {
		rel, err := bandLsimStepRel(t, r.name+" Lsim", sys, x0, 1e-2)
		if err != nil || rel > r.line {
			t.Errorf("%s: Lsim dt 1e-2 (x0 %t) err %v, off by %.3g, line %.3g", r.name, x0 != nil, err, rel, r.line)
		}
	}
}

func TestTimeResponseInternalDelayBandDescriptorMargin(t *testing.T) {
	r := bandLFTRowNamed(t, "strad1m-lft/336")
	sys := r.system(t)
	x0 := mat.NewVecDense(r.n, r.x0)
	for _, x := range []*mat.VecDense{nil, x0} {
		sp, ok, err := newStiffLFTSplitWithin(sys, x, 1)
		if err != nil || !ok || sp == nil || sp.refused != nil || len(sp.parts) < 2 {
			t.Fatalf("expected a certified split with x0 %t: %v", x != nil, err)
		}
	}
	st, err := Step(sys, 0)
	if err != nil || st == nil {
		t.Fatalf("%s Step: %v", r.name, err)
	}
	if rel := stiffLFTRowRel(t, r.name+" Step", st, r.stepIdx, r.stepRef); rel > r.line {
		t.Errorf("%s: Step off the core by %.3g, line %.3g", r.name, rel, r.line)
	}
	in, err := Initial(sys, x0, 0)
	if err != nil || in == nil {
		t.Fatalf("%s Initial: %v", r.name, err)
	}
	if rel := stiffLFTRowRel(t, r.name+" Initial", in, r.initialIdx, r.initialRef); rel > r.line {
		t.Errorf("%s: Initial off the core by %.3g, line %.3g", r.name, rel, r.line)
	}
	tt, u := stiffLFTLsimInput(1e-2)
	ls, err := Lsim(sys, u, tt, nil)
	if err != nil || ls == nil {
		t.Fatalf("%s Lsim: %v", r.name, err)
	}
}

// A step well below the inverse fast pole keeps the LU fallback finite.
const refusedBandStep = 1e-20

func refusedBandDelay(t *testing.T) *System {
	t.Helper()
	sys := bandRefusedCases[0].sys(t)
	n, _, _ := sys.Dims()
	err := sys.SetInternalDelay([]float64{5 * refusedBandStep}, mat.DenseCopyOf(sys.B), mat.NewDense(1, n, nil), mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestTimeResponseInternalDelayBandDescriptorRefusedSplit(t *testing.T) {
	sys := refusedBandDelay(t)
	n, _, _ := sys.Dims()
	x0 := mat.NewVecDense(n, nil)
	x0.SetVec(0, 1)
	for _, x := range []*mat.VecDense{nil, x0} {
		sp, _, err := newStiffLFTSplitWithin(sys, x, 1)
		if err != nil || sp == nil || !errors.Is(sp.refused, ErrSchurFailed) {
			t.Fatalf("expected a refused split with x0 %t: %v", x != nil, err)
		}
	}
	st, err := Step(sys, 10*refusedBandStep)
	requireStiffLFTResponse(t, "Step", st, err, true)
	in, err := Initial(sys, x0, 10*refusedBandStep)
	requireStiffLFTResponse(t, "Initial", in, err, true)
	tt, u := stiffLFTLsimInput(refusedBandStep)
	ls, err := Lsim(sys, u, tt, nil)
	requireStiffLFTResponse(t, "Lsim", ls, err, true)
	opts := C2DOptions{Method: C2DMethodTustin}
	if _, _, err := sys.C2DMap(refusedBandStep, opts); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("C2DMap Tustin: %v, want ErrAccuracyUnverified", err)
	}
	if _, err := sys.C2D(refusedBandStep, opts); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("C2D Tustin: %v, want ErrAccuracyUnverified", err)
	}
}

// In the band only the certified parts return nil (FW6QOL C6): dact/120,
// whose diagonal E equilibration makes well conditioned, so that the parts
// do not apply, returns the LU fold's response with ErrAccuracyUnverified
// from Step, Initial and Lsim (with and without x0); the fold is off by
// 4e-4 to 6e-4 there. Impulse keeps the fold with nil.
func TestTimeResponseInternalDelayBandDescriptorFoldUnverified(t *testing.T) {
	r := bandLFTRowNamed(t, "dact/120")
	sys := r.system(t)
	x0 := mat.NewVecDense(r.n, r.x0)
	st, err := Step(sys, 0)
	requireStiffLFTResponse(t, r.name+" Step", st, err, true)
	in, err := Initial(sys, x0, 0)
	requireStiffLFTResponse(t, r.name+" Initial", in, err, true)
	tt, u := stiffLFTLsimInput(1e-2)
	for _, x := range []*mat.VecDense{nil, x0} {
		ls, err := Lsim(sys, u, tt, x)
		requireStiffLFTResponse(t, r.name+" Lsim", ls, err, true)
	}
	if _, err := Impulse(sys, 0); err != nil {
		t.Errorf("%s: Impulse: %v", r.name, err)
	}
}

// Every exit of the band split that leaves the LU fold, other than a
// refused split, carries an unverified verdict (FW6QOL C6): the parts not
// applying, a part without a real Schur form, an assembly that fails.
func TestStiffLFTSplitBandFoldVerdict(t *testing.T) {
	sp := &stiffLFTSplit{cond: 5e4}
	if !sp.band() {
		t.Fatal("cond 5e4 not in the band")
	}
	if v := sp.foldVerdict(false); !v.uncertified || v.refused != nil {
		t.Errorf("band exit verdict %+v, want uncertified", v)
	}
	refused := errStiffInseparable()
	sp.refused = refused
	if v := sp.foldVerdict(false); v.refused != refused {
		t.Errorf("refused band verdict %+v", v)
	}
	if (&stiffLFTSplit{cond: foldAccurateECond}).band() {
		t.Error("foldAccurateECond in the band")
	}
}

// Parts of a band split that cannot be put in real Schur form leave the
// response to the LU fold, unverified (FW6QOL C6): strad1m-lft/212's split with its
// last part replaced by a full 3-state part holding a NaN.
func TestStiffLFTSplitBandSampledPartsSchurFailure(t *testing.T) {
	sys := stiffLFTRowNamed(t, "strad1m-lft/212").system(t)
	sp, ok, err := newStiffLFTSplitWithin(sys, nil, 1)
	if !ok || err != nil || !sp.band() || len(sp.parts) < 2 {
		t.Fatalf("split: ok %t err %v", ok, err)
	}
	if _, _, ok, v := sp.sampledParts(); !ok || v.uncertified {
		t.Fatalf("parts: ok %t verdict %+v", ok, v)
	}
	sp, _, _ = newStiffLFTSplitWithin(sys, nil, 1)
	bad, err := New(mat.NewDense(3, 3, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}), mat.NewDense(3, 1, []float64{1, 0, 0}), mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	bad.A.Set(1, 1, math.NaN())
	sp.parts[len(sp.parts)-1] = bad
	if out, _, ok, v := sp.sampledParts(); ok || out != nil || !v.uncertified {
		t.Errorf("NaN part: ok %t verdict %+v, want the fold unverified", ok, v)
	}
}

func TestTimeResponseInternalDelayBandDescriptorPartsHoldGate(t *testing.T) {
	r := bandLFTRowNamed(t, "strad1m-lft/408")
	sys := r.system(t)
	st, err := Step(sys, 0)
	if err != nil {
		t.Fatal(err)
	}
	in, err := Initial(sys, mat.NewVecDense(r.n, r.x0), 0)
	if err != nil {
		t.Fatal(err)
	}
	if st == nil || in == nil || len(st.T) == 0 || len(in.T) == 0 {
		t.Fatal("missing response")
	}
	// C2 and D21 vanish, so the oracle can skip every delay interval.
	if !allZeroDense(sys.LFT.C2) || !allZeroDense(sys.LFT.D21) {
		t.Fatal("expected zero delayed input")
	}
	r.tau = 2 * math.Max(st.T[len(st.T)-1], in.T[len(in.T)-1])
	core := r.system(t)
	for _, tc := range []struct {
		name   string
		resp   *TimeResponse
		idx    []int
		ref, x []float64
	}{{"Step", st, r.stepIdx, r.stepRef, nil}, {"Initial", in, r.initialIdx, r.initialRef, r.x0}} {
		var rel float64
		if runtime.GOARCH == "arm64" {
			rel = stiffLFTRowRel(t, tc.name, tc.resp, tc.idx, tc.ref)
		} else {
			rel = bandOracleRel(t, tc.name, core, tc.resp, tc.idx, tc.x)
		}
		if !(rel <= r.line) {
			t.Errorf("%s: %s off the core by %.3g, line %.3g", r.name, tc.name, rel, r.line)
		}
	}
	nt := len(st.T)
	u := mat.NewDense(nt, 1, nil)
	for k := range nt {
		u.Set(k, 0, 1)
	}
	ls, err := Lsim(sys, u, st.T, nil)
	if err != nil {
		t.Fatal(err)
	}
	if ls == nil || ls.Y == nil || len(ls.T) != nt {
		t.Fatal("missing Lsim response")
	}
	worst, peak := 0.0, 0.0
	for k := range nt {
		worst = math.Max(worst, math.Abs(ls.Y.At(0, k)-st.Y.At(0, k)))
		peak = math.Max(peak, math.Abs(st.Y.At(0, k)))
	}
	if !(worst <= r.line*peak) {
		t.Errorf("%s: Lsim of a unit step off Step by %.3g", r.name, worst/peak)
	}
}

// partsHoldVerdict on band parts (FW6QOL C4): hact/108's ZOH model of its
// certified parts at Step's grid passes holdGate, and with C scaled by
// 1 + 1e-4 it does not (it first fails between 1e-6 and 1e-5).
func TestPartsHoldVerdictBandFollowsHoldGate(t *testing.T) {
	sys := bandLFTRowNamed(t, "hact/108").system(t)
	sp, ok, err := newStiffLFTSplitWithin(sys, nil, 1)
	if !ok || err != nil || !sp.band() {
		t.Fatalf("split: ok %t err %v", ok, err)
	}
	ex, _, ok := sp.explicit()
	if !ok {
		t.Fatal("no parts")
	}
	_, dt, err := newTimeResponsePlanner(ex).grid(autoHorizon(sys, 0), 0)
	if err != nil {
		t.Fatal(err)
	}
	disc, err := ex.c2dUnguarded(dt, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if v := partsHoldVerdict(sys, disc); v.uncertified {
		t.Errorf("unscaled: %s", v.why)
	}
	disc.C.Scale(1+1e-4, disc.C)
	if v := partsHoldVerdict(sys, disc); !v.uncertified {
		t.Error("C scaled by 1 + 1e-4: verdict nil")
	}
}

// C2DMap of strad1m-lft/212 routes to the certified parts of G as C2D does
// (FW6QOL C1): the same model and class, with G. C2D's DC bar is checked by
// the internalDelayDCGateRows classes.
func TestC2DMapInternalDelayBandDescriptorParts(t *testing.T) {
	for _, r := range internalDelayDCGateRows {
		if r.name != "strad1m-lft:lft/212" && r.name != "strad1m-lft:lftc/212" {
			continue
		}
		sys, err := NewDescriptor(r.A, r.B, r.C, r.D, r.E, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInternalDelay(r.tau, r.B2, r.C2, r.D12, r.D21, r.D22); err != nil {
			t.Fatal(err)
		}
		for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
			d, err := sys.C2D(1e-2, C2DOptions{Method: m})
			if err != nil {
				t.Fatalf("%s %s: C2D: %v", r.name, m, err)
			}
			dm, G, errm := sys.C2DMap(1e-2, C2DOptions{Method: m})
			if errm != nil || G == nil || !mat.Equal(dm.A, d.A) || !mat.Equal(dm.B, d.B) || !mat.Equal(dm.C, d.C) || !mat.Equal(dm.D, d.D) {
				t.Errorf("%s %s: C2DMap err %v, G %t, or model unlike C2D's", r.name, m, errm, G != nil)
			}
		}
	}
}

func TestC2DUnguardedInternalDelayBandRefusedSplit(t *testing.T) {
	sys := refusedBandDelay(t)
	if sp, _, _ := newStiffLFTSplitWithin(sys, nil, stiffSplitLimit(C2DMethodZOH, false)); sp == nil || sp.refused == nil {
		t.Fatal("expected a refused split")
	}
	d, err := sys.c2dUnguarded(refusedBandStep, C2DOptions{})
	if err != nil || d == nil {
		t.Fatalf("c2dUnguarded: %v", err)
	}
}
