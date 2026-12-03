package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// denseSweepWorst is the largest |G − r|/(√ε·max(scale, T) + δ_data) over
// n log-spaced axis points in [lo, hi], G the 320-bit stored response, r
// eval's entries, at points GEPP determines (η < 1) outside the windows
// guarding each entry: the census bar, between the certificate's points.
func denseSweepWorst(t *testing.T, sys *System, tf *TransferFunc, eval func(s complex128) []complex128, lo, hi float64, n int) (float64, complex128) {
	t.Helper()
	_, m, p := sys.Dims()
	_, poles, _, _, ok := tfShape(tf)
	if !ok {
		t.Fatal("tfShape failed")
	}
	tol := math.Sqrt(eps())
	win := tfPoleWindows(tf, poles, tol)
	worst, at := 0.0, complex128(0)
	for k := range n {
		s := axisPoint(sys.Dt != 0, lo*math.Pow(hi/lo, float64(k)/float64(n-1)))
		full := newPencilBoundedResponse(sys, []complex128{s})
		if !full.ok[0] || !(full.eta[0] < 1) || win.pole.contain(s) {
			continue
		}
		g := storedResponse320(sys, s)
		r := eval(s)
		if g == nil || len(r) != p*m {
			t.Fatalf("no response at %v", s)
		}
		for i := range p {
			scale := 0.0
			for j := range m {
				scale = math.Max(scale, math.Max(cmplx.Abs(r[i*m+j]), cmplx.Abs(g[i][j])))
			}
			for j := range m {
				if win.guards(s, i, j) {
					continue
				}
				e := i*m + j
				d := cmplx.Abs(g[i][j]-r[e]) - eps()*cmplx.Abs(g[i][j]) - 4*eps()*cmplx.Abs(r[e])
				q := d / (tol*math.Max(scale, full.terms[e]+full.dTer[e]) + full.data[e])
				if math.IsNaN(q) {
					q = math.Inf(1)
				}
				if q > worst {
					worst, at = q, s
				}
			}
		}
	}
	return worst, at
}

func tfEntriesAt(tf *TransferFunc) func(s complex128) []complex128 {
	return func(s complex128) []complex128 {
		var out []complex128
		for i := range tf.Den {
			d := newBigDen(tf.Den[i], s)
			for j := range tf.Num[i] {
				v, ok := d.quo(tf.Num[i][j], s)
				if !ok {
					v = cmplx.Inf()
				}
				out = append(out, v)
			}
		}
		return out
	}
}

func zpkEntriesAt(z *ZPK) func(s complex128) []complex128 {
	return func(s complex128) []complex128 {
		v, err := z.Eval(s)
		if err != nil {
			return nil
		}
		var out []complex128
		for i := range v {
			out = append(out, v[i]...)
		}
		return out
	}
}

// requireNilWithinDenseSweep fails when TransferFunction or ZPKModel of
// sys returns nil with a response past the bar on the dense sweep.
func requireNilWithinDenseSweep(t *testing.T, sys *System, lo, hi float64) {
	t.Helper()
	res, err := sys.TransferFunction(nil)
	if res == nil {
		t.Fatalf("TransferFunction: no result: %v", err)
	}
	if err == nil {
		if w, at := denseSweepWorst(t, sys, res.TF, tfEntriesAt(res.TF), lo, hi, 400); w > 1 {
			t.Errorf("TransferFunction nil but %.3g× the bar at %v", w, at)
		}
	} else if !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("TransferFunction: %v", err)
	}
	zr, zerr := sys.ZPKModel(nil)
	if zr == nil && zerr == nil {
		t.Fatal("ZPKModel: nil result with nil error")
	}
	if zerr == nil {
		if w, at := denseSweepWorst(t, sys, res.TF, zpkEntriesAt(zr.ZPK), lo, hi, 400); w > 1 {
			t.Errorf("ZPKModel nil but %.3g× the bar at %v", w, at)
		}
	}
}

// TestTransferFunctionDescriptorGuardedStretchJudged: kd family seed 200
// (XF4IFE), an improper index chain whose TF numerator has zeros at
// ±56.6 + 56.3i with rounding windows reaching the axis up to 103.5i.
// The response just past that exit is 3.4× the bar (107i), and the next
// scheduled point, 197i, reads 0.12×, so base certified the TF with nil.
// 100i, inside the window, is determined but unverified, so the stretch
// to 197i is bisected and refuted; TransferFunction then returns a TF
// within 0.008× the bar.
func TestTransferFunctionDescriptorGuardedStretchJudged(t *testing.T) {
	A := mat.NewDense(7, 7, []float64{1.9057922917755032, 1.65102977572173, -3.5906103824375686, -0.9093783971529023, 0.08807571273641303, -4.249708233569052, -0.6734510783949961, -1.0505596627081362, -0.29262058094789284, -4.186633318083158, -1.2503985459425704, 0.1611418942321724, -2.3399271211874124, -0.03404423345154154, 6.9492390352430045, 2.0657719156882894, -0.8805008835177188, 3.338325126482913, -1.125953482807458, -4.080380325506394, -3.684890577474131, -0.5944959965438592, 0.6183054731202557, -0.6508838557488905, 0.33033538663845075, -2.3344066260567966, -1.1506598633973857, -2.4013853786884628e-05, 4.81597621601619, 1.6638770618003145, 1.20759985195146, 0.820195293518612, 0.5959508330570065, -1.9233047222125674, -1.0539716988501195, -3.106442657167515, -0.39411653511479905, -1.7204127769959379, 0.11252778490119779, 1.0624495624794688, -0.15756955185021215, 0.4963988639417133, 1.8298282199543199, 0.07914355824728643, 1.7379037592248587, -0.39904925203099406, -4.294005404562341, 1.100700854085994, -0.6166832603897341})
	B := mat.NewDense(7, 1, []float64{0.06166329759713322, 0.8821392111098829, 3.638555630568339, -0.1987226040672664, -0.7642063633201251, -0.07906943341400814, 2.2977927177673645})
	C := mat.NewDense(1, 7, []float64{4.392530821616523, -0.2700299318482829, -1.6312446279538375, -0.3463970191074437, 2.363160522670167, -2.5044622201441284, -0.7251467134322284})
	D := mat.NewDense(1, 1, []float64{0.3})
	E := mat.NewDense(7, 7, []float64{1.805900064675303, 0.4349486830562013, 0.6818910969546713, 1.889143537334406, 2.6235001387788137, -0.2713311648875819, -1.1188209793348773, 0.7932493756319805, -0.5314852986824328, 0.6456908290267674, -1.0675987199520398, 1.6858729077042636, 1.3015083348726146, 0.05859533102831914, -0.953404568394848, -1.4829298680390377, 2.334440835859036, -0.23733011799982592, -1.4639715710930756, 2.9604001108273867, 0.702854862399537, 1.2896392594640054, 1.0439623630586838, 0.05911494698695436, 2.877987106882997, 1.168852112443849, -1.7458296239462976, -1.129215446540824, 0.8975051095098986, 0.842859978337072, 1.18289218234988, 2.353121530959685, 0.29377992642240536, -0.3907968317995172, -0.8660116445926768, 1.1554193861976958, 0.2174864770123495, -0.3276037141286644, -0.47495517797268627, 1.8939403094604643, -0.3765984056790681, -0.21337103137208946, -3.366250736429807, 0.589184057332165, -2.260424640415517, -0.2247470680452963, -4.257861288185669, -1.037582591162533, 0.07765525516113829})
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	base := &TransferFunc{
		Num: [][][]float64{{{0.0009140848945178457, -0.0012772724691890724, -0.002071529579181285, -0.5933199468477454, 36895.6516974331, -17098.934374074222}}},
		Den: [][]float64{{1, 31439.540526568027, -22589.808319900232}},
	}
	if w, at := denseSweepWorst(t, sys, base, tfEntriesAt(base), 104, 145, 40); w <= 1 {
		t.Fatalf("frozen base TF within the bar past the window exit (%.3g× at %v)", w, at)
	}
	if ok, _, why := descriptorTFJudgeWhy(sys, base, nil); ok {
		t.Error("base TF certified despite exceeding the bar past the window exit")
	} else {
		t.Log(why)
	}
	requireNilWithinDenseSweep(t, sys, 1e-3, 1392)
}

// TestTransferFunctionDescriptorUnverifiedGapJudged: sst family seed 293
// as drawn on amd64 (XF4IFE). Its TF, frozen from amd64, reads 0.94× and
// 0.87× the bar at the scheduled points 6.5i and 10i, both within the
// data's rounding but unverified, and 1.17× between them (7.7i); base
// certified it with nil. Bisecting the stretch between unverified points
// refutes it.
func TestTransferFunctionDescriptorUnverifiedGapJudged(t *testing.T) {
	A := mat.NewDense(8, 8, []float64{-437308.971974762, 38631.537419991015, -10161.724256614394, 408009.2319855661, -569311.6270523891, -385496.11672741285, -201310.22083918905, 383448.41481010756, -348949.2952252472, 30821.83167810104, -8108.625199458423, 325566.2195422479, -454275.4326151339, -307598.75873110164, -160630.95312359458, 305964.6305196968, 147344.19759518778, -13011.498278017414, 3430.0314499912038, -137473.23784540527, 191818.77274278592, 129888.71535558347, 67826.55027187879, -129191.72396832376, 244656.52066971763, -21611.862310932564, 5688.056844487438, -228268.54620287477, 318510.7045863581, 215671.13204216684, 112622.32975931866, -214532.36804264568, -237444.37381229195, 20974.74474515075, -5518.672026115218, 221537.08741937278, -309113.1489399966, -209308.224430588, -109301.30727447086, 208200.8832490424, 396274.2717598971, -35003.931091197344, 9222.344300990702, -369735.15853960585, 515883.72206156666, 349329.6075873332, 182422.3164626144, -347475.89445998817, -64487.10366151803, 5694.921936116137, -1500.0870847601386, 60166.20024448486, -83954.08909136444, -56847.74492244195, -29684.92039789331, 56541.347234973, -217336.7271759384, 19194.678550149627, -5056.448726121141, 202782.06460854466, -282938.9240994896, -191585.72601385126, -100044.40569466948, 190566.49565164268})
	B := mat.NewDense(8, 1, []float64{-2.5489957911022234, -1.9979167547794874, 0.9581035874999458, 1.0964593426205544, -1.4192970370841607, 2.161229714608791, -0.398412986985936, -1.3237171280018927})
	C := mat.NewDense(1, 8, []float64{0.20295874819829973, 1.2409030050926166, 4.054014158850009, -5.266045471690665, 0.6088092542520902, 1.1684390771961377, -3.33139333083774, -4.12544171498073})
	D := mat.NewDense(1, 1, []float64{-1.2004636653345122})
	E := mat.NewDense(8, 8, []float64{-2.4148507431600024, -0.7474003637161973, -2.6366106030312366, 2.104934748566772, 0.7893228538181936, -3.4009847094060954, -3.294107350452589, 1.5267323308634568, -2.894291712229322, 1.1647099688003617, -1.7581954040436094, 4.50018695130703, 3.255509953633386, -0.2215753897024481, -0.6093095931424443, 5.119214241948766, 1.148828576067594, -1.5423109006037272, -3.5608440727056805, 0.423663307343394, 1.0678062314853605, -2.438771658750858, -0.6376125764915177, -2.062932310807935, 0.5400280640482349, 3.652471070382056, 4.3771464833849, 0.29258479333076326, 0.5983407118891918, 3.5964257444849186, 1.664972656481155, 4.157287797886505, -1.4059813921341793, 1.9839683716949557, 0.873997229410838, 1.5053710831802136, -1.1404701596542983, -1.5867909213726186, -0.9357887549324924, 1.0281547905942139, -2.38494781739341, -2.210631651362468, 3.9566743894002236, -2.9428401787361382, -1.6790203586361376, 4.783882119404414, 2.4642857075857627, -5.635989636664377, -0.6336619678377909, -0.21697041101164397, 0.4614963653573981, 0.9045200669593154, 0.07971495629201769, 1.374152257429359, 0.850297569592124, 1.3299081169391338, -3.395730994150598, 2.5340510073563673, 1.797732746473708, 1.4768462500679158, 3.7588301361545025, 2.3297071713184208, -0.716149168056889, 4.973687640445168})
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	base := &TransferFunc{
		Num: [][][]float64{{{-2.9943389495525396e-05, 10.459143933649578, -5.3768226421076255, -9.704689268951027, -28.165391640192517, 416894.1139680107, -301673.447622595, -1.578033275674294e+06}}},
		Den: [][]float64{{1, -349298.38601315126, 285947.03020904574, 1.3736426752365963e+06}},
	}
	if w, at := denseSweepWorst(t, sys, base, tfEntriesAt(base), 6.6, 9.5, 30); w <= 1 {
		t.Fatalf("frozen base TF within the bar between 6.5i and 10i (%.3g× at %v)", w, at)
	}
	if ok, _, why := descriptorTFJudgeWhy(sys, base, nil); ok {
		t.Error("base TF certified despite exceeding the bar between unverified points")
	} else {
		t.Log(why)
	}
	requireNilWithinDenseSweep(t, sys, 1e-3, 12.644207375185122)
}

func TestGapMidpoints(t *testing.T) {
	for _, discrete := range []bool{false, true} {
		at := func(w float64) complex128 { return axisPoint(discrete, w) }
		seen := map[complex128]bool{at(0.1): true, at(0.4): true, at(1.6): true, at(3): true}
		if discrete {
			seen[1], seen[cmplx.Rect(1, -0.2)] = true, true
		} else {
			seen[0], seen[complex(0, -0.2)], seen[complex(0.5, 0.5)] = true, true, true
		}
		mids, ends := gapMidpoints(seen, map[complex128]bool{at(0.4): true}, discrete)
		want := []float64{0.2, 0.8}
		wantEnds := [][2]complex128{{at(0.1), at(0.4)}, {at(0.4), at(1.6)}}
		if len(mids) != len(want) {
			t.Fatalf("discrete %v: got %v, want frequencies %v", discrete, mids, want)
		}
		for k, s := range mids {
			if w, ok := axisFrequency(s, discrete); !ok || math.Abs(w-want[k]) > 1e-15 {
				t.Errorf("discrete %v: midpoint %d: %v, want frequency %g", discrete, k, s, want[k])
			}
			if ends[k] != wantEnds[k] {
				t.Errorf("discrete %v: midpoint %d ends %v, want %v", discrete, k, ends[k], wantEnds[k])
			}
		}
	}
}

// TestDescriptorScheduleBisectsUnverifiedStretch: every point is
// verified except those in [10, 10^1.5], unverified with worst
// wf(w), and those above 10^3, undetermined. A flat or rising worst
// gets one midpoint (10^1.25) and no more; a tent peaking at 10^1.33 makes
// 10^1.25 and then 10^1.375 bumps, so the third round judges 10^1.3125,
// where a refutation is found. The undetermined stretch is not bisected.
func TestDescriptorScheduleBisectsUnverifiedStretch(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	tf := &TransferFunc{Num: [][][]float64{{{1}}}, Den: [][]float64{{1, 1}}}
	lo, hi := 10.0, math.Pow(10, 1.5)
	run := func(wf func(w float64) float64, refute func(w float64) bool) (bool, []float64) {
		var inside []float64
		mk := func([]complex128) pointJudge {
			return func(pts []complex128, _ bool) []descriptorTFPoint {
				out := make([]descriptorTFPoint, len(pts))
				for k, s := range pts {
					w, ok := axisFrequency(s, false)
					switch {
					case ok && refute(w):
						out[k] = descriptorTFPoint{determined: true, refuted: true}
					case ok && w >= lo && w <= hi:
						out[k] = descriptorTFPoint{determined: true, worst: wf(w)}
					case ok && w > 1e3:
						out[k] = descriptorTFPoint{}
					default:
						out[k] = descriptorTFPoint{determined: true, verified: true}
					}
					if ok && (w > lo && w < hi || w > 1e4 && w < math.Pow(10, 4.5)) {
						inside = append(inside, w)
					}
				}
				return out
			}
		}
		v, _, _ := descriptorScheduleWhy(sys, tf, mk, func() bool { return false })
		return v, inside
	}
	never := func(float64) bool { return false }
	v, inside := run(func(float64) float64 { return 0.5 }, never)
	if !v {
		t.Fatal("not verified with no refutation")
	}
	if len(inside) != 1 || math.Abs(math.Log10(inside[0])-1.25) > 1e-12 {
		t.Fatalf("flat worst: judged %v inside, want only 10^1.25", inside)
	}
	v, inside = run(func(w float64) float64 { return math.Log10(w) - 0.9 }, never)
	if !v || len(inside) != 1 {
		t.Fatalf("rising worst: verified %v, judged %v inside, want only 10^1.25", v, inside)
	}
	tent := func(w float64) float64 { return 0.5 - 0.4*math.Abs(math.Log10(w)-1.33) }
	third := func(w float64) bool { return math.Abs(math.Log10(w)-1.3125) < 1e-12 }
	v, inside = run(tent, never)
	if !v {
		t.Fatal("tent: not verified with no refutation")
	}
	if !slices.ContainsFunc(inside, third) {
		t.Fatalf("tent: 10^1.3125 not judged: %v", inside)
	}
	if v, _ := run(tent, third); v {
		t.Error("refutation at the third-round midpoint missed")
	}
}

// TestDescriptorScheduleShortStaysShort: only points strictly inside
// (10, 10^1.5) and (100, 10^2.5), where no scheduled point lies, verify,
// so the count is short; bisection midpoints there would meet it, but
// they are judged only once the count is met.
func TestDescriptorScheduleShortStaysShort(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	tf := &TransferFunc{Num: [][][]float64{{{1}}}, Den: [][]float64{{1, 1}}}
	mk := func([]complex128) pointJudge {
		return func(pts []complex128, _ bool) []descriptorTFPoint {
			out := make([]descriptorTFPoint, len(pts))
			for k, s := range pts {
				w, _ := axisFrequency(s, false)
				out[k] = descriptorTFPoint{determined: true, verified: w > 10 && w < math.Pow(10, 1.5) || w > 100 && w < math.Pow(10, 2.5), worst: 0.5}
			}
			return out
		}
	}
	if v, _, why := descriptorScheduleWhy(sys, tf, mk, func() bool { return false }); v || !strings.HasPrefix(why, "short") {
		t.Errorf("got %v %q, want short", v, why)
	}
}

// TestDescriptorScheduleMidpointsSkipExactEvaluation: the reduction case
// desc/184 leaves one bisection midpoint open; it is conceded without the
// exact evaluation, so the schedule fills no exact entry of the cache.
// The open midpoint depends on the arch's rounding; where none is open the
// test skips after the cache check.
func TestDescriptorScheduleMidpointsSkipExactEvaluation(t *testing.T) {
	saved := tfVerdictMemo
	tfVerdictMemo = false
	t.Cleanup(func() { tfVerdictMemo = saved })
	for _, k := range reductionDescriptorCases {
		if k.name != "desc/184" {
			continue
		}
		sys, err := NewDescriptor(k.a, k.b, k.c, k.d, k.e, 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.TransferFunction(nil)
		if err != nil {
			t.Fatal(err)
		}
		c := newPencilCache()
		open := 0
		mk := func(poles []complex128) pointJudge {
			j := pencilPointJudge(sys, res.TF, newTFRows(res.TF), c)(poles)
			return func(pts []complex128, exact bool) []descriptorTFPoint {
				out := j(pts, exact)
				for _, p := range out {
					if p.open && !exact {
						open++
					}
				}
				return out
			}
		}
		if v, _, why := descriptorScheduleWhy(sys, res.TF, mk, func() bool { return descriptorTFInfinityRefutesCached(sys, res.TF, c) }); !v {
			t.Fatalf("not verified: %s", why)
		}
		if len(c.exact) != 0 {
			t.Errorf("%d exact evaluations", len(c.exact))
		}
		if open == 0 {
			t.Skip("no open midpoint on this arch's rounding of desc/184")
		}
		return
	}
	t.Fatal("desc/184 not found")
}
