package controlsys

import (
	"errors"
	"math"
	"math/big"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStiffSplitNearDefectivePair(t *testing.T) {
	for _, k := range bandMarginCases {
		sys := k.sys(t)
		sp, ok := stiffDescriptorParts(sys)
		if !ok || len(sp.parts) < 2 || sp.within(1) != nil {
			t.Errorf("%s split into %d parts, budget %g, err %v", k.name, len(sp.parts), sp.zeta, sp.within(1))
		}
	}
}

func TestStiffSplitRefusalReason(t *testing.T) {
	var solve error
	for _, k := range bandRefusedCases {
		if k.name != "strad1m/69" {
			continue
		}
		sp, ok := stiffDescriptorParts(k.sys(t))
		if !ok {
			t.Fatal(k.name)
		}
		solve = sp.within(1)
	}
	limit := (stiffSplit{zeta: math.Nextafter(stiffHoldZeta, 1)}).within(stiffHoldZeta)
	for _, c := range []struct {
		err  error
		text string
	}{{solve, "Sylvester"}, {limit, "budget"}} {
		if !errors.Is(c.err, ErrSchurFailed) || !strings.Contains(c.err.Error(), c.text) {
			t.Errorf("got %v, want a Schur failure mentioning %s", c.err, c.text)
		}
	}
}

func TestC2DScaledDelayNearDefectivePair(t *testing.T) {
	for _, scale := range []float64{1, 0x1p-20} {
		sys, err := NewDescriptor(mat.NewDense(5, 5, []float64{
			-0.6582185609851878, -0.06215716082197448, 0.577907673590424, -0.7272488339786308, -0.3431784673444537,
			0.08771957449696242, 0.27043022809447065, 0.7081418931730259, 0.11476453279640557, -0.732866910672813,
			-0.34525899828671947, -0.9169345120829598, 0.27449371682641854, -0.050439704310437206, -0.41529918252682774,
			-0.3135037894728398, -0.14792672877909888, -0.6019700782645739, 0.37233485222154894, -0.5383537227409493,
			-0.009247486144801753, 1.6536348918668917, -1.4619733578663419, 0.3287683919708233, 0.18879046587160564,
		}), mat.NewDense(5, 1, []float64{-0.14210891887479254, -0.6224480504791005, 0.6764045902162855, -1.0767388897162822, 1.1858695586534995}), mat.NewDense(1, 5, []float64{-0.8321106724614962, -0.9842221988210912, -0.0246321165408262, -0.38405311511491663, -0.38093400144513073}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(5, 5, []float64{
			0.4261001524881548, 0.14499620442933686, 0.0479323410540588, 0.34593693523926966, 0.5013715509328982,
			0.08276832848505478, 0.12585573705761485, -0.09332258076264119, 0.06130187906682732, 0.12063998568816658,
			0.21002884697400342, 0.2512788090552611, -0.16526588139952997, 0.15967130243037597, 0.2899340126100013,
			0.28323517607832144, -0.05537339215997227, 0.1913112497128556, 0.23908571362891542, 0.29715847411316204,
			0.11057486777532012, -0.6038075692411151, 0.6863460639597494, 0.12842688725764362, -0.02256685145459933,
		}), 0)
		if err != nil {
			t.Fatal(err)
		}
		b, c, d := mat.NewDense(5, 1, []float64{-269269.644687947, -1530757.8729007647, 32621.573713659425, -309041.684139185, 2149009.9668189986}), mat.NewDense(1, 5, []float64{8.191019041416746e-08, -6.982262908405593e-07, -2.5163479545708943e-07, -9.483982274706506e-08, -2.0526949682137688e-07}), mat.NewDense(1, 1, []float64{300000})
		b.Scale(scale, b)
		c.Scale(1/scale, c)
		d.Scale(scale, d)
		if err := sys.SetInternalDelay([]float64{0.05}, b, c, d, mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{0})); err != nil {
			t.Fatal(err)
		}
		for _, method := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
			model, err := sys.C2D(1, C2DOptions{Method: method})
			if err != nil || model == nil {
				t.Errorf("scale %g %s model %t err %v", scale, method, model != nil, err)
				continue
			}
			gain, err := model.DCGain()
			const want = 0.0028588453718291886
			if err != nil || gain == nil {
				t.Fatalf("scale %g %s DC gain err %v", scale, method, err)
			}
			if got := gain.At(0, 0); !(math.Abs(got-want) <= math.Sqrt(eps())*math.Abs(want)) {
				t.Errorf("scale %g %s gain %.17g want %.17g", scale, method, got, want)
			}
		}
	}
}

func TestStiffSplitResidualEnclosure(t *testing.T) {
	for _, terms := range [][][2]float64{
		{{1, 1}, {1 + 0x1p-52, -1 + 0x1p-52}},
		{{1, 0x1p900}, {1, 0x1p-300}, {-1, 0x1p900}},
		{{math.SmallestNonzeroFloat64, -0.5}},
		{{math.MaxFloat64, math.MaxFloat64}, {-math.MaxFloat64, math.MaxFloat64}, {1, 2}},
	} {
		var r splitResidualBound
		r.start(0)
		exact := new(big.Rat)
		for _, pair := range terms {
			x, y := pair[0], pair[1]
			r.add(x, y)
			exact.Add(exact, new(big.Rat).Mul(new(big.Rat).SetFloat64(x), new(big.Rat).SetFloat64(y)))
		}
		bound := r.bound(math.Inf(1))
		if !isFinite(bound) || new(big.Rat).SetFloat64(bound).Cmp(exact.Abs(exact)) < 0 {
			t.Fatalf("%v bound %g misses %s", terms, bound, exact)
		}
	}
	var r splitResidualBound
	r.start(1)
	r.add(math.Inf(1), 0)
	if b := r.bound(5); b != 5 {
		t.Fatalf("invalid product replaced fallback with %g", b)
	}
	r.start(0)
	r.add(math.SmallestNonzeroFloat64, .5)
	if b := r.bound(0); b != math.SmallestNonzeroFloat64 {
		t.Fatalf("underflowed product bound %g", b)
	}
	r.start(1)
	r.add(1, -1)
	if b := r.bound(5); b != 0 {
		t.Fatalf("exact cancellation bound %g", b)
	}
}

func TestStiffSplitFoldResidualStride(t *testing.T) {
	pad := math.NaN()
	x := []float64{2, 3, pad, 4, 5, pad}
	a := []float64{1, 2, pad, pad, 3, 4, pad, pad}
	y := []float64{10, 13, pad, 22, 28, pad}
	residual := []float64{3, 3, 3, 3}
	tightenFoldResidual(residual, a, x, y, 4, 3, 3, 2, 2)
	for i, want := range []float64{0, 0, 0, 1} {
		if v := residual[i]; v < want || v > math.Nextafter(want, 2) || math.IsNaN(v) {
			t.Errorf("%d got %g want %g", i, v, want)
		}
	}
}

func TestInitialStiffFeedbackResidualMargin(t *testing.T) {
	r := stiffLFTRow{
		name: "sact/152", n: 5, m: 1, p: 1, tau: 0.05,
		a:   []float64{-0.11089470490763176, 0.04963133201049394, 1.0098291508797472, 0.09050297026742976, -1.0401328068115223, -0.4216427373462753, -0.6013863618731489, -0.20376397651387376, -0.33071560170082565, -0.04017020658172299, -0.07377051571332346, 1.9031970096588677, 0.9114702137612708, 0.6880793723925392, -1.3496338956333263, -0.06409838699341033, -0.4653096629319978, 0.06308194233811959, 1.0160069982989461, 0.18702420614974863, 0.5558171065234485, 0.4673311568665778, 0.6124527031730834, 0.18684052443132312, -0.21737750587455784},
		b:   []float64{-1.0503507237461136, 0.3754121279497924, 0.7978491064663662, 0.18660788733692749, 0.09050277027652984},
		c:   []float64{-0.7600452853622808, 1.2883639360435295, -1.910518444394494, -0.11242044393966832, -0.3951188264663942},
		d:   []float64{0},
		e:   []float64{0.12619118825168552, -0.23618392010200906, -0.11689935107519542, -0.20049330264462556, 0.4704790527004057, 0.24577203294657202, 0.19522026594351116, 0.1565292189801249, -0.18772742183587462, 0.32746245222543613, -0.13978276430264563, -0.6831341317312292, -0.42447830175564294, -0.07026149263257736, 0.3279049336659667, 0.2397759085439621, 0.10908664675846516, 0.1049872836911866, -0.20835084174788068, 0.3926274855282833, -0.2753128702426066, -0.2518321484404156, -0.19478144641760936, 0.2000211355243828, -0.33703453595706767},
		b2:  []float64{0.5777190489320249, 1.3523424049078763, 0.030051755710220895, 0.04011139127694663, -2.5509311582278085},
		c2:  []float64{-0.06714581988668013, 0.059615732332615155, -0.22147725523946865, -0.7536887895725662, 0.11885362693167353},
		d12: []float64{0.3},
		d21: []float64{0},
		x0:  []float64{0.7300684049729752, 0.032962355442684554, 0.38128984900856805, -0.5787963671521883, -0.7706445357426283},
	}
	// The 42- and 59-wave expansions of the original pencil agree at this endpoint.
	const end, want, peak = 5.415391081142264, -3.633051979679965e250, 4.654492670321218e250
	y, err := Initial(r.system(t), mat.NewVecDense(r.n, r.x0), end)
	if y == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Initial returned response %t, error %v", y != nil, err)
	}
	last := len(y.T) - 1
	if last < 1 || math.Abs(y.T[last]-end) > 1e-13 {
		t.Fatalf("expected response through %g, got %d samples", end, last+1)
	}
	got := y.Y.At(0, last)
	if rel := math.Abs(got-want) / peak; !(rel <= 1e-8) {
		t.Errorf("Initial at %.16g: got %.16g, want %.16g, error %.4g of peak, err %v", y.T[last], got, want, rel, err)
	}
}

func TestC2DStiffDelayResidualMargin(t *testing.T) {
	r := stiffLFTRow{
		name: "strad1h/172", n: 5, m: 1, p: 1, tau: 0.05,
		a:   []float64{-0.3124778132252536, 1.7402570942454518, 0.5466971137853254, 1.128034749042827, 0.012774811648818052, -0.5401479184720992, -0.8239663802999949, -0.28623180792119124, -0.6978087461289703, 0.07194228159345444, 0.4999816902978497, 0.38817389388010193, -0.29571997523078664, 1.0062291912077472, 0.4227804174414222, 0.47535804515784397, 0.8985434727127186, 0.5463646985366557, -0.13005308700391444, 0.2978801364794875, 0.18028188016864322, -0.37854567484187057, 0.14108961275025564, 0.034840525209145656, -1.0241272703496194},
		b:   []float64{1.9144909124284437, 0.4189433182626918, 0.14525274089541962, 0.2335230734660534, 0.7861227954486302},
		c:   []float64{0.23604325244381746, -0.6876885417844429, -0.7287379688409958, 0.824708662364741, 0.40858132118024154},
		d:   []float64{0},
		e:   []float64{0.13214140829620483, -0.4846823839808878, -0.13351134641373416, -0.6410396471112021, 0.1470299700036348, -0.06429500960809817, 0.23884352023105143, 0.06822376224096961, 0.3137233750665076, -0.06886498438662236, 0.0644506245502192, -0.17187403856596653, 0.004573928974904426, -0.27372756656034947, 0.12876701575641195, -0.06455085532677943, -0.24202654222741904, -0.45188667348234035, 0.024234233081770862, -0.4951249377553026, 0.08695909217321664, 0.1521841283741554, 0.42097959025210185, -0.13756208221767663, 0.5132971249083171},
		b2:  []float64{-0.7248758134962703, 1.346447153367965, 0.8151041008259324, 0.10713194917264132, -1.9904465387541737},
		c2:  []float64{0.38572280994408453, -0.07523874917476117, -0.09721356106158686, -0.47300440850611464, -0.4352645158106978},
		d12: []float64{0.3},
		d21: []float64{0},
	}
	const want = 2.3646667319727186
	for _, scale := range []float64{1, 1e6, 1e-6} {
		sys := r.system(t).Copy()
		l := sys.LFT
		l.B2.Scale(scale, l.B2)
		l.D12.Scale(scale, l.D12)
		l.C2.Scale(1/scale, l.C2)
		for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			opt := C2DOptions{Method: m}
			v, err := sys.C2D(.01, opt)
			if err != nil || v == nil {
				t.Errorf("C2D %s scale %g: model %t, error %v", m, scale, v != nil, err)
				continue
			}
			g, err := v.DCGain()
			if err != nil || g == nil || !(math.Abs(g.At(0, 0)-want) <= 1e-9*math.Abs(want)) {
				t.Errorf("%s scale %g: DC gain %v, want %.16g, error %v", m, scale, g, want, err)
			}
			if d, c, err := sys.C2DMap(.01, opt); d == nil || c == nil || err != nil {
				t.Errorf("C2DMap %s scale %g: model %t, map %t, error %v", m, scale, d != nil, c != nil, err)
			}
		}
	}
}

func TestStiffSplitDirectionBound(t *testing.T) {
	const delta = 0x1p-26
	q := []float64{1, 0, 0, 1}
	for _, exp := range []int{-1022, -512, 0, 512, 1020} {
		scale := math.Ldexp(1, exp)
		form := []float64{delta * scale, scale, 0, scale}
		makeForm := func(d float64) *mat.Dense {
			buf := mat.NewDense(2, 3, []float64{d * scale, scale, math.NaN(), 0, scale, math.NaN()})
			return buf.Slice(0, 2, 0, 2).(*mat.Dense)
		}
		sys := &System{A: makeForm(delta), E: makeForm(2 * delta), B: mat.NewDense(2, 1, nil), C: mat.NewDense(1, 2, nil), D: mat.NewDense(1, 1, nil)}
		if got := splitDirectionTheta(sys, form, q, 1); !(got >= .99*delta && got <= 2.1*delta) {
			t.Errorf("2^%d: direction bound %g", exp, got)
		}
		sys.E.Set(1, 1, -scale)
		if got := splitDirectionTheta(sys, form, q, 1); got != 1 {
			t.Errorf("2^%d: A alone gave a direction bound %g", exp, got)
		}
	}
}
