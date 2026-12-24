package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type autoHorizonDescriptorRow struct {
	name          string
	a, b, c, d, e *mat.Dense
	x0            *mat.VecDense
	dt            float64
}

func (r autoHorizonDescriptorRow) system(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(r.a, r.b, r.c, r.d, r.e, r.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// autoHorizonGrowthT is seven time constants of the fastest-growing pole of
// sys.Poles(). On an ill-conditioned E the float pole moves between
// architectures by the rounding of E, so the tests compare the horizon to
// it rather than to a literal.
func autoHorizonGrowthT(t *testing.T, sys *System) float64 {
	t.Helper()
	poles, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	growth := 0.0
	for _, p := range poles {
		if re := real(p); re > 1e-10*cmplx.Abs(p) {
			growth = math.Max(growth, re)
		}
	}
	if growth == 0 {
		t.Fatal("no growing pole")
	}
	return autoHorizonTimeConstants / growth
}

func autoHorizonResponses(sys *System, x0 *mat.VecDense) map[string]func() (*TimeResponse, error) {
	return map[string]func() (*TimeResponse, error){
		"Step":    func() (*TimeResponse, error) { return Step(sys, 0) },
		"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 0) },
		"Initial": func() (*TimeResponse, error) { return Initial(sys, x0, 0) },
	}
}

// VD7USZ: a descriptor whose E has full rank takes seven time constants of
// its fastest-growing pole, as an explicit model does: E = 2I with the
// NVRLPD repro dynamics gives the explicit model's 7/1.5 s horizon and
// samples, where the slowest-pole horizon 7/0.01 s overflowed. A free response ignores input delay.
func TestStepAutoHorizonDescriptorFullRankE(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-0.01, 0.6, 0, 3})
	b := mat.NewDense(2, 1, []float64{2, 2})
	c := mat.NewDense(1, 2, []float64{1, 1})
	d := mat.NewDense(1, 1, []float64{0.5})
	x0 := mat.NewVecDense(2, []float64{1, -1})
	desc, err := NewDescriptor(a, b, c, d, mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	var ea, eb mat.Dense
	ea.Scale(0.5, a)
	eb.Scale(0.5, b)
	explicit, err := New(&ea, &eb, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := autoHorizonResponses(explicit, x0)
	for api, run := range autoHorizonResponses(desc, x0) {
		got, err := run()
		requireAutoHorizon(t, "descriptor "+api, got, err, 141, 7.0/1.5, nil)
		ref, err := want[api]()
		requireAutoHorizon(t, "explicit "+api, ref, err, 141, 7.0/1.5, nil)
		for k := range got.T {
			if g, w := got.Y.At(0, k), ref.Y.At(0, k); math.Abs(g-w) > 1e-12*math.Max(1, math.Abs(w)) {
				t.Fatalf("%s: y[%d] = %.17g, explicit %.17g", api, k, g, w)
			}
		}
	}

	for _, d := range [][2]float64{{1, 0}, {0, .5}, {.4, .25}} {
		for _, sys := range []*System{desc, explicit} {
			if err := sys.SetInputDelay([]float64{d[0]}); err != nil {
				t.Fatal(err)
			}
			if err := sys.SetOutputDelay([]float64{d[1]}); err != nil {
				t.Fatal(err)
			}
		}
		want := autoHorizonResponses(explicit, x0)
		for api, run := range autoHorizonResponses(desc, x0) {
			end := 7.0/1.5 + d[1]
			if api != "Initial" {
				end += d[0]
			}
			ref, e := want[api]()
			if e != nil {
				t.Fatalf("%s delays %v: %v", api, d, e)
			}
			got, e := run()
			requireAutoHorizon(t, "delayed "+api, got, e, len(ref.T), end, nil)
			for j := range ref.T {
				y, w := got.Y.At(0, j), ref.Y.At(0, j)
				if got.T[j] != ref.T[j] || !(math.Abs(y-w) <= 1e-12*math.Max(1, math.Abs(w))) {
					t.Fatalf("%s delays %v: sample %d = %g, explicit %g", api, d, j, y, w)
				}
			}
		}
	}

}

// Census rows cond/310 (n = 3, cond(E) 1.9e11) and cond/1407 (n = 5,
// cond(E) 9.9e10), literals from arm64: the fast unstable pencil mode
// (σ 8.6e8 and 7.0e10 rad/s) sets the default horizon 7/σ of Poles
// (T 8.13e-9 and 1.00e-10 s on arm64) and the response
// is finite with nil. Its rate is fixed by the stored data only to the
// rounding of σmin(E), so the samples are held to the first-order rank-floor
// sensitivity (1 + σT)·n·ε·σ1/σmin of the stored model's 320-digit samples,
// not to 1e-7 (U1-A: the response of a model within E's rank floor).
func TestStepAutoHorizonDescriptorIllConditionedE(t *testing.T) {
	type sample struct {
		k   int
		ref float64
	}
	for _, c := range []struct {
		row     autoHorizonDescriptorRow
		samples map[string][]sample
	}{
		{
			row: autoHorizonDescriptorRow{
				name: "cond/310",
				a:    mat.NewDense(3, 3, []float64{-0.022769166249869355, -0.6227403274368899, -0.0036760056073465719, -0.25388998399951801, 0.68890404068885047, -0.39739406340053551, 0.8015671850695445, 0.042984488882196081, -0.41951263626139773}),
				b:    mat.NewDense(3, 1, []float64{-0.40138162312758507, 0.42063191184865001, 0.097919114993176293}),
				c:    mat.NewDense(1, 3, []float64{-0.48880324580428514, -0.33809757843136667, 1.0267503256505144}),
				d:    mat.NewDense(1, 1, []float64{-1.4158674067602846}),
				e:    mat.NewDense(3, 3, []float64{0.026364154561671592, -0.68237633071877779, 0.026780805253562526, 0.87822586335526232, 0.0042756382405846156, -0.27083677326749472, 0.31766912860728752, -0.39094543969457807, -0.077889605964220912}),
				x0:   mat.NewVecDense(3, []float64{1.2856447511151525, -0.12752265599722534, -0.52962330882753061}),
			},
			samples: map[string][]sample{
				"Step":    {{1, -0.030410536004654709}, {70, 866.41047154619866}, {140, 29604.724092274068}},
				"Impulse": {{0, 23259610130.846603}, {1, 24452154153.435753}, {70, 770248601495.68042}, {140, 25506999184189.379}},
				"Initial": {{0, -1.1291031309193007}, {1, 8.5727433889262326}, {70, 6075.9405611376942}, {140, 207319.81390533899}},
			},
		},
		{
			row: autoHorizonDescriptorRow{
				name: "cond/1407",
				a:    mat.NewDense(5, 5, []float64{0.27391331768987653, -0.10868257871333525, -0.92841026544449723, 0.15420311013865445, -0.090129615590855916, 0.46936026497610805, -0.20432535131263663, 0.083484034623371103, 0.55681272100963952, -0.20243075345374495, 0.48581280855900388, 0.1373156088198334, -0.59846367076827489, -0.33987866931793231, -0.25644112229376376, 1.5963755917826661, -0.38531547838333968, -0.0094931146554382284, 0.06141796879029833, 0.26305347791436118, 0.5113530808730733, 0.25543541533431724, -0.22070979189111803, 0.072266639129540539, -0.40838237048996867}),
				b:    mat.NewDense(5, 1, []float64{-0.54441511281799138, 0.039197157157657703, -0.46606307563392679, -1.268238121129817, 0.2748840205238634}),
				c:    mat.NewDense(1, 5, []float64{-0.039342194223502824, -2.0291800341388937, -0.04653531437874045, 1.6099342496673641, 0.3947553364623646}),
				d:    mat.NewDense(1, 1, []float64{-2.499278406575844}),
				e:    mat.NewDense(5, 5, []float64{0.18903560202422787, 0.47729605209074838, -0.31569657916053961, -0.35947464802436818, 0.26146239456418119, 0.18020426609017717, -0.15966503648466243, 0.24979358668817889, -0.29568072625194725, 0.73646720481907457, -0.06343577072475988, -0.46597623424506596, -0.0090639598960784891, 0.42101041996948996, 0.4780778394445081, -0.85630717376161325, -0.16713445043310493, -0.067095340874152837, -0.364477681702989, 0.027227488256960305, 0.057246704031134611, -0.21442032201434419, 0.68166567430355829, -0.30503379203438596, -0.20236226912068545}),
				x0:   mat.NewVecDense(5, []float64{-1.2584426436644929, -1.5198818140446149, 1.8948383137192923, 0.76474972064591751, -2.5990170206691072}),
			},
			samples: map[string][]sample{
				"Step":    {{1, -2.5194712530522074}, {70, -15.148321346411983}, {140, -434.05151440679015}},
				"Impulse": {{0, -27450183096.357559}, {1, -28857608111.652054}, {70, -909078212791.28906}, {140, -30106290878359.773}},
				"Initial": {{0, 3.2506677588162782}, {1, 3.1566471839392287}, {70, -55.644956007246215}, {140, -2006.113854738034}},
			},
		},
	} {
		t.Run(c.row.name, func(t *testing.T) {
			sys := c.row.system(t)
			var svd mat.SVD
			if !svd.Factorize(c.row.e, mat.SVDNone) {
				t.Fatal("SVD of E failed")
			}
			sv := svd.Values(nil)
			n := len(sv)
			const sigmaT = autoHorizonTimeConstants
			bound := math.Max(1e-7, (1+sigmaT)*float64(n)*eps()*sv[0]/sv[n-1])
			for api, run := range autoHorizonResponses(sys, c.row.x0) {
				resp, err := run()
				requireAutoHorizon(t, api, resp, err, 141, autoHorizonGrowthT(t, sys), nil)
				worst, ymax := 0.0, 0.0
				for _, s := range c.samples[api] {
					worst = math.Max(worst, math.Abs(resp.Y.At(0, s.k)-s.ref))
					ymax = math.Max(ymax, math.Abs(s.ref))
				}
				if worst > bound*ymax {
					t.Errorf("%s: error %.3g of peak %.3g over the rank-floor sensitivity %.3g", api, worst/ymax, ymax, bound)
				}
			}
		})
	}
}

var (
	autoHorizonNearFloorRow = autoHorizonDescriptorRow{
		name: "stfr/15",
		a:    mat.NewDense(6, 6, []float64{0.14659370855818438, -0.11710348937215159, 0.10022615368744159, 0.72537139294188036, -0.45972773319785831, -0.00044933494040355626, -0.084183018479957239, 0.67898182782457794, -0.57294680874234905, 0.033170461978882626, -0.27562053004188669, 0.1871504612822541, 0.85483087710944083, -0.7872896003324461, 0.30382608363083108, 0.62212347030363879, 0.2148089054948229, 0.21704997018600342, -0.12530891531078692, -1.0828342047049699, -0.24677581335919896, 0.092334279583991763, -0.3891734721466511, -0.35793108164066129, -0.19978123154038635, -0.33579303601787092, 0.30641190390458461, -0.30576454459375002, 0.51179027633925922, -0.76506986683272482, 0.48041485573914855, 0.46931335161850918, 0.57632435995881948, -1.0139979909580572, 0.28467384173791493, 0.26340081556140282}),
		b:    mat.NewDense(6, 1, []float64{-1.3439091723957677, -0.94222936522423617, -2.3384202194744028, 0.019285185401163307, -0.71286728530902854, 0.41356303903390756}),
		c:    mat.NewDense(1, 6, []float64{-1.3743237521906349, -3.4882114432849245, -0.56432673026968616, -2.1537803362590457, 1.6765011644417696, 0.45592729040494473}),
		d:    mat.NewDense(1, 1, []float64{-0.26697076986282819}),
		e:    mat.NewDense(6, 6, []float64{0.065364479633005693, 0.31847193751392039, 0.1136206322067886, -0.019128428996751393, -0.25067123693756233, 0.28512395427014076, -0.43968708624775382, -0.053350973966859248, 0.16919997847298782, 0.053931763965763463, -0.06127856183210087, 0.054630449590770666, 0.23411269465886822, -0.18667104425897599, 0.073701796221193064, 0.48373227801573815, 0.27499365390743796, -0.19116431273536647, 0.024931643166764973, -0.64421282741242591, 0.066509766417388969, -0.28746841891273467, 0.22112763060027435, -0.086178563126562038, 0.18029232079852528, -0.053695159760037914, 0.15141514670232004, 0.19966124739148783, 0.22700663478367566, 0.32028263171579086, 0.1650126443577169, 0.22111727025668135, 0.29193861141556665, 0.16719226191211348, -0.4871102349433547, 2.5495146094502927e-06}),
		x0:   mat.NewVecDense(6, []float64{-0.035013899121932868, -0.20399786915238108, -0.60756201039670943, -0.26539256585960147, 0.54269827738570786, -0.0042803699184572608}),
	}
	autoHorizonDiscreteFoldRow = autoHorizonDescriptorRow{
		name: "stfr/101",
		a:    mat.NewDense(6, 6, []float64{-0.085948620608223891, 0.119434082254396, 0.024364073082593307, -0.11012204279578441, -0.0013000400982393634, 0.83012050163290807, -0.84172760453874584, 0.080257159922347526, -0.14502267688334702, 0.35687436932757977, -0.55582170038058742, 0.13683680602198611, -0.56431087289171977, 0.45201416489370883, 0.034692184905357082, -0.80963616014679951, 0.74196221311462485, -1.0284452836276305, 0.17829484503305926, -1.07544527544291, 0.21884199812810898, -0.040289570438248434, 0.37574218018529942, 0.02569609227636431, 0.31947805654393258, -0.33838774036030606, -0.35761757872530353, -1.2038103116008547, -0.71120782180507791, -1.009551586358084, 1.0736565336349677, -0.025022634905577823, -0.44699649570354039, -0.54609645496560444, 0.7039051957924114, -0.77057128435318512}),
		b:    mat.NewDense(6, 1, []float64{0.0096813137876751443, 1.1048732874134024, -0.56198245194186702, -0.055310426858708669, -0.80960474411970684, 1.0610087715009406}),
		c:    mat.NewDense(1, 6, []float64{-2.5502865061706061, -0.6837005657698827, 0.47608067069948801, 1.849446275043229, -0.90923050876587486, 0.29917190752539446}),
		d:    mat.NewDense(1, 1, []float64{-2.1360821178013634}),
		e:    mat.NewDense(6, 6, []float64{0.38805535750409004, 0.45172876637393522, -0.023790638059670331, -0.37020231755479427, 0.40178533630933688, -0.11296908510885151, 0.60532141233164694, 0.042915532766363951, -0.26171652022779568, -0.13528155533558422, -0.5305302845777583, -0.20612010766935843, -0.2590553896147233, -0.35533915226729168, -0.4247273424151341, 0.0006612790372587592, 0.070377291896204369, -0.30776414552581188, 0.043189389218284746, -0.34543227490599876, 0.0055832994738506036, -0.57065944066139895, 0.030376161015266214, 0.55675553234622288, -0.17560691541351003, 0.17505947895706153, 0.49342784864709766, 0.1913900679402957, -0.28904050375704138, 0.2449361620444952, 0.36243011021559118, -0.16160779418440255, -0.079563116707808162, 0.54308393318666914, 0.45458810747356843, 0.31592766871156036}),
		x0:   mat.NewVecDense(6, []float64{2.1630020550784104, 1.7265699554175837, 0.75760053578370568, -0.32845862920920987, 0.81153810306490493, 2.2881875366694251}),
		dt:   0.1,
	}
)

// Census rows near E's rank floor, literals from arm64. stfr/15 (σmin(E)
// 1.8e-15, full rank by MATLAB rank) has a mode at 6.1e14 rad/s: the
// horizon is 7/σmax of Poles, the response finite with nil. stfr/101 is
// discrete (Dt 0.1, σmin(E) 1.7e-15): E⁻¹A has |z| ≈ 2.6e14, so the horizon
// is the 10-sample floor. Neither row bounds the values: a rank-floor
// rounding of E moves them by more than 1 % (U1-A, U2-A).
func TestStepAutoHorizonDescriptorNearRankFloor(t *testing.T) {
	for _, c := range []struct {
		row     autoHorizonDescriptorRow
		wantLen int
	}{
		{autoHorizonNearFloorRow, 141},
		{autoHorizonDiscreteFoldRow, 11},
	} {
		t.Run(c.row.name, func(t *testing.T) {
			sys := c.row.system(t)
			if descriptorERankDeficient(c.row.e) {
				t.Fatal("E rank-deficient by MATLAB rank")
			}
			wantT := 1.0
			if c.row.dt == 0 {
				wantT = autoHorizonGrowthT(t, sys)
			}
			for api, run := range autoHorizonResponses(sys, c.row.x0) {
				resp, err := run()
				requireAutoHorizon(t, api, resp, err, c.wantLen, wantT, nil)
			}
		})
	}
}

// Descriptors whose E is rank-deficient by MATLAB rank keep the
// slowest-pole horizon (VD7USZ step 1 leaves reduced rows unchanged).
// stfr/98 (discrete, literal from arm64): the reduction removes the fast
// mode; Step and Impulse stay on 1.3 s (14 samples), not the 1.88 s of the
// growing reduced pole. stfr/534 (FWIAFU): the reduction keeps a mode that
// Poles drops; Step and Impulse stay ErrOverflow.
func TestStepAutoHorizonDescriptorRankDeficientUnchanged(t *testing.T) {
	removed := autoHorizonDescriptorRow{
		a:  mat.NewDense(3, 3, []float64{-0.7998337428688802, 0.3516051185358175, 0.10183339455891872, -0.57532553658157737, 0.21267389469548903, -0.36064014377113651, -0.27980450230731785, -1.0895306562237752, 0.97955007162524976}),
		b:  mat.NewDense(3, 1, []float64{-1.0201800630558879, 0.31357703567108486, 3.0562820326585896}),
		c:  mat.NewDense(1, 3, []float64{0.3956122811631213, -0.61946611200875945, 0.00026855274308859589}),
		d:  mat.NewDense(1, 1, []float64{-2.8770801324861712}),
		e:  mat.NewDense(3, 3, []float64{0.0053369427490084689, -0.27842325662667555, 0.51661349094710907, 0.59905619277709343, -0.65839073110405366, -0.18920986780466967, -0.057811429653533974, 0.36766512803346491, -0.56007343266635634}),
		dt: 0.1,
	}
	sys := removed.system(t)
	if _, _, utf, err := autoTimeScales(sys); err != nil || math.Abs(utf-1.8828018184877195) > 1e-12 {
		t.Fatalf("growth horizon %.17g, %v; want 1.8828018184877195", utf, err)
	}
	resp, err := Step(sys, 0)
	requireAutoHorizon(t, "stfr/98 Step", resp, err, 14, 1.3, nil)
	resp, err = Impulse(sys, 0)
	requireAutoHorizon(t, "stfr/98 Impulse", resp, err, 14, 1.3, nil)

	kept := retainedFastMode()
	sys = kept.system(t)
	resp, err = Step(sys, 0)
	requireOverflow(t, "stfr/534 Step", resp, err)
	resp, err = Impulse(sys, 0)
	requireOverflow(t, "stfr/534 Impulse", resp, err)
	if resp, err := Initial(sys, mat.NewVecDense(3, []float64{-0.85675838951888439, 0.62121473019113438, -0.365913962271528}), 0); !errors.Is(err, ErrDescriptorSingular) || resp != nil {
		t.Errorf("stfr/534 Initial = %v, %v; want nil, ErrDescriptorSingular", resp, err)
	}
}

func retainedFastMode() autoHorizonDescriptorRow {
	return autoHorizonDescriptorRow{
		a: mat.NewDense(3, 3, []float64{-0.23807633981043536, 0.6111109106280006, -0.35356680200412194, 0.34810203756683056, -0.052194082807742209, 0.90382314976362177, 0.19810897889938228, 0.22023658459697826, -0.27937543633478357}),
		b: mat.NewDense(3, 1, []float64{-0.89897013073261733, -0.25945611151363579, 1.5374983685565751}),
		c: mat.NewDense(1, 3, []float64{0.055291382716266269, -0.022495341803304009, 0.066971968481427877}),
		d: mat.NewDense(1, 1, []float64{1.6857835435434758}),
		e: mat.NewDense(3, 3, []float64{0.31098149480713394, -0.58539446537592199, 0.13682504839950976, -0.22804128927463865, 0.5754557540712838, -0.3440523420146922, -0.39885023664757169, 0.26526998601180435, 0.63396721938300404}),
	}

}

func TestStepInfoForSystemRankFloor(t *testing.T) {
	discrete := autoHorizonDescriptorRow{
		a:  mat.NewDense(3, 3, []float64{-0.13573641593271638, 0.3571354820483326, 0.3553663088607002, -0.39999747284108017, -0.49842108932695117, 0.1524998697115798, 0.6385936970471986, 0.8910628797742584, -0.41765189316495255}),
		b:  mat.NewDense(3, 1, []float64{-0.4097881318622415, 0.7932802227538133, -0.16222487467475344}),
		c:  mat.NewDense(1, 3, []float64{1.2043810906364216, -0.17922426813916073, -1.3765568970607338}),
		d:  mat.NewDense(1, 1, []float64{1.7193766135056787}),
		e:  mat.NewDense(3, 3, []float64{-0.19284607588380986, 0.6311588333803896, 0.5092954516078249, -0.24922934831024607, -0.18084910399156376, -0.41149375403202537, -0.7008423743690432, 0.13221968659103167, -0.4693255811105261}),
		dt: 0.1,
	}
	for _, tc := range []struct {
		name string
		row  autoHorizonDescriptorRow
		tf   float64
	}{
		{"stfr/534", retainedFastMode(), 8e-15},
		{"stfr/2918", discrete, .4},
		{"stfr/2918 auto", discrete, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys := tc.row.system(t)
			if stable, err := sys.IsStable(); err != nil || !stable {
				t.Fatalf("stable %v, error %v", stable, err)
			}
			p, err := sys.PolesDetail()
			if len(p) != 2 || !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("poles %v, error %v", p, err)
			}
			resp, err := Step(sys, tc.tf)
			// On the rank threshold the reduction may come back unverified.
			if resp == nil || err != nil && !(tc.row.dt != 0 && errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatalf("Step returned response %v, error %v", resp != nil, err)
			}
			// The discrete pencil lies on the rank threshold. Its full model
			// has a pole near -1.5e15. The reduced model settles near 4.54.
			retained := tc.row.dt == 0 || math.Abs(resp.Y.At(0, len(resp.T)-1)) > 1e20
			if !retained && math.Abs(resp.Y.At(0, len(resp.T)-1)) > 5 {
				t.Fatal("unexpected discrete response")
			}
			for _, opts := range []*StepInfoOptions{nil, {SteadyStateValue: []float64{1}}} {
				info, err := StepInfoForSystem(sys, tc.tf, opts)
				if info == nil || len(info.Metrics) != 1 || retained && !errors.Is(err, ErrAccuracyUnverified) || !retained && err != nil && !errors.Is(err, ErrAccuracyUnverified) {
					t.Fatalf("metrics %v, error %v", info, err)
				}
				if opts != nil {
					want, err := StepInfo(resp, opts)
					if err != nil || info.Metrics[0].Peak != want.Metrics[0].Peak {
						t.Fatalf("peak %g, expected %v, error %v", info.Metrics[0].Peak, want, err)
					}
				}
			}
		})
	}
	reduced := autoHorizonDescriptorRow{
		a: mat.NewDense(2, 2, []float64{-.5, .125, 0, -1}),
		b: mat.NewDense(2, 1, []float64{1, .5}), c: mat.NewDense(1, 2, []float64{1, -.25}),
		d: mat.NewDense(1, 1, []float64{.25}), e: mat.NewDense(2, 2, []float64{1, 0, 0, 0}),
	}
	if got, err := StepInfoForSystem(reduced.system(t), 0, nil); err != nil || got == nil {
		t.Fatalf("algebraic mode removed: %v, %v", got, err)
	}
}
