package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pencilRouteCase is a frozen continuous descriptor census row (KFHDB7)
// with its census x0 and 320-bit references: Lsim from x0 on
// bandLsimInput at fixed sample indices with the peak over all samples,
// and Initial, Impulse and Step at tFinal as (t, y) pairs. line is
// max(1e-7, DC descriptor bar relative to |G(0)|), on the error relative
// to the peak.
type pencilRouteCase struct {
	name          string
	a, b, c, d, e *mat.Dense
	x0            []float64
	line          float64
	tFinal        float64
	lsimX0Peak    float64
	lsimX0Ref     map[int]float64
	initialRef    [][2]float64
	impulseRef    [][2]float64
	stepRef       [][2]float64
	// lsimTFinal, if set, rescales bandLsimInput's times to end there
	// (an unstable row whose response overflows by 2).
	lsimTFinal float64
}

func (k pencilRouteCase) sys(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(k.a, k.b, k.c, k.d, k.e, 0)
	if err != nil {
		t.Fatalf("%s: %v", k.name, err)
	}
	return sys
}

// run returns the response and error of api on k: Step, Impulse and
// Initial at k.tFinal, Lsim (zero state) and LsimX0 on bandLsimInput.
func (k pencilRouteCase) run(t *testing.T, api string) (*TimeResponse, error) {
	t.Helper()
	sys := k.sys(t)
	x0 := mat.NewVecDense(len(k.x0), append([]float64(nil), k.x0...))
	tt, u := k.lsimInput()
	switch api {
	case "Step":
		return Step(sys, k.tFinal)
	case "Impulse":
		return Impulse(sys, k.tFinal)
	case "Initial":
		return Initial(sys, x0, k.tFinal)
	case "Lsim":
		return Lsim(sys, u, tt, nil)
	}
	return Lsim(sys, u, tt, x0)
}

func (k pencilRouteCase) lsimInput() ([]float64, *mat.Dense) {
	tt, u := bandLsimInput()
	if k.lsimTFinal > 0 {
		s := k.lsimTFinal / tt[len(tt)-1]
		for i := range tt {
			tt[i] *= s
		}
	}
	return tt, u
}

// rel is the largest error of output 0 of resp against the references of
// api relative to their peak, and false without references. A grid that
// differs by arch (an unstable model's pole-based step) is checked at the
// reference times it shares, tFinal at least.
func (k pencilRouteCase) rel(t *testing.T, api string, resp *TimeResponse) (float64, bool) {
	t.Helper()
	worst, peak := 0.0, 0.0
	if api == "LsimX0" {
		if k.lsimX0Ref == nil {
			return 0, false
		}
		for i, ref := range k.lsimX0Ref {
			worst = math.Max(worst, math.Abs(resp.Y.At(0, i)-ref))
		}
		return worst / k.lsimX0Peak, true
	}
	refs := map[string][][2]float64{"Initial": k.initialRef, "Impulse": k.impulseRef, "Step": k.stepRef}[api]
	if refs == nil {
		return 0, false
	}
	last := resp.T[len(resp.T)-1]
	matched := 0
	for _, r := range refs {
		j := -1
		for i, tv := range resp.T {
			if math.Abs(tv-r[0]) <= 1e-9*last {
				j = i
				break
			}
		}
		if j < 0 {
			continue
		}
		matched++
		worst = math.Max(worst, math.Abs(resp.Y.At(0, j)-r[1]))
		peak = math.Max(peak, math.Abs(r[1]))
	}
	if matched == 0 {
		t.Fatalf("%s %s: %d of %d reference times on the grid", k.name, api, matched, len(refs))
	}
	return worst / peak, true
}

var timeResponseAPIs = []string{"Step", "Impulse", "Initial", "Lsim", "LsimX0"}

func TestLsimInitialStateSplitMargin(t *testing.T) {
	for _, k := range []pencilRouteCase{bandFreeMarginCase, bandForcedMarginCase} {
		for _, api := range timeResponseAPIs {
			resp, err := k.run(t, api)
			if err != nil || resp == nil || !allFiniteDense(resp.Y) {
				t.Fatalf("%s %s: finite response required, err %v", k.name, api, err)
			}
			if api == "Lsim" {
				if k.name == bandFreeMarginCase.name {
					for j, want := range map[int]float64{0: -0.13042705242393937, 1: -0.31943661359869446, 10: -3.4008689298074746, 50: -52.00200048114349, 100: -318.1488961648409, 150: -2048.6046498778824, 200: -12845.71542165676} {
						if err := math.Abs(resp.Y.At(0, j) - want); !(err <= k.line*12845.71542165676) {
							t.Errorf("%s Lsim sample %d: error %g", k.name, j, err)
						}
					}
				}
				continue
			}
			if rel, ok := k.rel(t, api, resp); !ok || !(rel <= k.line) {
				t.Errorf("%s %s: off the reference by %.3g over the line %.3g", k.name, api, rel, k.line)
			}
		}
	}
}

// TestTimeResponseDeflatedFoldFinite: stfr/2721 in both generations (the
// arm64 and amd64 RNG streams differ by one ulp in E): reduced on one,
// full rank with a deflated stiff part at cond(E) 6.8e15 on the other
// (L5JDVN). Whatever route each takes, a response returned with a nil or
// unverified error is finite.
func TestTimeResponseDeflatedFoldFinite(t *testing.T) {
	for _, k := range deflatedFoldCases {
		for _, api := range timeResponseAPIs {
			resp, err := k.run(t, api)
			if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
				continue
			}
			if resp == nil || !allFiniteDense(resp.Y) {
				t.Errorf("%s %s: err %v with response %t; want a finite response", k.name, api, err, resp != nil)
			}
		}
	}
}

// deflatedFoldCases: stfr/2721 as generated on arm64 and on amd64.
var deflatedFoldCases = []pencilRouteCase{
	{
		name:   "stfr/2721 arm64",
		a:      mat.NewDense(5, 5, []float64{-0.2365972834812036, 0.43868039482443466, 0.6055969568327981, -0.23848967951418737, 0.47562772698068273, 0.013776168388773824, -0.33483494691024174, -0.9998497636845833, 0.39686727743416284, 0.9085325179518626, 0.13996537915910934, 0.35259856635017517, -0.8104892814755639, 0.2994113065531124, -0.0735712724635151, 0.6047811521076984, 0.34857199245114073, -0.7877930167688196, 0.2603488642834427, 0.7117490322396199, 0.4666734814347152, -0.1391298536602045, 0.031205656847872854, -0.5206174766192914, 0.2559178899251764}),
		b:      mat.NewDense(5, 1, []float64{-0.8683932338774942, 0.7238361187260356, -1.4293185080601525, -0.18295260027805005, 1.2172016256717983}),
		c:      mat.NewDense(1, 5, []float64{0.41032847938795053, -0.7565202576766249, 1.1864230450343816, -1.6449954453458178, -2.336713865196624}),
		d:      mat.NewDense(1, 1, []float64{-1.7368811820679153}),
		e:      mat.NewDense(5, 5, []float64{0.06645695144969732, 0.1680927391138206, 0.4066309507126808, 0.5462049270887118, -0.31122372127790754, 0.20961867527435998, 0.29027897529294816, 0.28728510357504944, 0.23625960344123123, -0.06286327017740599, 0.7296269386342688, -0.23086414335619315, -0.276115818141451, 0.41582428174144, 0.05045943565345471, 0.0075429232485508995, 0.10661800728571277, 0.6175097075667875, -0.03529330801769599, 0.06054931626051066, -0.4338017771804795, -0.07173081342679036, -0.047014199588396303, 0.3342560500194762, -0.4080294897487635}),
		x0:     []float64{-0.2808993981632716, 0.5777116277256494, 0.3337003557356768, 1.3214517282996388, 0.3905848939659185},
		line:   1e-07,
		tFinal: 0,
	},
	{
		name:   "stfr/2721 amd64",
		a:      mat.NewDense(5, 5, []float64{-0.2365972834812036, 0.43868039482443466, 0.6055969568327981, -0.23848967951418737, 0.47562772698068273, 0.013776168388773824, -0.33483494691024174, -0.9998497636845833, 0.39686727743416284, 0.9085325179518626, 0.13996537915910934, 0.35259856635017517, -0.8104892814755639, 0.2994113065531124, -0.0735712724635151, 0.6047811521076984, 0.34857199245114073, -0.7877930167688196, 0.2603488642834427, 0.7117490322396199, 0.4666734814347152, -0.1391298536602045, 0.031205656847872854, -0.5206174766192914, 0.2559178899251764}),
		b:      mat.NewDense(5, 1, []float64{-0.8683932338774942, 0.7238361187260356, -1.4293185080601525, -0.18295260027805005, 1.2172016256717983}),
		c:      mat.NewDense(1, 5, []float64{0.41032847938795053, -0.7565202576766249, 1.1864230450343816, -1.6449954453458178, -2.336713865196624}),
		d:      mat.NewDense(1, 1, []float64{-1.7368811820679153}),
		e:      mat.NewDense(5, 5, []float64{0.0664569514496973, 0.1680927391138206, 0.4066309507126808, 0.5462049270887117, -0.31122372127790754, 0.20961867527435998, 0.2902789752929481, 0.28728510357504944, 0.2362596034412312, -0.062863270177406, 0.7296269386342689, -0.2308641433561932, -0.27611581814145103, 0.41582428174144004, 0.05045943565345466, 0.0075429232485508734, 0.10661800728571272, 0.6175097075667875, -0.03529330801769598, 0.06054931626051063, -0.4338017771804795, -0.07173081342679033, -0.047014199588396255, 0.3342560500194762, -0.40802948974876346}),
		x0:     []float64{-0.2808993981632716, 0.5777116277256494, 0.3337003557356768, 1.3214517282996388, 0.3905848939659185},
		line:   1e-07,
		tFinal: 0,
	},
}

// The residual bound used to reject the free split of cond/813 and
// the forced split of strad1m/33. Both are within budget.
var bandFreeMarginCase = pencilRouteCase{
	name:       "cond/813#1",
	a:          mat.NewDense(5, 5, []float64{-0.17258718554950625, -0.3289983061532421, 1.1701124098675586, 0.4792195825989942, 0.005678865984842241, 0.08585422326963174, 0.7777909760834822, 0.7288252183881383, 0.16779160692588502, 0.37928954801957687, 0.6371697994241934, -0.5121704301248042, 0.3312927598679084, 0.6070800469910637, 0.991261400563511, -0.26456768365831596, -0.29788139035941064, -0.24497068110306408, -0.4377429814965823, -0.18572570222912974, 0.20338456603426439, -1.1469323406827794, 0.2792651107959476, -0.3763831272367879, -0.2132810085138343}),
	b:          mat.NewDense(5, 1, []float64{-1.7740380848958388, -0.6987722883707685, 1.0247788581406798, -0.7382018312495757, -1.4976085335860838}),
	c:          mat.NewDense(1, 5, []float64{-0.4083465645328853, -0.8552878812489961, 1.5900513651251225, -0.16454247861054627, 0.9554901134443674}),
	d:          mat.NewDense(1, 1, []float64{-0.26085410484787874}),
	e:          mat.NewDense(5, 5, []float64{0.13842887308802515, -0.22798912433318047, 0.17660068197222575, 0.3884137765149996, -0.03269079039077617, -0.14150812516595782, -0.17580893265771108, 0.016749758630356455, 0.27395644893979015, 0.408284536282962, 0.47904206489189094, 0.6051701405779009, 0.24295323797238058, 0.31988898963280726, -0.21245974753871108, 0.1856044153130515, 0.08531968879760357, 0.25882182832486345, 0.2230314062419822, -0.07665211239154186, 0.16181043458712527, -0.056367880463976026, -0.17768670682221183, 0.3998028651409047, 0.027292197567575817}),
	x0:         []float64{-0.18555030213372967, 0.3280633680468587, -0.13370623237020096, 0.8232153603974303, 0.6469928203506257},
	line:       1e-7,
	tFinal:     0.02,
	lsimTFinal: 0.02,
	lsimX0Peak: 46435.944995441554,
	lsimX0Ref:  map[int]float64{0: -0.06510527679333102, 1: -1.0747707808415377, 10: -13.051791019063275, 50: -166.71601146173117, 100: -1150.6293993262404, 150: -7383.475939736848, 200: -46435.944995441554},
	initialRef: [][2]float64{{0.0, 0.06532177563060836}, {0.005034013605442177, -116.42659830130147}, {0.010068027210884354, -854.078176785755}, {0.015102040816326531, -5539.4294543000005}, {0.02, -33590.22957378479}},
	impulseRef: [][2]float64{{0.0, -3379.8817784120265}, {0.005034013605442177, -21082.0692172322}, {0.010068027210884354, -133605.3204461175}, {0.015102040816326531, -848719.792097583}, {0.02, -5130392.353600716}},
	stepRef:    [][2]float64{{0.005034013605442177, -48.819615688038354}, {0.010068027210884354, -355.4761279428869}, {0.01510204081632653, -2302.480273771691}, {0.02, -13958.325066885654}},
}

var bandForcedMarginCase = pencilRouteCase{
	name:       "strad1m/33",
	a:          mat.NewDense(5, 5, []float64{-0.7912855411995324, -1.4392771242537565, -0.8202475822352305, 0.3785163055842314, 0.35608292864039087, -0.8514858500861348, -0.5533502890283765, -0.33713362399298724, -0.2677849374641444, -0.10349748230400746, -0.29118024969731915, 1.127679959039293, 0.46291240999472943, 0.41544098886701897, 0.1403505363006791, -0.13114837511387334, 0.8068760079266643, 0.9300584851673328, -0.7250045005770713, -0.123626564726246, -0.14567616663004077, 0.7175624481316832, -0.4773364597628918, 0.08620853982082134, -0.6314464073554442}),
	b:          mat.NewDense(5, 1, []float64{1.5282208781672335, 0.12043599017898422, -0.027912455492656328, 0.05745938143527913, -0.08941167921337348}),
	c:          mat.NewDense(1, 5, []float64{-1.3855212619675537, -1.1039084880360859, -0.5624553341537994, 1.449874654763939, 0.5169818355810525}),
	d:          mat.NewDense(1, 1, []float64{0}),
	e:          mat.NewDense(5, 5, []float64{0.36592323061785714, 0.6375034306961282, 0.17602579709329194, 0.008701814458460548, -0.06801603160220754, 0.34401799357053436, 0.3282324118394315, -0.0370047587691862, 0.09154758305357374, -0.19588945844220026, 0.04849010537092995, -0.328292366639097, -0.28496457229294386, 0.12806728255784947, -0.2099216788099703, 0.24887877189706525, -0.30941798816790006, -0.4352184117634045, 0.2343581863542042, -0.40787681879685633, -0.37798178571883784, -0.15841384582203102, 0.19172214305682736, -0.16275473492124118, 0.31368815481856843}),
	x0:         []float64{-1.5959010179790596, -0.32307273419518445, 0.5998407593178833, -0.1441179078750263, 1.2598334651237886},
	line:       1e-07,
	tFinal:     2,
	lsimX0Peak: 802.9743486431486,
	lsimX0Ref:  map[int]float64{1: -192.61492332228596, 10: -464.3697728183692, 50: -452.6055223758274, 100: -293.42166243805735, 150: -354.9731122317924, 200: -385.5383864870978},
	initialRef: [][2]float64{{0, 2.6727720066160607}, {0.5, 0.7571267722131978}, {1, 0.3719929225676308}, {1.5000000000000002, 0.20063396454765167}, {2, 0.11453056704359534}},
	impulseRef: [][2]float64{{0, -107162.90770134472}, {0.5, -228.23737285858618}, {1, -37.31285069225132}, {1.5000000000000002, 6.340009670414376}, {2, 12.145854636863785}},
	stepRef:    [][2]float64{{0.5, -637.0520415748222}, {1, -692.7086537432759}, {1.5000000000000002, -697.6066090303009}, {2, -692.3089877907194}},
}
