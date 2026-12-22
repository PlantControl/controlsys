package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// bandDescriptorCase is a frozen continuous descriptor with an LU
// condition estimate of E in [1e4, 1e6) (5ZCX6J census rows), with 320-bit
// references of the census Lsim input at dt 0.01 (lsimRef by sample index,
// lsimPeak the largest |y| over the 201 samples) and of the step response
// at t = 1 and 2. line is the rounding-aware bound max(1e-7, DC descriptor
// bar relative to |G(0)|) on the error relative to the peak.
type bandDescriptorCase struct {
	name          string
	a, b, c, d, e *mat.Dense
	lsimPeak      float64
	lsimRef       map[int]float64
	stepRef       [2]float64
	line          float64
}

func (k bandDescriptorCase) sys(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(k.a, k.b, k.c, k.d, k.e, 0)
	if err != nil {
		t.Fatalf("%s: %v", k.name, err)
	}
	return sys
}

func bandLsimInput() ([]float64, *mat.Dense) {
	const nt, dt = 201, 0.01
	tt := make([]float64, nt)
	u := mat.NewDense(nt, 1, nil)
	for i := range nt {
		tt[i] = float64(i) * dt
		u.Set(i, 0, math.Sin(1.3*tt[i]/(dt*20))+0.5)
	}
	return tt, u
}

// checkBandResponses runs Lsim and Step (tFinal 1 and 2) on k, passes each
// result to accept, and checks every returned response against the
// references within k.line.
func checkBandResponses(t *testing.T, k bandDescriptorCase, accept func(api string, resp *TimeResponse, err error)) {
	t.Helper()
	sys := k.sys(t)
	tt, u := bandLsimInput()
	resp, err := Lsim(sys, u, tt, nil)
	accept("Lsim", resp, err)
	if resp != nil && k.lsimRef != nil {
		worst := 0.0
		for i, ref := range k.lsimRef {
			worst = math.Max(worst, math.Abs(resp.Y.At(0, i)-ref))
		}
		if !(worst <= k.line*k.lsimPeak) {
			t.Errorf("%s Lsim: max error %g over %g·%g", k.name, worst, k.line, k.lsimPeak)
		}
	}
	peak := math.Max(math.Abs(k.stepRef[0]), math.Abs(k.stepRef[1]))
	for j, tf := range []float64{1, 2} {
		resp, err := Step(sys, tf)
		accept("Step", resp, err)
		if resp == nil || k.lsimRef == nil {
			continue
		}
		last := len(resp.T) - 1
		if resp.T[last] != tf {
			t.Fatalf("%s Step: last sample at %g, want %g", k.name, resp.T[last], tf)
		}
		if e := math.Abs(resp.Y.At(0, last) - k.stepRef[j]); !(e <= k.line*peak) {
			t.Errorf("%s Step(%g): error %g over %g·%g", k.name, tf, e, k.line, peak)
		}
	}
}

// TestStepLsimBandRefusedSplitUnverified: a band descriptor whose pencil
// split is refused beside a stiff pair at 1e16–1e19, where the LU fold is
// O(1) wrong or overflows, never returns a response with a nil error: the
// fold's response comes with ErrAccuracyUnverified, or no response and
// ErrSchurFailed when a sample is not finite (5ZCX6J, Q2).
func TestStepLsimBandRefusedSplitUnverified(t *testing.T) {
	for _, k := range bandRefusedCases {
		checkBandResponses(t, k, func(api string, resp *TimeResponse, err error) {
			switch {
			case err == nil:
				t.Errorf("%s %s: nil error on a refused split", k.name, api)
			case resp != nil && !errors.Is(err, ErrAccuracyUnverified):
				t.Errorf("%s %s: response with err = %v, want ErrAccuracyUnverified", k.name, api, err)
			case resp != nil && !allFiniteDense(resp.Y):
				t.Errorf("%s %s: non-finite response returned", k.name, api)
			case resp == nil && !errors.Is(err, ErrSchurFailed):
				t.Errorf("%s %s: err = %v, want ErrSchurFailed", k.name, api, err)
			}
		})
	}
}

// TestStepLsimBandCertificateMarginAccuracy: band rows whose split
// certificate sits near ζ″ = 1 beside a near-defective stiff pair, refused
// on one arch and certified on another (5ZCX6J census: strad1m/4 and /493
// refused on arm64, /152 on amd64). Either way the response is within the
// line and the error is nil or ErrAccuracyUnverified.
func TestStepLsimBandCertificateMarginAccuracy(t *testing.T) {
	for _, k := range bandMarginCases {
		checkBandResponses(t, k, func(api string, resp *TimeResponse, err error) {
			if resp == nil || (err != nil && !errors.Is(err, ErrAccuracyUnverified)) {
				t.Errorf("%s %s: response %t, err = %v; want a response, nil or unverified", k.name, api, resp != nil, err)
			}
		})
	}
}

// TestStepLsimBandCertifiedPencilParts: certified band rows take the
// pencil parts and return nil within the line. strad1m/212 stores its O(1)
// slow block beside 1e9 entries, so its DC descriptor bar (8.4e-4
// relative) is the line (5ZCX6J, Q1); strad1m/65 has ζ″ 0.79, above
// stiffHoldZeta and within the Step and Lsim limit 1 (Q3).
func TestStepLsimBandCertifiedPencilParts(t *testing.T) {
	for _, k := range bandCertifiedCases {
		if form, err := k.sys(t).zeroStateResponseForm(); err != nil || form.parts == nil || form.fold != (foldVerdict{}) {
			t.Fatalf("%s: zero-state form: %d parts, fold %v, err %v; want the pencil parts", k.name, len(form.parts), form.fold, err)
		}
		checkBandResponses(t, k, func(api string, resp *TimeResponse, err error) {
			if err != nil || resp == nil {
				t.Errorf("%s %s: err = %v", k.name, api, err)
			}
		})
	}
}

// TestStepLsimFoldRouteUnchanged: below cond(E) 1e4, and for explicit
// models, the zero-state route keeps the LU fold, sample for sample.
func TestStepLsimFoldRouteUnchanged(t *testing.T) {
	desc := bandFoldCase.sys(t)
	fold, _, _, err := desc.timeResponseForm(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, sys := range []*System{desc, fold} {
		if r := sys.zeroStateRoute(); r.keep || r.parts != nil || r.fold != (foldVerdict{}) {
			t.Fatalf("zeroStateRoute = %+v; want the fold", r)
		}
	}
	same := func(api string, a, b *TimeResponse, ea, eb error) {
		t.Helper()
		if ea != nil || eb != nil {
			t.Fatalf("%s: errors %v, %v", api, ea, eb)
		}
		ra, ca := a.Y.Dims()
		if rb, cb := b.Y.Dims(); ra != rb || ca != cb {
			t.Fatalf("%s: dims %d×%d vs %d×%d", api, ra, ca, rb, cb)
		}
		for i := range ra {
			for j := range ca {
				if math.Float64bits(a.Y.At(i, j)) != math.Float64bits(b.Y.At(i, j)) {
					t.Fatalf("%s: sample (%d, %d) %v vs fold %v", api, i, j, a.Y.At(i, j), b.Y.At(i, j))
				}
			}
		}
	}
	tt, u := bandLsimInput()
	ra, ea := Lsim(desc, u, tt, nil)
	rb, eb := Lsim(fold, u, tt, nil)
	same("Lsim", ra, rb, ea, eb)
	ra, ea = Step(desc, 2)
	rb, eb = Step(fold, 2)
	same("Step", ra, rb, ea, eb)
}

// sameBandSamples fails unless a and b are both nil-error responses with
// bit-identical samples.
func sameBandSamples(t *testing.T, what string, a, b *TimeResponse, ea, eb error) {
	t.Helper()
	if ea != nil || eb != nil {
		t.Fatalf("%s: errors %v, %v", what, ea, eb)
	}
	ra, ca := a.Y.Dims()
	if rb, cb := b.Y.Dims(); ra != rb || ca != cb {
		t.Fatalf("%s: dims %d×%d vs %d×%d", what, ra, ca, rb, cb)
	}
	for i := range ra {
		for j := range ca {
			if math.Float64bits(a.Y.At(i, j)) != math.Float64bits(b.Y.At(i, j)) {
				t.Fatalf("%s: sample (%d, %d) %v vs fold %v", what, i, j, a.Y.At(i, j), b.Y.At(i, j))
			}
		}
	}
}

// TestLsimBandInitialStatePencilRoute: with x0 ≠ 0 a band descriptor takes
// the pencil parts when both the forced and the free split are certified
// (KFHDB7 R1), within 1e-7 of the peak of Lsim of the fold from the scaled
// x0; with either split refused (R2) it returns the fold's samples bit for
// bit with an error wrapping ErrAccuracyUnverified (strad1m/4, refused on
// arm64).
func TestLsimBandInitialStatePencilRoute(t *testing.T) {
	tt, u := bandLsimInput()
	for _, k := range []bandDescriptorCase{bandCertifiedCases[0], bandMarginCases[0]} {
		desc := k.sys(t)
		n, _, _ := desc.Dims()
		x0 := mat.NewVecDense(n, nil)
		for i := range n {
			x0.SetVec(i, 1-0.3*float64(i))
		}
		fold, fx0, _, err := desc.timeResponseForm(x0)
		if err != nil {
			t.Fatal(err)
		}
		ra, ea := Lsim(desc, u, tt, x0)
		rb, eb := Lsim(fold, u, tt, fx0)
		if !stiffFoldReference(eb) || rb == nil {
			t.Fatalf("%s: Lsim of the fold: %v", k.name, eb)
		}
		if ea != nil {
			if ra == nil || !errors.Is(ea, ErrAccuracyUnverified) {
				t.Fatalf("%s: Lsim x0: response %t, err %v; want nil or unverified", k.name, ra != nil, ea)
			}
			sameBandSamples(t, k.name+" Lsim x0", ra, rb, nil, nil)
			continue
		}
		if k.name == bandCertifiedCases[0].name && !stiffDescriptorPartsKept(desc, x0) {
			t.Fatalf("%s: free split not certified", k.name)
		}
		peak, worst := 0.0, 0.0
		ry, cy := rb.Y.Dims()
		for i := range ry {
			for j := range cy {
				peak = math.Max(peak, math.Abs(rb.Y.At(i, j)))
				worst = math.Max(worst, math.Abs(ra.Y.At(i, j)-rb.Y.At(i, j)))
			}
		}
		if !(worst <= 1e-7*peak) {
			t.Errorf("%s: Lsim x0 off the fold by %.3g of the peak %.3g", k.name, worst/peak, peak)
		}
	}
}

// stiffDescriptorPartsKept reports that the free split of sys from x0 is
// certified (newPencilRoute keeps its parts).
func stiffDescriptorPartsKept(sys *System, x0 *mat.VecDense) bool {
	r := newPencilRoute(stiffFreeParts(sys, x0))
	return r.keep && r.err == nil
}

// TestStepInfoForSystemBandUnverifiedStep: StepInfoForSystem passes a
// step response that Step returns with ErrAccuracyUnverified on to its
// metrics, with the same error (strad1m/4, refused on arm64).
func TestStepInfoForSystemBandUnverifiedStep(t *testing.T) {
	sys := bandMarginCases[0].sys(t)
	info, err := StepInfoForSystem(sys, 2, nil)
	if info == nil || (err != nil && !errors.Is(err, ErrAccuracyUnverified)) {
		t.Fatalf("StepInfoForSystem: info %t, err = %v; want metrics, nil or unverified", info != nil, err)
	}
}

// TestModelArrayStepBandUnverifiedStep: ModelArray.Step keeps a response
// that Step returns with ErrAccuracyUnverified (a refused band split,
// strad1m/47) beside a certified one, and comes with that error.
func TestModelArrayStepBandUnverifiedStep(t *testing.T) {
	models := []*System{bandRefusedCases[2].sys(t), bandCertifiedCases[0].sys(t)}
	arr, err := NewModelArray([]int{2}, models)
	if err != nil {
		t.Fatal(err)
	}
	single, serr := Step(models[0], 2)
	got, err := arr.Step(2)
	if single == nil {
		if got != nil || !errors.Is(err, ErrSchurFailed) {
			t.Fatalf("ModelArray.Step: response %t, err = %v; want ErrSchurFailed as Step (%v)", got != nil, err, serr)
		}
		return
	}
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("ModelArray.Step: response %t, err = %v; want the responses with ErrAccuracyUnverified", got != nil, err)
	}
	for i, m := range models {
		resp, rerr := got.ResponseFlat(i)
		want, _ := Step(m, 2)
		if rerr != nil || resp == nil {
			t.Fatalf("model %d: %v", i, rerr)
		}
		sameBandSamples(t, "ModelArray.Step", resp, want, nil, nil)
	}
}

// TestLsimBandZeroInitialStateZeroStateRoute: an explicit all-zero x0 is
// the zero-state response: the same route, error class and samples as a
// nil x0, on refused (strad1m/69, /4 on arm64) and certified band rows.
func TestLsimBandZeroInitialStateZeroStateRoute(t *testing.T) {
	tt, u := bandLsimInput()
	class := func(err error) string {
		switch {
		case err == nil:
			return "nil"
		case errors.Is(err, ErrAccuracyUnverified):
			return "unverified"
		case errors.Is(err, ErrSchurFailed):
			return "schur"
		}
		return err.Error()
	}
	for _, k := range []bandDescriptorCase{bandRefusedCases[0], bandMarginCases[0], bandCertifiedCases[0]} {
		sys := k.sys(t)
		n, _, _ := sys.Dims()
		ra, ea := Lsim(sys, u, tt, nil)
		rb, eb := Lsim(sys, u, tt, mat.NewVecDense(n, nil))
		if class(ea) != class(eb) {
			t.Fatalf("%s: nil x0 %v, zero x0 %v", k.name, ea, eb)
		}
		if (ra == nil) != (rb == nil) {
			t.Fatalf("%s: response nil %t vs %t", k.name, ra == nil, rb == nil)
		}
		if ra != nil {
			sameBandSamples(t, k.name+" Lsim zero x0", ra, rb, nil, nil)
		}
	}
}

var bandRefusedCases = []bandDescriptorCase{
	{
		name: "strad1m/69",
		a:    mat.NewDense(5, 5, []float64{1.4481550659433225e+14, -3.72487469179656e+14, -2.26028438988844e+13, -1.3187592353156752e+14, -1.865740185587669e+13, 6.416619869360725e+14, -2.0688190301426835e+15, 3.4458423774749805e+13, -9.871850124204205e+14, 2.6133314877617678e+14, 6.708468317364186e+14, -5.413593615795331e+13, -6.424722539420539e+14, 9.985158260749969e+14, -1.4607238471979648e+15, 8.936081284186731e+13, -5.802051318705756e+14, 9.877912635068223e+13, -4.1874310883985256e+14, 2.765668661504949e+14, 7.946555671564335e+14, -7.474682656385574e+14, -5.411798658971673e+14, 5.24789978054537e+14, -1.1684319698792062e+15}),
		b:    mat.NewDense(5, 1, []float64{-1.282780633046293, 1.1209936092136428, 0.7408367602325473, 1.3127537121670978, -0.22584811723458334}),
		c:    mat.NewDense(1, 5, []float64{-0.1116589904093155, -0.2660869193694629, -1.0157462346917263, -1.6079973063359485, -0.25881056360791255}),
		d:    mat.NewDense(1, 1, []float64{0}),
		e:    mat.NewDense(5, 5, []float64{0.7929317676425517, 0.39154263708386505, -0.21688174370600105, -0.23792328186492398, 0.28240145936450656, -0.14215952242315924, -0.0015392564199475157, 0.12170175613716108, -0.14183335957106333, -0.21573327400108672, -0.0481040104118354, -0.05793095243452318, -0.028121072198815985, 0.10639923454884542, 0.06525211867193609, -0.01374326910345624, -0.24902609002870577, -0.2888649322258807, 0.6560429844527532, 0.5784054015759849, 0.012375511956452923, 0.006889970101301717, -0.002486553765735029, -0.005728392383463584, 0.0026823358906858017}),
	},
	{
		name: "strad1m/83",
		a:    mat.NewDense(5, 5, []float64{8.271869641451632e+11, 6.3260691028246875e+12, 2.874682860259424e+12, -4.411969585855686e+12, 1.5906733550394055e+12, -3.4587523581626436e+12, -1.5590214049484856e+12, 2.992469587088356e+11, -3.3795461383756484e+12, 4.322570377878043e+12, -1.3951205494203813e+12, 1.2080507952013572e+12, 1.0297852238877777e+12, -2.9738967026806523e+12, 2.553337429422064e+12, 9.043132277046711e+11, -1.7884958409926125e+10, -2.8882080929569684e+11, 1.2567146508393516e+12, -1.317744339260104e+12, 3.2243981457280845e+12, 4.811882605614928e+12, 1.3831501442963433e+12, 2.0558553687131183e+11, -2.54910892897993e+12}),
		b:    mat.NewDense(5, 1, []float64{-2.1290867452326157, 0.5866905584482867, -0.3005127212483576, -0.2863591817721328, -1.4184298419296817}),
		c:    mat.NewDense(1, 5, []float64{-0.6605644558015084, 0.2588231831322923, -0.12828961957369459, -0.4815464437693369, 0.9290540493924658}),
		d:    mat.NewDense(1, 1, []float64{0}),
		e:    mat.NewDense(5, 5, []float64{0.1202974727973153, 0.04358785966960841, -0.07110134169059189, 0.11268329981263304, 0.2049930597792812, 0.15612770790689032, 0.06566405258086268, 0.006100247526430164, 0.2517967847706619, 0.34501704670442035, -0.4241545488780126, -0.13875973450886347, 0.4132153549329417, -0.22274077046885532, -0.5922109010009757, -0.16129545871946654, 0.0015083682736089885, 0.7455707505596553, 0.5469324417634697, 0.2474890171846098, -0.0016976969493057497, -0.001231583533416661, -0.005534011808392392, -0.00859231938063536, -0.008113500442949758}),
	},
	{
		name: "strad1m/47",
		a:    mat.NewDense(5, 5, []float64{-8.120874984673038e+11, -4.3261718192713635e+11, -7.91028810314267e+11, 8.626615644102213e+11, 9.165887415584082e+10, 7.634430669557843e+10, 5.089198803842314e+10, 4.3397603451496635e+10, -1.1250080986236093e+11, 4.756994070493247e+10, -1.0265510933561791e+12, -5.229939115772311e+11, -1.0722547749019375e+12, 1.0171413947887601e+12, 2.4708990921303815e+11, 8.984787525648634e+10, 5.4264326721140625e+11, -1.41143695060528e+12, -1.6154573182809343e+12, 2.7095775730357085e+12, 1.3923362933183132e+12, 7.103069397387688e+11, 1.4514244105528462e+12, -1.382515345973208e+12, -3.298706488196044e+11}),
		b:    mat.NewDense(5, 1, []float64{-2.0700546119914667, -0.601917006172052, 1.3055013157273838, -0.9574234974066497, -1.4276384385580916}),
		c:    mat.NewDense(1, 5, []float64{-0.3453373581722362, 1.0952164893181042, -0.7702041743194266, -0.08153943250542081, 0.14603880101106523}),
		d:    mat.NewDense(1, 1, []float64{0}),
		e:    mat.NewDense(5, 5, []float64{-0.0309045851839889, 0.4581482344918461, -0.5207059037311265, -0.22419721813897384, -0.4956312645469523, -0.6515072770868607, 0.3873146135103989, 0.2441822863942582, -0.1906567606743607, -0.042439530375183006, 0.36840938221485775, -0.22285453025520424, -0.1333674695907627, 0.10967868627889665, 0.028332135087623226, 0.013997712582386477, 0.007893351555954426, -0.02486028857003842, -0.0038069743494793524, -0.017361470409092892, 0.2883619020924806, 0.08113351699020255, -0.41387494094820043, -0.039141051559020715, -0.2647352542817752}),
	},
}

var bandMarginCases = []bandDescriptorCase{
	{
		name:     "strad1m/4",
		a:        mat.NewDense(5, 5, []float64{-0.7348730438224707, 0.6307037920820854, 0.5490383914167706, -0.6918896500016386, 0.5032759563592532, -0.6374978554699733, -0.4313836116537795, -0.7308769510288003, 0.5738222652078473, 0.08620046056065188, -0.31513161714425947, -0.2586837330858311, 1.0926866440756429, -0.18990238914654212, 0.50962287858423, -0.28128010774069573, 0.3605202942077465, 0.6312554191867068, -0.5083640847345544, 0.27099288695467605, -0.9675634581837611, 0.18894968501282774, 1.3142387042489097, -0.7809897123758717, -0.8021308661987838}),
		b:        mat.NewDense(5, 1, []float64{2.1012916646072712, -0.21458453287896823, 1.4799341197455362, 0.6665845247446375, 1.4031289435110794}),
		c:        mat.NewDense(1, 5, []float64{-1.1106090126071233, -0.7878061711430203, 0.3630374362748621, 0.17286096578032203, 0.5628664931298792}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{0.23269809707856187, -0.016341525914343572, -0.382750593975936, -0.035730730673785474, -0.1850258837914285, 0.15120658874736082, 0.2435508811456552, 0.20290359104861497, -0.36415218252775694, -0.42836759951399034, 0.3919988115487556, 0.09919373052826828, -0.41962527301908703, -0.2301798074345505, -0.46533202965736725, 0.13801337524106314, -0.055474299146302204, -0.30835586856463765, 0.04021472085790941, -0.05424529739234087, 0.07383827410527587, -0.2645727521546936, -0.5823211484237663, 0.3365859688300755, 0.25574944204474576}),
		lsimPeak: 6293.818142865831,
		lsimRef:  map[int]float64{1: -2393.7727679791033, 10: -4776.437969478692, 50: -629.6104850954556, 100: -2502.2435260646453, 150: 672.9057888482965, 200: -3256.140324429956},
		stepRef:  [2]float64{-2714.890369791776, -2147.0725874508094},
		line:     1e-07,
	},
	{
		name:     "strad1m/493",
		a:        mat.NewDense(5, 5, []float64{0.5515102024652285, -0.7833653532312258, 0.10755670551755354, 0.09634638879373336, 1.2708921472619634, -0.033420830988616326, 0.49208775823949563, -1.3942138633681638, -0.03821969389785711, -1.429817137634412, 0.5742204964406402, -0.30291756615218424, 0.03923698689651008, 0.4807579290520873, -0.7846652440107645, -0.7410256337117004, 0.11226839746199131, -0.3628235350296291, 0.9530710225528742, -0.4599785784499178, 0.36644995539663966, -0.45078139604521933, 0.32121204415545856, 0.04142424008692216, 0.6766657144951773}),
		b:        mat.NewDense(5, 1, []float64{-0.7593568943048541, -0.6547689018045337, -0.5031573384783249, -0.5066111179378509, 1.6233346458605318}),
		c:        mat.NewDense(1, 5, []float64{-1.474405425339563, -0.7415925896890381, -0.2100035708814886, 1.2086852100081922, 1.2971661498027198}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{-0.15995140413906006, -0.03146655619056294, -0.14892992181182116, -0.0596440317201953, -0.5265859221834158, 0.23786145142245368, 0.01995299672889796, 0.21139649612816871, 0.012731221134431436, 0.62756038864144, -0.035604535984189986, 0.06654235031741405, -0.00553024996436201, 0.19493765398002813, 0.3090507391179122, 0.49210567676345846, -0.2147646465623027, 0.34115989301502636, -0.6986915972192995, -0.1857877323273731, -0.14866632829723386, 0.010397785941597841, -0.12353072525383578, 0.056785673820066114, -0.2596804710720726}),
		lsimPeak: 22028.506527385904,
		lsimRef:  map[int]float64{1: -8093.437154954864, 10: -16409.47506820554, 50: -3070.1264294897846, 100: -8172.747690044077, 150: 1786.2744499225769, 200: -10550.83705985866},
		stepRef:  [2]float64{-9821.919998805613, -7271.345886615866},
		line:     1e-07,
	},
	{
		name:     "strad1m/152",
		a:        mat.NewDense(5, 5, []float64{-0.11089470490763173, 0.04963133201049421, 1.0098291508797477, 0.0905029702674306, -1.0401328068115225, -0.4216427373462752, -0.6013863618731491, -0.20376397651387385, -0.3307156017008258, -0.04017020658172281, -0.07377051571332381, 1.903197009658868, 0.9114702137612709, 0.6880793723925391, -1.3496338956333267, -0.06409838699341049, -0.4653096629319975, 0.0630819423381192, 1.0160069982989461, 0.18702420614974882, 0.5558171065234483, 0.4673311568665779, 0.6124527031730833, 0.18684052443132332, -0.21737750587455784}),
		b:        mat.NewDense(5, 1, []float64{-1.0503507237461134, 0.37541212794979245, 0.7978491064663661, 0.18660788733692776, 0.09050277027653005}),
		c:        mat.NewDense(1, 5, []float64{-0.7600452853622809, 1.2883639360435297, -1.9105184443944938, -0.11242044393966878, -0.3951188264663946}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{0.12619118825168554, -0.23618392010200934, -0.11689935107519556, -0.20049330264462564, 0.4704790527004059, 0.24577203294657202, 0.1952202659435112, 0.15652921898012492, -0.1877274218358746, 0.32746245222543613, -0.13978276430264555, -0.6831341317312293, -0.424478301755643, -0.07026149263257739, 0.3279049336659668, 0.23977590854396214, 0.10908664675846516, 0.10498728369118658, -0.2083508417478807, 0.3926274855282834, -0.2753128702426066, -0.2518321484404156, -0.19478144641760936, 0.2000211355243828, -0.3370345359570677}),
		lsimPeak: 4935.332945014579,
		lsimRef:  map[int]float64{1: 1397.0900662359873, 10: 3048.9283453745766, 50: 2030.3752960157126, 100: 2231.8857242303766, 150: 1674.8047486905716, 200: 2991.2710784053356},
		stepRef:  [2]float64{3904.359192372395, 4347.682519624882},
		line:     1e-07,
	},
}

var bandCertifiedCases = []bandDescriptorCase{
	{
		name:     "strad1m/0",
		a:        mat.NewDense(5, 5, []float64{0.48366786668105943, -0.0280153421328026, 1.119368380327984, 0.15915813474549304, 0.19653075770902084, -0.3228942324629485, 0.003195994667127785, 0.07087388325489949, -0.1341199041338629, -1.1470871486865406, -0.27505680435301105, 0.6863374067757859, 0.19429010681103756, 0.80049484716778, 0.1680767615391183, 0.7728970183185699, 1.18320199960931, 1.027185513831099, -0.6287607289592436, 1.3189427161727727, -0.09335665854644609, 0.5061249082520383, -0.06623454588972841, -0.010680682878056005, 0.15797874469665318}),
		b:        mat.NewDense(5, 1, []float64{-0.6968496073640426, 1.3808621694502041, 0.5127800819174183, -0.2312946830220524, 0.15864929265512778}),
		c:        mat.NewDense(1, 5, []float64{0.004841099021844107, 0.43307688333812716, 0.3487591228921536, 1.1705014406896568, -1.5600587138866053}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{-0.05470351440291011, 0.3753628834709289, -0.8322125330094609, -0.23864849238020766, -0.0994660613110215, 0.10510636299026381, 0.21497456218882927, 0.029508630065069503, -0.10786376491799818, 0.30867700535409026, -0.026939973607859616, -0.020187873429903847, -0.06612751287447645, 0.0065174814961406315, -0.07473980866274038, -0.24233714288016964, -0.40044204771359254, -0.22769764690138006, 0.1910741787650292, -0.6997286654033156, -0.035941013035311366, -0.21068024275593966, 0.21983418134437996, 0.11985837724071345, -0.12278066155537791}),
		lsimPeak: 1056.5703621131013,
		lsimRef:  map[int]float64{1: 346.91369535838476, 10: 735.5259575235078, 50: 329.46923095085634, 100: 435.19393798732153, 150: 162.9402393411203, 200: 571.771050294111},
		stepRef:  [2]float64{690.6386057332523, 663.2791644191783},
		line:     1e-07,
	},
	{
		name:     "cond/13",
		a:        mat.NewDense(6, 6, []float64{-0.697237787605389, -0.13986461000468597, -0.6271376368051841, 0.8763349935027737, 0.5779677502593388, -0.02212539988385931, 0.5156889324869763, 0.6979966575453024, 0.8112070724560141, 0.4671415123141933, 0.0725513879740198, 0.6319314167884111, -0.9291983175450724, 1.299185245362402, -0.30929153058947456, -0.8547564777917549, 0.0766201714131157, 0.1961464067159669, 0.6224722325309295, -0.26946842247700786, -0.21854820472143144, 0.021305920189906846, 0.6936609961726787, -0.2844378869514741, -1.8545130383709205, -0.9938092623762893, 0.912522202837776, 0.35360241689331556, 0.3639452419686, -0.6048344706591624, 0.241372088685754, 0.8646830938414553, -0.13286407604062678, -0.28614204705475155, -0.37454967945799383, 0.0070326675455003596}),
		b:        mat.NewDense(6, 1, []float64{0.006888791684377615, 0.471540023381365, 0.8754190370282431, -0.7837155116587624, -1.2352437549833017, -1.129614293967665}),
		c:        mat.NewDense(1, 6, []float64{0.12022069092577742, 0.38401688236601395, 0.886972003721749, -1.995037836707671, -0.18633994243069607, 1.5190892805537877}),
		d:        mat.NewDense(1, 1, []float64{-0.3378714200453772}),
		e:        mat.NewDense(6, 6, []float64{0.18624692553571137, -0.1772782524314112, 0.05434083879231468, 0.13142998016531995, 0.09284070749991022, 0.39135596800440675, -0.19954319676077684, -0.15966542130726435, -0.13571322325539298, -0.4604681081755061, -0.41239298679455144, 0.10516431548760669, -0.3254103276590368, -0.01750571336916649, 0.5617829320625493, 0.08424916487417525, 0.3137584973941761, -0.1751759761775227, -0.11877418713261627, 0.8318948692557583, 0.24758895135589673, 0.12982604318362895, -0.03169937363504885, 0.1421119839299722, 0.08773543706421968, -0.27680431244533704, 0.6059682650344383, -0.024960088231630893, -0.4530558495241108, -0.12717049811068779, 0.07675536722236316, 0.2995886275591454, -0.01957835651840745, -0.1084301604611451, -0.5370683238812121, -0.40368478731643015}),
		lsimPeak: 8.789313932570142e+23,
		lsimRef:  map[int]float64{1: 4.7084564025075855, 10: 75.51436534035045, 50: 3.3861715512682637e+06, 100: 2.160016218693786e+12, 150: 1.3778628612971901e+18, 200: 8.789313932570142e+23},
		stepRef:  [2]float64{3.0848971377102153e+12, 1.255274342774164e+24},
		line:     1e-07,
	},
	{
		name:     "strad1m/212",
		a:        mat.NewDense(5, 5, []float64{1.9897017751681653e+08, -4.796321816369241e+08, -2.1962824882622615e+07, 6.246151035563678e+07, -6.419890427295446e+08, -1.0228140936906656e+09, -2.896770383434383e+09, -4.065877835345012e+08, 3.588981146751553e+08, 1.319355271611586e+09, -2.201470171172013e+08, -3.185242083385125e+08, -5.796822967319423e+07, 3.857597540572042e+07, 3.966263771378149e+08, -7.769214800199325e+08, 1.3482339724035053e+09, 3.493749830881594e+07, -1.7737214528459692e+08, 2.3130019781348033e+09, -5.1940902265229374e+08, 8.049318223319539e+08, 1.4015820353692379e+07, -1.0635409932004179e+08, 1.5107325421889973e+09}),
		b:        mat.NewDense(5, 1, []float64{1.3300796344910983, 0.8703690842608509, 0.13051769234879046, 0.15337522003857454, -0.6238135134856144}),
		c:        mat.NewDense(1, 5, []float64{-1.0976489418828497, 0.11452932841110788, -0.7697446470049096, 1.0425905030438118, 0.021818553439660757}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{0.5392586807535715, 0.03250490212269046, -0.20826378201632287, 0.7453040716517204, 0.2224958647832755, -0.022539180058379772, 0.0006747539315022802, -0.010481166315747786, -0.03299491324344498, -0.010335356541970313, 0.04503366872167685, -0.022491321232937973, 0.22400223616609174, 0.08516431042890897, 0.031380961174203185, 0.14568206541716308, -0.04425765127270853, 0.4513847313009758, 0.2494704470969086, 0.08700905283692367, 0.014002068694304122, 0.08688443054057687, -0.829246128911333, -0.058775287237898814, -0.03794488217541957}),
		lsimPeak: 0.41034143086757213,
		lsimRef:  map[int]float64{1: -0.13116201329004254, 10: -0.2755978249509562, 50: -0.12990288922082655, 100: -0.18849442556570944, 150: -0.08845631416577834, 200: -0.2515874688231374},
		stepRef:  [2]float64{-0.2884506966072795, -0.31230966446975067},
		line:     0.0008439,
	},
	{
		name:     "strad1m/65",
		a:        mat.NewDense(5, 5, []float64{0.26593617582750956, 0.9018993057730929, -0.8335143421980375, -0.031257243540785615, -1.3477256245038964, -0.21547484162965663, 0.6371109291653724, 0.8699566719479992, 0.16879268179957582, 1.0266743958288915, -0.22004979396862875, -0.48809294409983445, 0.4346943786381235, 0.725496355909354, 0.5846082964800763, 0.28513791859769233, 0.21869373343924497, -0.7128515387844606, 0.5668719526257358, -1.2736374186671358, -0.855325496434009, 0.15123176338971417, -0.43951739199920004, 0.11528396298498651, 0.2562694323493367}),
		b:        mat.NewDense(5, 1, []float64{0.5243559276577007, -0.2121351084156447, -1.4562045274174802, 1.642739648770382, 1.5536332399077775}),
		c:        mat.NewDense(1, 5, []float64{0.44747468091287984, -0.15580203073363905, 0.24103577203187984, 0.7562762175006755, -0.2300551500944331}),
		d:        mat.NewDense(1, 1, []float64{0}),
		e:        mat.NewDense(5, 5, []float64{0.0022962212546857644, -0.34169641253795735, 0.383513555436791, -0.31121945517978905, 0.36444522436837484, 0.21233399077787987, -0.01635733364601371, -0.04051766257290652, -0.17876090491014307, -0.5309310277532404, 0.1603791373351878, -0.015379192463624266, -0.02718970331525262, -0.13777199711949437, -0.3977441788012219, 0.03181219319099849, -0.3256109935258385, 0.3572446014330218, -0.31943188067056644, 0.270731553524308, 0.26720573354409854, -0.23980079983805785, 0.19548404734500804, -0.4234789763713605, -0.4304862836278506}),
		lsimPeak: 222.13994609497428,
		lsimRef:  map[int]float64{1: -70.33357798828918, 10: -139.24794040496295, 50: -49.40668105628401, 100: -126.22744256562854, 150: -54.76874140452465, 200: -172.94637163800013},
		stepRef:  [2]float64{-158.41086711558083, -212.7809266425377},
		line:     1e-07,
	},
}

// bandFoldCase is census row cond/2 (LU condition estimate of E below 1e4).
var bandFoldCase = bandDescriptorCase{
	name: "cond/2",
	a:    mat.NewDense(5, 5, []float64{-1.237613188669707, 0.8764159937839201, -0.4757554964772823, -0.08633025389949942, 0.09041319117985953, -0.5407749622249269, -0.9828187811122291, -0.4990550111161689, 0.3143314355056067, 0.6616831580848457, -0.3529919050031174, -0.17924824205297796, 0.5204022834769186, 0.0011104274437069295, 0.6645090551904067, -0.0842595010343376, -0.14549934193754532, 0.5157396576857662, -0.05451998974269456, 0.09883663414323798, 0.18293101495349906, -0.32610717345608525, -0.2462210281078201, -0.3858621281476718, -0.31632826912127554}),
	b:    mat.NewDense(5, 1, []float64{0.9953224357529538, 0.056036623753735526, 0.8336973251583668, 0.31848362016945647, -1.690639900240361}),
	c:    mat.NewDense(1, 5, []float64{-0.8784700651306161, 0.7223103895897087, -0.9382248089619254, -1.3522218866182638, -1.0629077247184364}),
	d:    mat.NewDense(1, 1, []float64{2.199154152029046}),
	e:    mat.NewDense(5, 5, []float64{-0.42632926982319946, 0.1234075756208579, 0.33555311845348307, -0.4041729272288126, -0.3321767958199961, 0.09934869442296992, 0.48063632774042614, -0.1836670390103626, -0.3873414816810673, 0.2580403666041908, 0.07085056349680202, -0.13562344069909418, -0.12299951119934655, 0.2764456778790783, 0.3607917034447673, 0.30907950151019314, 0.2081859031288682, 0.350054663099995, -0.1083464078784499, 0.5331385115252711, -0.0018489793027848414, -0.24264809301238358, 0.7610169557099872, -0.10057512014043038, 0.22916846820592116}),
}

func TestImpulseIODelayBandRefusedSplit(t *testing.T) {
	finite := 0
	for _, k := range bandRefusedCases {
		for _, shift := range [][3]float64{{.13, 0, 0}, {0, .07, 0}, {0, 0, .25}, {.13, .07, 0}} {
			sys := k.sys(t)
			if shift[0] > 0 {
				if err := sys.SetInputDelay([]float64{shift[0]}); err != nil {
					t.Fatal(err)
				}
			}
			if shift[1] > 0 {
				if err := sys.SetOutputDelay([]float64{shift[1]}); err != nil {
					t.Fatal(err)
				}
			}
			if shift[2] > 0 {
				if err := sys.SetDelay(mat.NewDense(1, 1, []float64{shift[2]})); err != nil {
					t.Fatal(err)
				}
			}
			sp, ok := stiffContinuousDescriptorParts(sys)
			if !ok || !ioDelayBand(sys) || sp.within(1) == nil {
				t.Fatalf("%s: missing refused split for %v", k.name, shift)
			}
			want, _, e := foldImpulse(sys, 1)
			got, err := Impulse(sys, 1)
			if e != nil {
				t.Fatalf("%s: fold failed for %v: %v", k.name, shift, e)
			}
			if !allFiniteDense(want.Y) {
				if got != nil || !errors.Is(err, ErrSchurFailed) {
					t.Errorf("%s %v: nonfinite fold, got response %t and %v", k.name, shift, got != nil, err)
				}
				continue
			}
			finite++
			if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
				t.Errorf("%s %v: want response with accuracy warning, got response %t and %v", k.name, shift, got != nil, err)
				continue
			}
			sameBandSamples(t, k.name, got, want, nil, nil)
		}
	}
	if finite == 0 {
		t.Fatal("no finite folds")
	}
}
