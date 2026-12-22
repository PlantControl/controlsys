package controlsys

import (
	"errors"
	"math"
	"strings"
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
	// initialWitnessRefs are Initial of witnesses (VD7USZ U1-A), models
	// with σn(E) moved within one rank floor (n·ulp(σ1)/2), one per build
	// whose response differs (arm64, amd64, arm64 -race).
	initialWitnessRefs [][][2]float64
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

// TestInitialLsimBandFreePartsWithinLine: on band rows whose free split
// (A, E, [E·x0, A·x0], C) is certified, Initial and Lsim from x0 take the
// pencil parts and return nil within the line (KFHDB7 R1). Before, the
// LU fold returned nil off it: strad1m/165 Initial 1.7e-7 (line 1e-7),
// strad1m/212 Initial 3.6e-4 (arm64) and 1.1e-3 (amd64) beside a bar of
// 8.4e-4 (7PXISH).
func TestInitialLsimBandFreePartsWithinLine(t *testing.T) {
	for _, k := range bandFreeCertifiedCases {
		for _, api := range []string{"Initial", "LsimX0"} {
			resp, err := k.run(t, api)
			if err != nil || resp == nil {
				t.Errorf("%s %s: err %v", k.name, api, err)
				continue
			}
			if rel, ok := k.rel(t, api, resp); !ok || !(rel <= k.line) {
				t.Errorf("%s %s: off the reference by %.3g over the line %.3g", k.name, api, rel, k.line)
			}
		}
	}
}

// foldResponse is api of the LU fold of k (timeResponseForm, x0 scaled
// with it), the response a refused split or an uncertified fold returns.
func (k pencilRouteCase) foldResponse(t *testing.T, api string) (*TimeResponse, error) {
	t.Helper()
	sys := k.sys(t)
	x0 := mat.NewVecDense(len(k.x0), append([]float64(nil), k.x0...))
	fold, fx0, _, err := sys.timeResponseForm(x0)
	if err != nil {
		t.Fatal(err)
	}
	tt, u := k.lsimInput()
	switch api {
	case "Step":
		return Step(fold, k.tFinal)
	case "Impulse":
		return Impulse(fold, k.tFinal)
	case "Initial":
		return Initial(fold, fx0, k.tFinal)
	case "Lsim":
		return Lsim(fold, u, tt, nil)
	}
	return Lsim(fold, u, tt, fx0)
}

// stiffFoldReference reports err of a public time response of an
// explicit LU fold usable as the reference: nil, or ErrAccuracyUnverified
// from the stiff-A verdict, which flags the fold's mixed Schur form
// (YPXWFD) and leaves its samples as before.
func stiffFoldReference(err error) bool {
	return err == nil || errors.Is(err, ErrAccuracyUnverified) && strings.Contains(err.Error(), ": stiff A: ")
}

// checkRefusedFold checks api on k, whose split for api is refused below
// an LU condition estimate of 1e6: the LU fold's samples bit for bit with
// an error wrapping ErrAccuracyUnverified, or ErrSchurFailed and no
// response where a fold sample is not finite (KFHDB7 R2).
func checkRefusedFold(t *testing.T, k pencilRouteCase, api string) {
	t.Helper()
	resp, err := k.run(t, api)
	want, werr := k.foldResponse(t, api)
	if !stiffFoldReference(werr) || want == nil || !allFiniteDense(want.Y) {
		if resp != nil || !errors.Is(err, ErrSchurFailed) {
			t.Errorf("%s %s: response %t, err %v; want ErrSchurFailed (fold: %v)", k.name, api, resp != nil, err, werr)
		}
		return
	}
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("%s %s: response %t, err %v; want the fold's response, unverified", k.name, api, resp != nil, err)
		return
	}
	sameBandSamples(t, k.name+" "+api, resp, want, nil, nil)
}

// TestInitialImpulseLsimBandRefusedSplitNotNil: on band rows whose splits
// are refused beside a stiff pair (7PXISH: Initial was 2.7 and 2e34 off
// with nil), Initial, Impulse and Lsim from x0 return the LU fold's
// response unverified, or ErrSchurFailed when it is not finite (KFHDB7
// R2; XMN5DH for Impulse, which returned ErrSchurFailed at every cond).
func TestInitialImpulseLsimBandRefusedSplitNotNil(t *testing.T) {
	for _, k := range bandFreeRefusedCases {
		for _, api := range []string{"Initial", "Impulse", "LsimX0"} {
			checkRefusedFold(t, k, api)
		}
	}
}

func TestLsimInitialStateEitherSplitRefused(t *testing.T) {
	certified := newPencilRoute(stiffDescriptorParts(bandForcedMarginCase.sys(t)))
	refused := newPencilRoute(stiffDescriptorParts(bandRefusedCases[0].sys(t)))
	if !certified.keep || certified.err != nil || !errors.Is(refused.fold.refused, ErrSchurFailed) {
		t.Fatalf("expected a certified split and a refused split")
	}
	for _, r := range []pencilRoute{lsimRoute(certified, refused), lsimRoute(refused, certified)} {
		if r.keep || !errors.Is(r.fold.refused, ErrSchurFailed) {
			t.Errorf("mixed split verdict: %+v", r)
		}
	}
}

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

// TestTimeResponseSplitCertifiedForOwnColumns: the split certifies the
// columns of the response returned, B for Step and Impulse, [E·x0, A·x0]
// for Initial, so one API can certify where another refuses (26E55S);
// which one refuses depends on the arch. Every nil response is within the
// line of the stored model or of a witness within one rank floor (stfr/685
// Initial: 0.41 off the stored model, 2.1e-11 off a witness at 0.25 floors
// on arm64, 3e-11 at 0.042 floors on amd64, 2.1e-11 at 0.25 floors on
// arm64 -race), and an error is ErrSchurFailed or ErrOverflow.
func TestTimeResponseSplitCertifiedForOwnColumns(t *testing.T) {
	for _, k := range oneSidedSplitCases {
		for _, api := range []string{"Step", "Impulse", "Initial"} {
			resp, err := k.run(t, api)
			if err != nil {
				if !errors.Is(err, ErrSchurFailed) && !errors.Is(err, ErrOverflow) {
					t.Errorf("%s %s: err %v", k.name, api, err)
				}
				continue
			}
			rel, ok := k.rel(t, api, resp)
			witnessed := false
			for _, wr := range k.initialWitnessRefs {
				if ok && !(rel <= k.line) && api == "Initial" {
					w := k
					w.initialRef = wr
					if wrel, _ := w.rel(t, api, resp); wrel <= k.line {
						witnessed = true
					}
				}
			}
			if witnessed {
				continue
			}
			if ok && !(rel <= k.line) {
				t.Errorf("%s %s: nil off the reference by %.3g over the line %.3g, no witness", k.name, api, rel, k.line)
			}
		}
	}
}

// TestTimeResponseEquilibratedExitFoldUnverified: integ rows (an exact
// integrator, E unit upper triangular with one entry 1e-8.. 1e-12) leave
// the split because equilibration cures cond(E); from an LU condition
// estimate of 1e6 the LU fold is not certified and every API returns its
// response with ErrAccuracyUnverified (KFHDB7 R3; ZQKYZF time side: Step
// was 3.2e-6 and integ/21 2.3e-3 off with nil).
func TestTimeResponseEquilibratedExitFoldUnverified(t *testing.T) {
	for _, k := range integFoldCases {
		sp, ok := stiffDescriptorParts(k.sys(t))
		if ok || !sp.foldUncertified {
			t.Fatalf("%s: parts ok %t, fold uncertified %t; want the uncertified fold", k.name, ok, sp.foldUncertified)
		}
		for _, api := range timeResponseAPIs {
			if resp, err := k.run(t, api); resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
				t.Errorf("%s %s: response %t, err %v; want a response, unverified", k.name, api, resp != nil, err)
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

// TestTimeResponseBandEquilibratedExitFoldUnverified: cond/32 (LU
// condition estimate in [1e4, 1e6), equilibrated under 1e4) takes the LU
// fold, sample for sample, within the line here; the split does not apply,
// so no certificate covers it and every API returns it with an error
// wrapping ErrAccuracyUnverified (T35VTE, C6 of FW6QOL; nil before).
func TestTimeResponseBandEquilibratedExitFoldUnverified(t *testing.T) {
	k := bandEquilibratedCase
	sys := k.sys(t)
	if sp, ok := stiffDescriptorParts(sys); ok || !sp.foldUncertified {
		t.Fatalf("%s: parts ok %t, fold uncertified %t; want the uncertified fold", k.name, ok, sp.foldUncertified)
	}
	if sp, ok := stiffExplicitSplit(sys); ok || sp.eCond < illConditionedECond || sp.eCond >= foldAccurateECond {
		t.Fatalf("%s: split ok %t, eCond %.3g; want the band's equilibrated exit", k.name, ok, sp.eCond)
	}
	x0 := mat.NewVecDense(len(k.x0), append([]float64(nil), k.x0...))
	fold, fx0, _, err := sys.timeResponseForm(x0)
	if err != nil {
		t.Fatal(err)
	}
	tt, u := bandLsimInput()
	for _, api := range timeResponseAPIs {
		resp, err := k.run(t, api)
		if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("%s %s: response %t, err %v; want a response, unverified", k.name, api, resp != nil, err)
		}
		var want *TimeResponse
		switch api {
		case "Step":
			want, err = Step(fold, k.tFinal)
		case "Impulse":
			want, err = Impulse(fold, k.tFinal)
		case "Initial":
			want, err = Initial(fold, fx0, k.tFinal)
		case "Lsim":
			want, err = Lsim(fold, u, tt, nil)
		default:
			want, err = Lsim(fold, u, tt, fx0)
		}
		sameBandSamples(t, k.name+" "+api, resp, want, nil, err)
		if rel, ok := k.rel(t, api, resp); ok && !(rel <= k.line) {
			t.Errorf("%s %s: off the reference by %.3g over the line %.3g", k.name, api, rel, k.line)
		}
	}
}

// TestTimeResponseDiagonalEFoldUnverified: a diagonal E at LU condition
// estimate 1e12 and 1e14 (the singular-perturbation form E = diag(I, εI))
// equilibrates to a well-conditioned E, so the split does not apply; the
// LU fold is exact to one rounding, but the explicit route holds the slow
// mode only to cond(E)·ε. Every API returns the fold's response with
// ErrAccuracyUnverified (KFHDB7 R3, stop-4 ruling). Base Step was 1.3e-4
// (dense A) and 1.1e-3 (lower triangular A) off with nil.
func TestTimeResponseDiagonalEFoldUnverified(t *testing.T) {
	for _, c := range []struct {
		name string
		a, e []float64
	}{
		{"dense A", []float64{-0.5, 1, 0.3, -1}, []float64{1, 0, 0, 1e-12}},
		{"lower triangular A", []float64{-1, 0, 1, -0.5}, []float64{1e-14, 0, 0, 1}},
	} {
		k := pencilRouteCase{
			name: c.name,
			a:    mat.NewDense(2, 2, c.a),
			b:    mat.NewDense(2, 1, []float64{1, 1}),
			c:    mat.NewDense(1, 2, []float64{1, 1}),
			d:    mat.NewDense(1, 1, nil),
			e:    mat.NewDense(2, 2, c.e),
			x0:   []float64{1, 1.25},
		}
		for _, api := range timeResponseAPIs {
			if resp, err := k.run(t, api); resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
				t.Errorf("%s %s: response %t, err %v; want a response, unverified", k.name, api, resp != nil, err)
			}
		}
	}
}

// bandFreeCertifiedCases: strad1m/165 and /212, band rows (LU cond(E) in
// [1e4, 1e6)) whose free split is certified.
var bandFreeCertifiedCases = []pencilRouteCase{
	{
		name:       "strad1m/165",
		a:          mat.NewDense(5, 5, []float64{-56228.029105203634, -53619.51704762231, 148063.29831291453, 273512.89151038625, 46574.53245172024, -217552.64205387948, -176934.35662387015, 470185.5626687241, -134887.19240306632, 201514.854146998, 7274.144617049393, -1911.0573447086576, 10608.302201163951, 310396.48273893824, -12199.748913699093, 7145.329989289713, 14950.820223253122, -46187.07367963818, -352757.428936843, -237.77800014730667, 49439.04778135766, 46313.44398281417, -127392.32334122744, -208002.17771884135, -41529.882061009615}),
		b:          mat.NewDense(5, 1, []float64{-0.4017275549203921, 0.12810079453820683, 0.25383572055862386, -1.0998896234518751, 1.2280567298934546}),
		c:          mat.NewDense(1, 5, []float64{1.2061158560507792, 0.21159819930744372, -0.16221191814653638, -1.6568401890481284, -0.1465068292906278}),
		d:          mat.NewDense(1, 1, []float64{0}),
		e:          mat.NewDense(5, 5, []float64{0.7290856212027214, 0.010212274820264992, 0.3833385167691551, -0.03494541812617725, -0.12177627806952783, -0.18431502584613912, 0.08697478389040436, -0.0005726430473140158, 0.00011968291896141846, -0.1214254820941163, -0.5252888871926926, 0.30263010109858524, 0.05761031257432649, -0.005100839933198738, -0.4391855050595536, 0.12833000672405467, 0.037979813195998045, 0.10645257030800764, -0.00962636479475253, -0.08295169889807791, 0.07673029024357189, 0.34421914861077385, 0.4098871708526452, -0.03709240681646584, -0.5960980284997767}),
		x0:         []float64{-0.41352742933128817, -0.5969903259330167, -1.6692654158145253, 0.6476048322165361, -0.36965144185909404},
		line:       1e-07,
		tFinal:     2,
		lsimX0Peak: 1.3731305743534676,
		lsimX0Ref:  map[int]float64{1: -1.0471357739574645, 10: -0.9163084506504874, 50: -0.8559951249074031, 100: -0.4718493909007841, 150: -0.5801199088174039, 200: -0.29226004465404937},
		initialRef: [][2]float64{{0, -1.3731305743534676}, {0.5, -0.623454674475435}, {1, -0.36373913316897266}, {1.5000000000000002, -0.2164917655161966}, {2, -0.13012643910366511}},
		impulseRef: [][2]float64{{0, 17148.213482664134}, {0.5, -0.4395909111113902}, {1, -0.2974468806393848}, {1.5000000000000002, -0.1892411647286873}, {2, -0.11731055252982352}},
		stepRef:    [][2]float64{{0.5, -0.14565047350062973}, {1, -0.32902430297297763}, {1.5000000000000002, -0.4490425540702494}, {2, -0.5243575142627668}},
	},
	{
		name:       "strad1m/212",
		a:          mat.NewDense(5, 5, []float64{1.9897017751681653e+08, -4.796321816369241e+08, -2.1962824882622615e+07, 6.246151035563678e+07, -6.419890427295446e+08, -1.0228140936906656e+09, -2.896770383434383e+09, -4.065877835345012e+08, 3.588981146751553e+08, 1.319355271611586e+09, -2.201470171172013e+08, -3.185242083385125e+08, -5.796822967319423e+07, 3.857597540572042e+07, 3.966263771378149e+08, -7.769214800199325e+08, 1.3482339724035053e+09, 3.493749830881594e+07, -1.7737214528459692e+08, 2.3130019781348033e+09, -5.1940902265229374e+08, 8.049318223319539e+08, 1.4015820353692379e+07, -1.0635409932004179e+08, 1.5107325421889973e+09}),
		b:          mat.NewDense(5, 1, []float64{1.3300796344910983, 0.8703690842608509, 0.13051769234879046, 0.15337522003857454, -0.6238135134856144}),
		c:          mat.NewDense(1, 5, []float64{-1.0976489418828497, 0.11452932841110788, -0.7697446470049096, 1.0425905030438118, 0.021818553439660757}),
		d:          mat.NewDense(1, 1, []float64{0}),
		e:          mat.NewDense(5, 5, []float64{0.5392586807535715, 0.03250490212269046, -0.20826378201632287, 0.7453040716517204, 0.2224958647832755, -0.022539180058379772, 0.0006747539315022802, -0.010481166315747786, -0.03299491324344498, -0.010335356541970313, 0.04503366872167685, -0.022491321232937973, 0.22400223616609174, 0.08516431042890897, 0.031380961174203185, 0.14568206541716308, -0.04425765127270853, 0.4513847313009758, 0.2494704470969086, 0.08700905283692367, 0.014002068694304122, 0.08688443054057687, -0.829246128911333, -0.058775287237898814, -0.03794488217541957}),
		x0:         []float64{0.8781296190384592, 2.0612538693723748, -0.3706219317719459, 0.12317566857151974, -0.3678727253671049},
		line:       0.0008439,
		tFinal:     2,
		lsimX0Peak: 0.41101249216584496,
		lsimX0Ref:  map[int]float64{1: 0.41101249216584496, 10: 0.1563972275353157, 50: 0.0267677820870713, 100: -0.14520445382839264, 150: -0.0770221148694661, 200: -0.24889899253488618},
		initialRef: [][2]float64{{0, -0.32212444624414205}, {0.5, 0.15667067130789786}, {1, 0.043289971737316794}, {1.5000000000000002, 0.011434199296312229}, {2, 0.002688476288251198}},
		impulseRef: [][2]float64{{0, -18524.817094838327}, {0.5, -0.03389376316390038}, {1, -0.033054789469430725}, {1.5000000000000002, -0.023629246095243982}, {2, -0.01535769344227116}},
		stepRef:    [][2]float64{{0.5, -0.2708942988878295}, {1, -0.2884506966072795}, {1.5000000000000002, -0.3026658621206022}, {2, -0.31230966446975067}},
	},
}

// bandFreeRefusedCases: strad1m/69 and /47, band rows whose forced and
// free splits are refused.
var bandFreeRefusedCases = []pencilRouteCase{
	{
		name:       "strad1m/69",
		a:          mat.NewDense(5, 5, []float64{1.4481550659433225e+14, -3.72487469179656e+14, -2.26028438988844e+13, -1.3187592353156752e+14, -1.865740185587669e+13, 6.416619869360725e+14, -2.0688190301426835e+15, 3.4458423774749805e+13, -9.871850124204205e+14, 2.6133314877617678e+14, 6.708468317364186e+14, -5.413593615795331e+13, -6.424722539420539e+14, 9.985158260749969e+14, -1.4607238471979648e+15, 8.936081284186731e+13, -5.802051318705756e+14, 9.877912635068223e+13, -4.1874310883985256e+14, 2.765668661504949e+14, 7.946555671564335e+14, -7.474682656385574e+14, -5.411798658971673e+14, 5.24789978054537e+14, -1.1684319698792062e+15}),
		b:          mat.NewDense(5, 1, []float64{-1.282780633046293, 1.1209936092136428, 0.7408367602325473, 1.3127537121670978, -0.22584811723458334}),
		c:          mat.NewDense(1, 5, []float64{-0.1116589904093155, -0.2660869193694629, -1.0157462346917263, -1.6079973063359485, -0.25881056360791255}),
		d:          mat.NewDense(1, 1, []float64{0}),
		e:          mat.NewDense(5, 5, []float64{0.7929317676425517, 0.39154263708386505, -0.21688174370600105, -0.23792328186492398, 0.28240145936450656, -0.14215952242315924, -0.0015392564199475157, 0.12170175613716108, -0.14183335957106333, -0.21573327400108672, -0.0481040104118354, -0.05793095243452318, -0.028121072198815985, 0.10639923454884542, 0.06525211867193609, -0.01374326910345624, -0.24902609002870577, -0.2888649322258807, 0.6560429844527532, 0.5784054015759849, 0.012375511956452923, 0.006889970101301717, -0.002486553765735029, -0.005728392383463584, 0.0026823358906858017}),
		x0:         []float64{-0.9708166273038102, 0.22727968706045332, 0.5350178100805737, -0.5421890499551738, 1.800187080846463},
		line:       141,
		tFinal:     2,
		lsimX0Peak: 2.276474283429779,
		lsimX0Ref:  map[int]float64{1: -1.008126434816187, 10: -1.6182956805645023, 50: -1.2520162444806102, 100: -0.9628599440852122, 150: -0.9819017380266191, 200: -1.2387171243526338},
		initialRef: [][2]float64{{0, -0.08958697451099673}, {0.5, -0.13423474283085077}, {1, -0.03543063100470862}, {1.5000000000000002, -0.00801189991919716}, {2, -0.0009317589207251734}},
		impulseRef: [][2]float64{{0, -184721.33424245764}, {0.5, -0.7260173506037608}, {1, -0.33940043611191323}, {1.5000000000000002, -0.17379948913569912}, {2, -0.09461145326226679}},
		stepRef:    [][2]float64{{0.5, -1.6386015045705487}, {1, -1.8906191243395218}, {1.5000000000000002, -2.013556634956164}, {2, -2.0784101663723575}},
	},
	{
		name:       "strad1m/47",
		a:          mat.NewDense(5, 5, []float64{-8.120874984673038e+11, -4.3261718192713635e+11, -7.91028810314267e+11, 8.626615644102213e+11, 9.165887415584082e+10, 7.634430669557843e+10, 5.089198803842314e+10, 4.3397603451496635e+10, -1.1250080986236093e+11, 4.756994070493247e+10, -1.0265510933561791e+12, -5.229939115772311e+11, -1.0722547749019375e+12, 1.0171413947887601e+12, 2.4708990921303815e+11, 8.984787525648634e+10, 5.4264326721140625e+11, -1.41143695060528e+12, -1.6154573182809343e+12, 2.7095775730357085e+12, 1.3923362933183132e+12, 7.103069397387688e+11, 1.4514244105528462e+12, -1.382515345973208e+12, -3.298706488196044e+11}),
		b:          mat.NewDense(5, 1, []float64{-2.0700546119914667, -0.601917006172052, 1.3055013157273838, -0.9574234974066497, -1.4276384385580916}),
		c:          mat.NewDense(1, 5, []float64{-0.3453373581722362, 1.0952164893181042, -0.7702041743194266, -0.08153943250542081, 0.14603880101106523}),
		d:          mat.NewDense(1, 1, []float64{0}),
		e:          mat.NewDense(5, 5, []float64{-0.0309045851839889, 0.4581482344918461, -0.5207059037311265, -0.22419721813897384, -0.4956312645469523, -0.6515072770868607, 0.3873146135103989, 0.2441822863942582, -0.1906567606743607, -0.042439530375183006, 0.36840938221485775, -0.22285453025520424, -0.1333674695907627, 0.10967868627889665, 0.028332135087623226, 0.013997712582386477, 0.007893351555954426, -0.02486028857003842, -0.0038069743494793524, -0.017361470409092892, 0.2883619020924806, 0.08113351699020255, -0.41387494094820043, -0.039141051559020715, -0.2647352542817752}),
		x0:         []float64{-0.5614416979851734, -0.7630499817229021, 1.1055374381824603, -0.952148999032663, -1.602270403588636},
		line:       0.6311,
		tFinal:     2,
		lsimX0Peak: 1.649663638755274,
		lsimX0Ref:  map[int]float64{1: 0.5165304579852101, 10: 0.39921815669695115, 50: -0.6585835160376153, 100: -0.025884475271621358, 150: -0.7844850177912324, 200: -0.010058881770425292},
		initialRef: [][2]float64{{0, -1.649663638755274}, {0.5, 0.030926517892783292}, {1, -0.04090149057319373}, {1.5000000000000002, -0.041901660580018985}, {2, -0.030312642818373366}},
		impulseRef: [][2]float64{{0, 63976.651080779324}, {0.5, -0.739000826978313}, {1, -0.192019045018527}, {1.5000000000000002, -0.04306044020936452}, {2, -0.005086386685095579}},
		stepRef:    [][2]float64{{0.5, -0.4594585793941424}, {1, -0.6637126469103338}, {1.5000000000000002, -0.7144777486637421}, {2, -0.7243186257456696}},
	},
}

// oneSidedSplitCases: strad1h/4, stfr/685 (Initial certified, Step and
// Impulse refused) and cond/567 (the reverse), at LU cond(E) 1e6 or more,
// verdicts as on arm64.
var oneSidedSplitCases = []pencilRouteCase{
	{
		name:       "strad1h/4",
		a:          mat.NewDense(5, 5, []float64{-0.7348730437669474, 0.6307037925966379, 0.5490383913923849, -0.6918896496579714, 0.5032759563677064, -0.6374978554883072, -0.4313836120098773, -0.7308769509587808, 0.5738222651479951, 0.08620046043576328, -0.315131617176487, -0.25868373308806797, 1.0926866439911422, -0.1899023894313949, 0.5096228787737086, -0.28128010770089484, 0.3605202938943549, 0.6312554193962857, -0.5083640842917039, 0.2709928865133495, -0.9675634582244962, 0.18894968471810444, 1.3142387042392492, -0.7809897126518492, -0.8021308661506997}),
		b:          mat.NewDense(5, 1, []float64{2.1012916646072712, -0.21458453287896823, 1.4799341197455362, 0.6665845247446375, 1.4031289435110794}),
		c:          mat.NewDense(1, 5, []float64{-1.1106090126071233, -0.7878061711430203, 0.3630374362748621, 0.17286096578032203, 0.5628664931298792}),
		d:          mat.NewDense(1, 1, []float64{0}),
		e:          mat.NewDense(5, 5, []float64{0.23269551269854957, -0.016341189189599772, -0.3827516350932855, -0.035730864103083536, -0.18502698427524983, 0.15120319874657676, 0.2435513228365598, 0.20290222538698074, -0.3641523575505566, -0.42836904304822265, 0.3920014632487413, 0.0991933850322522, -0.41962420478188983, -0.23017967052958063, -0.4653309005072735, 0.1380151682772108, -0.05547453276505586, -0.3083551462401216, 0.04021481343081024, -0.05424453387952072, 0.07383593129110615, -0.2645724469041123, -0.582322092226329, 0.33658584787261236, 0.25574844442478356}),
		x0:         []float64{-0.703684269479401, 1.3446440240154016, -1.3822446072965162, -0.5025049365115848, -0.8420056463564709},
		line:       1e-07,
		tFinal:     2,
		lsimX0Peak: 6294.96191779017,
		lsimX0Ref:  map[int]float64{1: -2395.248590012897, 10: -4777.765325427609, 50: -630.4665042694555, 100: -2502.7442442992165, 150: 672.6018659681771, 200: -3256.318167495477},
		initialRef: [][2]float64{{0, -1.3404075609289114}, {0.5, -0.8548667839985375}, {1, -0.5034272543984101}, {1.5000000000000002, -0.30102481580265417}, {2, -0.18134329458282744}},
	},
	{
		name: "stfr/685",
		initialWitnessRefs: [][][2]float64{
			{{0, -1.0128182741586342}, {3.071418641101341e-12, -354.90281554189335}, {6.142837282202682e-12, -2528.9709302901083}, {9.214255923304023e-12, -15885.019998994158}, {1.2285674564405364e-11, -97935.82858261256}},
			{{0, -1.0128182741586342}, {3.0496355301715443e-12, -320.7549098845875}, {6.186403504062276e-12, -2237.6069396111757}, {9.23603903423382e-12, -12950.908487357276}, {1.2285674564405364e-11, -73449.43282276433}},
			{{0, -1.0128182741586342}, {3.093515178087682e-12, -360.46980321714204}, {6.187030356175364e-12, -2597.82119501912}, {9.280545534263045e-12, -16523.66339866102}, {1.2285674564405364e-11, -97945.180543182}},
		},
		a:          mat.NewDense(3, 3, []float64{-0.7046040946665375, 0.1926194150525654, -0.7785534719566989, 0.1467595533758156, -0.20142851082095659, -1.3902446166251763, 0.22995401870812643, -0.42065946052552594, -0.07150972042163484}),
		b:          mat.NewDense(3, 1, []float64{-0.50378508845537, 0.7695747459766982, -1.3680492651392355}),
		c:          mat.NewDense(1, 3, []float64{0.344479285565781, -0.7800016170789725, -0.4305451991675155}),
		d:          mat.NewDense(1, 1, []float64{-0.97730576268299}),
		e:          mat.NewDense(3, 3, []float64{-0.020416571981571846, -0.6148910236474081, -0.04824132669625801, 0.665427067803534, -0.25381923620667524, 0.6818847038804327, 0.16447262455039136, 0.4635631476932171, 0.1916316252901186}),
		x0:         []float64{-1.0039599952717637, 0.7812854179698292, 0.1337164203559147},
		line:       1e-07,
		tFinal:     1.2285674564405364e-11,
		initialRef: [][2]float64{{0, -1.0128182741586342}, {3.071418641101341e-12, -320.2922786938561}, {6.142837282202682e-12, -2121.131846573659}, {9.214255923304023e-12, -12278.450283578262}, {1.2285674564405364e-11, -69569.01612547068}},
	},
	{
		name:       "cond/567",
		a:          mat.NewDense(5, 5, []float64{0.2685634903433554, 0.06970633855971631, 0.050846400344342346, -0.4276807807734624, -0.3407692306968503, -0.35945132688124537, 0.28344480327728266, 0.9676039507769283, 0.27268109797134366, 0.061140318717493924, 0.6965643604711084, -0.7735389541592286, -0.1542114113330636, -0.3586864838747752, 0.5537641070553878, -1.4006909381743846, -0.515288592950583, 0.1205365889058399, 0.026980000946650318, -0.6038869368094701, -0.13098641522589066, -1.0733269115609587, 0.6309137478231324, 0.6155452052970415, 0.16488059484156656}),
		b:          mat.NewDense(5, 1, []float64{0.41795954921141987, 0.013711243234422577, -0.3319702663359072, -0.5110118014703937, -0.4581762134477054}),
		c:          mat.NewDense(1, 5, []float64{-0.7799730614697336, 0.31264918347865345, 0.775832173915499, -0.6934023164645744, 0.6586136289923721}),
		d:          mat.NewDense(1, 1, []float64{0.48073116662119375}),
		e:          mat.NewDense(5, 5, []float64{-0.16991613335571787, -0.5013050867237002, 0.44801894627583305, 0.10025156169997076, -0.11059755282973666, 0.6936513979739132, 0.0739043618297132, 0.5601613054278132, -0.1572685531744467, -0.12616298242428337, -0.2116713512975832, 0.22967786547523616, 0.1232725102237073, -0.33019490045221184, 0.08748084152935132, 0.08314363891696502, -0.4124201887510487, 0.2516062913417862, -0.04992289294633919, 0.33147261212347423, 0.09817237561995097, -0.22372851078320197, -0.366102036591351, 0.22885633536290828, 0.27736660888748754}),
		x0:         []float64{-0.5584629641065799, 1.7810530613370767, -0.5491046621075895, -0.21157330559638643, -0.7939547813791121},
		line:       1e-07,
		tFinal:     0.00010959625797530827,
		impulseRef: [][2]float64{{0, 458966.1953542818}, {2.7399064493827067e-05, 2.65017756610886e+06}, {5.4798128987654135e-05, 1.5259790093559666e+07}, {8.21971934814812e-05, 8.782316230355914e+07}, {0.00010959625797530827, 5.053966013249726e+08}},
		stepRef:    [][2]float64{{2.7399064493827067e-05, 34.735701674693644}, {5.4798128987654135e-05, 232.10714204317244}, {8.21971934814812e-05, 1368.1507537720215}, {0.00010959625797530827, 7905.881469942303}},
	},
}

// integFoldCases: integ/4 and integ/21 (two outputs), LU cond(E) 1e6 or
// more on the equilibrated exit.
var integFoldCases = []pencilRouteCase{
	{
		name:       "integ/4",
		a:          mat.NewDense(3, 3, []float64{0, -0.2693115157904615, 0.6770888881644448, 0, -0.32022559426847064, -0.8783508348390243, 0, 0.6050600043739578, -1.3941047819816061}),
		b:          mat.NewDense(3, 1, []float64{-0.3273038111880865, -0.3364203348665278, -0.0054695370777950725}),
		c:          mat.NewDense(1, 3, []float64{-1.6305119692869017, 0.6748041724725533, 1.8433376161261295}),
		d:          mat.NewDense(1, 1, []float64{0.9136436452342516}),
		e:          mat.NewDense(3, 3, []float64{1, -0.32170917106641594, -0.4360416920628767, 0, 1, 0.47329771149197064, 0, 0, 4.9078771564067205e-12}),
		x0:         []float64{1.5258322352420215, 0.70867408374176, -0.22360788438704382},
		line:       1e-07,
		tFinal:     0,
		lsimX0Peak: 2.318394600577339,
		lsimX0Ref:  map[int]float64{1: -1.4400213832598086, 10: -0.9395854881624514, 50: -1.4721380649667162, 100: -1.242361837921761, 150: -1.5506539158252874, 200: -0.8962096931077349},
		initialRef: [][2]float64{{0, -2.4218563186068205}, {0.5, -2.043907362058585}, {1, -2.1109659985026537}, {1.5000000000000002, -2.16109569803044}, {2, -2.1985701667641155}},
		impulseRef: [][2]float64{{0, -1.1827019558200338e+09}, {0.5, 0.40981352430168766}, {1, 0.44697300956374203}, {1.5000000000000002, 0.4747515915566474}, {2, 0.49551747709286453}},
		stepRef:    [][2]float64{{0.5, 1.1032709810598784}, {1, 1.3179174673919691}, {1.5000000000000002, 1.5486849052882}, {2, 1.7915035643375234}},
	},
	{
		name:       "integ/21",
		a:          mat.NewDense(4, 4, []float64{0, 1.164491213990464, 0.12784866484291668, -0.1620651774044144, 0, -0.010076441761742272, -0.2719847363852027, -0.31668240393211244, 0, -0.07053660520148192, -0.9504561993961865, 0.3019053013194792, 0, 0, 0, -1.6468097616664834}),
		b:          mat.NewDense(4, 1, []float64{1.4412868243506125, -1.6998309683724335, -0.3661301867342177, 0.10354846183600053}),
		c:          mat.NewDense(2, 4, []float64{-0.2848780373934857, 1.60807902808005, -1.3159240166791677, -0.8575392237103601, 0, 0, 0, -0.07902091514764498}),
		d:          mat.NewDense(2, 1, []float64{0.5932363760682573, -0.05469959706019628}),
		e:          mat.NewDense(4, 4, []float64{1, -0.40747784513878776, -0.17208086598798136, -0.17036608240250342, 0, 1, 0.0043603351620436215, -0.2593694796993075, 0, 0, 1, 0.17167215206421876, 0, 0, 0, 1.097657423609837e-11}),
		x0:         []float64{-0.7081415119204251, -0.08943979055868523, -0.7645720055689409, 0.20655304128786206},
		line:       1e-07,
		tFinal:     0,
		lsimX0Peak: 2.1282190035139403,
		lsimX0Ref:  map[int]float64{1: 1.2532775204741164, 10: 1.329655875180877, 50: -0.4395224736390913, 100: -0.19002786058899582, 150: -1.8514654538890243, 200: -1.2102224927756036},
		initialRef: [][2]float64{{0, 0.8868990425671731}, {0.5, 0.7089415115203807}, {1, 0.5597042948002012}, {1.5000000000000002, 0.4642022051014581}, {2, 0.4017645706846099}},
		impulseRef: [][2]float64{{0, -2.675875389422866e+09}, {0.5, -2.4039526829476783}, {1, -2.2410278376777577}, {1.5000000000000002, -2.043116135441804}, {2, -1.823179990426721}},
		stepRef:    [][2]float64{{0.5, -0.656217816353134}, {1, -1.819282126401929}, {1.5000000000000002, -2.8914582499301753}, {2, -3.8587544495269563}},
	},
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

// bandEquilibratedCase: cond/32, band row on the equilibrated exit.
var bandEquilibratedCase = pencilRouteCase{
	name:       "cond/32",
	a:          mat.NewDense(3, 3, []float64{0.3441767198470369, -0.16855901726689027, -0.28788912125398836, 0.18932336407304218, 0.0771909826108208, -0.40134149856782264, 0.6714699765090311, 0.7268098536476076, -0.15572626607228252}),
	b:          mat.NewDense(3, 1, []float64{-0.841937651122284, -0.5157883540473679, 0.39307348828246447}),
	c:          mat.NewDense(1, 3, []float64{-1.1659285224758753, 2.13591793199381, 0.6593522531349515}),
	d:          mat.NewDense(1, 1, []float64{0.803336477519177}),
	e:          mat.NewDense(3, 3, []float64{0.4167833142085571, -0.03550374993877333, 0.10345938062962165, 0.48297384939081056, 0.7955706780911191, 0.18365000909625806, 0.2388396776219327, -0.4382343577078455, 0.027635813118978315}),
	x0:         []float64{-1.4996443300310145, -0.13263600975492285, 0.9614693538074781},
	line:       1e-07,
	tFinal:     2,
	lsimX0Peak: 29.546907255634324,
	lsimX0Ref:  map[int]float64{1: 1.949374434842593, 10: 5.171444893112319, 50: 4.436463401210738, 100: 10.061887333791105, 150: 14.866436833310292, 200: 29.546907255634324},
	initialRef: [][2]float64{{0, 2.0991254510419055}, {0.49997489833827, 0.3598311769861483}, {1, 1.2964487913102305}, {1.50002510166173, 2.4024867903965625}, {2, 4.022777715203461}},
	impulseRef: [][2]float64{{0, 4565.516464924082}, {0.49997489833827, 6.361905904757435}, {1, 13.471016226232926}, {1.50002510166173, 23.175774788476296}, {2, 38.148576358293646}},
	stepRef:    [][2]float64{{0.49997489833827, 6.863294131152924}, {1, 11.7638022810185}, {1.50002510166173, 20.766718841897372}, {2, 35.81142423621562}},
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
