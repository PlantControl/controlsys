package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Descriptor models whose closed-loop eigenvalues are hard to compute.

type frozenDescriptor struct {
	A, B, C, D, E *mat.Dense
	dt            float64
}

func (f *frozenDescriptor) system(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(f.A, f.B, f.C, f.D, f.E, f.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// assertEigCertifiedOrUnverified checks the descriptor Eig contract on
// the pencil (A − BK, E), and with certified that the error is nil.
func assertEigCertifiedOrUnverified(t *testing.T, name string, res *RiccatiResult, err error, certified bool, A, B, K, E func(*RiccatiResult) *mat.Dense) {
	t.Helper()
	switch {
	case err == nil:
		assertClosedLoopEigExact(t, name, A(res), B(res), K(res), E(res), res.Eig)
	case errors.Is(err, ErrAccuracyUnverified) && res != nil && !certified:
	case errors.Is(err, ErrNotConverged) && res == nil && !certified:
	default:
		t.Fatalf("%s: %v", name, err)
	}
}

func fixed(M *mat.Dense) func(*RiccatiResult) *mat.Dense {
	return func(*RiccatiResult) *mat.Dense { return M }
}

func gain(r *RiccatiResult) *mat.Dense { return r.K }

// Lqr and Dlqr with κ(E) up to 1e15: any returned eigenvalues are right or
// flagged.
func TestLqrDescriptorClosedLoopEigNearSingularE(t *testing.T) {
	for _, c := range []struct {
		name string
		f    *frozenDescriptor
	}{
		{"z5a/561", z5a561Model},
		{"z5a/689", z5a689Model},
	} {
		sys := c.f.system(t)
		n, m, _ := sys.Dims()
		solve := Lqr
		if !sys.IsContinuous() {
			solve = Dlqr
		}
		res, err := solve(sys.A, sys.B, eyeDense(n), eyeDense(m), &RiccatiOpts{E: sys.E})
		assertEigCertifiedOrUnverified(t, c.name, res, err, false, fixed(sys.A), fixed(sys.B), gain, fixed(sys.E))
	}
}

// Kalman Eig on the primal pencil (A − LC, E). zw46 mid seed 1879, cross
// (dt 1, E[3][3] = 5.7e-9, oracle 9.40262e-8, 0.269426±0.256244i,
// 0.646441): QZ of the dual (Aᵀ − CᵀLᵀ, Eᵀ), balanced, put the O(1) modes
// 2e-3 off and the small one at 1.1e-3, nil; the primal is within 1.5e-6.
// Now unbalanced primal: 5.35949e-6, 0.269424±0.256239i, 0.646439 native
// (0.03×), 2.33827e-6 … amd64 (0.01×); old 0.01× / 0.006×.
func TestKalmanDescriptorClosedLoopEigPrimalPencil(t *testing.T) {
	sys := zw46Mid1879Model.system(t)
	_, m, _ := sys.Dims()
	R := zw46Mid1879R
	res, err := Kalman(sys, eyeDense(m), R, nil, nil)
	assertEigCertifiedOrUnverified(t, "zw46mid/1879/1", res, err, true, fixed(sys.A), gain, fixed(sys.C), fixed(sys.E))
}

var (
	z5a561Model = &frozenDescriptor{
		A: mat.NewDense(5, 5, []float64{
			-0.9522843891900381, -0.42279674759203034, 0.9857024476352265, -1.9341957649682797, -0.4783124229796969,
			-0.5097353553052281, -0.45135053683151827, 2.3091684742429353, 0.939748966928529, -0.17765990881242064,
			-0.48470305124329327, -0.06780517934011243, 2.1768295178108157, -2.4068935555916133, 0.7500797374740426,
			0.5740357674523373, -1.575299581715216, 0.26054924175694494, 0.29567642426230833, -0.26908491323217865,
			-0.0940533902952085, 1.112402807055542, -0.6312564943223631, 1.166075898794151, 0.14153750621318817,
		}),
		B: mat.NewDense(5, 1, []float64{
			-0.7472995658419674,
			0.48307652721041583,
			0.15912531279965475,
			-1.499233280795596,
			0.27057360729865165,
		}),
		C: mat.NewDense(1, 5, []float64{
			1.4805974415747225, 0.4456768910753349, -0.29750675569286633, 0.12510876695599438, -0.642248422233061,
		}),
		D: mat.NewDense(1, 1, []float64{
			0,
		}),
		E: mat.NewDense(5, 5, []float64{
			0.9749386684172331, 1.1540815926566266, 1.3710941527795304, 0.19819896834698358, 0.12089447015021132,
			0, 0.870587809849001, -0.6169319638177064, -0.34601397671189804, -1.618256447538893,
			0, 0, 1.4693448870021046, 0.9640793260077957, -1.2446423904489523,
			0, 0, 0, 0.8340008725711803, 0.19672024666602228,
			0, 0, 0, 0, 4.9647292629631965e-15,
		}),
		dt: 0,
	}
	z5a689Model = &frozenDescriptor{
		A: mat.NewDense(2, 2, []float64{
			0.7291047655906884, -0.33541885843612806,
			0.5020957065984277, -0.801902475718303,
		}),
		B: mat.NewDense(2, 1, []float64{
			-0.04153662685277393,
			0.43336686389019774,
		}),
		C: mat.NewDense(1, 2, []float64{
			-2.380093258999346, -0.6115356250660309,
		}),
		D: mat.NewDense(1, 1, []float64{
			0,
		}),
		E: mat.NewDense(2, 2, []float64{
			0.8557346100140317, 1.490249054984718,
			0, 8.1369069928416e-15,
		}),
		dt: 1,
	}
	zw46Mid1879Model = &frozenDescriptor{
		A: mat.NewDense(4, 4, []float64{
			0.6095818089334863, -0.715670297430663, -0.6664781517777136, -1.9857108422098215,
			-0.5566957595712289, 1.6689537341172098, 0.3521774391087912, 0.6227340789709337,
			1.6274587290065299, 0.5027848268712358, 2.366255124162958, 0.16081160762093832,
			0.18418526055216594, 0.6448778561531627, -0.4155196217488999, -0.9047911409367848,
		}),
		B: mat.NewDense(4, 1, []float64{
			0.08038028118954599,
			0.2357836023914004,
			-0.9493059293957877,
			0.2710946106537836,
		}),
		C: mat.NewDense(1, 4, []float64{
			0.08038028118954599, 0.2357836023914004, -0.9493059293957877, 0.2710946106537836,
		}),
		D: mat.NewDense(1, 1, []float64{
			0,
		}),
		E: mat.NewDense(4, 4, []float64{
			0.8146207763634995, -0.5752870431374131, 0.34771749522917106, -1.2720423137220065,
			0, 0.6501829710063823, 1.3491947690689827, 1.1878925504828524,
			0, 0, 1.39761103279937, 1.7798408870175066,
			0, 0, 0, 5.65697099137665e-09,
		}),
		dt: 1,
	}
	zw46Mid1879R = mat.NewDense(1, 1, []float64{
		2.4129949005810807,
	})
)

// Care with a cross term on near-singular E, z5a seed 3229 (dt 0, R = 1e-5,
// E[1][1] = 2.7e-14, λ∞ = −1.4349e16, oracle −2.30284): old nil, −2 (13%
// off, 1.35e14× the bound; amd64 9.3e13×). Now −2.30284 to 3e-16 but
// unbalanced 7.3·n over the bound, balanced 5e6·n and β = 0 on the
// row-equilibrated pencil, so Accuracy 1 on both arches.
func TestCareDescriptorClosedLoopEigCrossTerm(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{
		-1.6711098163248748, 1.9207814342216034,
		1.4979712769888387, -0.850076811216145,
	})
	B := mat.NewDense(2, 1, []float64{-0.0007938628332011533, -1.1461272067437613})
	E := mat.NewDense(2, 2, []float64{
		1.022497425664561, -0.4216738337385455,
		0, 2.732296210026974e-14,
	})
	S := mat.NewDense(2, 1, []float64{0.0001527290971034706, -0.00020409952445133705})
	res, err := Care(A, B, eyeDense(2), mat.NewDense(1, 1, []float64{1e-5}), &RiccatiOpts{E: E, S: S})
	assertEigCertifiedOrUnverified(t, "z5a/3229", res, err, false, fixed(A), fixed(B), gain, fixed(E))
}

// Known base row, not recomputed: zw46 reg seed 1604 (dt 1, amd64 model,
// Q = I to rounding, no cross term) solves by the extended-precision path
// on amd64, whose Eig is kept, nil error, identical to base: 0.59954,
// 0.03669±0.29348i, −0.31965, −0.20661 against the exact (rational
// det(λE − (A − BK)), 400-bit roots) 0.59178, 0.02838±0.24674i,
// −0.25093±0.05662i, 0.45× the bound, which is ~0.2 absolute (κ ~ 1e14).
// The census oracle's real seeds never reached the complex pair, so seeds
// on a circle about each Eig are added; zzEigRatio put it at 9.44×.
// Native takes another path and returns ErrAccuracyUnverified.
func TestDareDescriptorKnownBaseExtendedEig(t *testing.T) {
	A := mat.NewDense(5, 5, []float64{
		0.691179440083827, -0.3438514915580632, 1.4457762993101713, 1.6920110885411763, 2.013042396347564,
		-1.261713335445748, -0.23088400621129956, -1.7678554110497966, -0.8024445669573673, -1.573818245787472,
		1.0197917295331542, 0.11702165007857329, -0.11117752670705577, -0.25019604624687847, 0.5239940910445365,
		0.25391582248767497, -0.9649931662646374, -0.12046970586636474, -0.8348276606918372, 0.03767396112978927,
		1.4250856631624185, -0.17683368235228047, 0.3922844858374318, -0.7830187981431023, -1.334456862325766,
	})
	B := mat.NewDense(5, 2, []float64{
		-0.7780014882705879, 1.2649584492849972,
		2.163320630531371, -1.4843407408629283,
		-0.43916988906907456, -0.9739076672389873,
		1.1633565754813813, -1.2223031227625658,
		-0.5599264879449934, 0.38807316981136536,
	})
	E := mat.NewDense(5, 5, []float64{
		1.5861934817676495, -0.43414760867139945, 0.5431978460371042, -0.2357640525489473, -0.8841276954575028,
		1.3127835335842235, -0.7211452437204312, 0.6339631286115923, 0.6026226647231661, -0.6262913978471358,
		0.0926699126897913, -0.2399316614783217, 1.2406126395680641, -0.37309220046034275, -0.19336075283036955,
		0.5292890617824172, -0.7581789494479302, -0.3544005612369567, 0.37890355677351717, 0.16905033307739145,
		-0.6747085007738266, 0.3967806986025252, 0.5074109344798864, -0.2660213683024656, 1.0589357787410734,
	})
	Q := mat.NewDense(5, 5, []float64{
		0.9999999999999996, 2.220446049250313e-16, 2.220446049250313e-16, 2.1510571102112408e-16, 2.220446049250313e-16,
		2.220446049250313e-16, 1.0000000000000002, 5.551115123125783e-17, -9.020562075079397e-17, -1.942890293094024e-16,
		2.220446049250313e-16, 5.551115123125783e-17, 1.0000000000000007, -1.942890293094024e-16, -4.579669976578771e-16,
		2.1510571102112408e-16, -9.020562075079397e-17, -1.942890293094024e-16, 0.9999999999999998, 1.5612511283791264e-17,
		2.220446049250313e-16, -1.942890293094024e-16, -4.579669976578771e-16, 1.5612511283791264e-17, 1,
	})
	for _, api := range []string{"Dare", "Dlqr"} {
		solve := Dare
		if api == "Dlqr" {
			solve = Dlqr
		}
		res, err := solve(A, B, Q, eyeDense(2), &RiccatiOpts{E: E})
		if err != nil {
			if !errors.Is(err, ErrAccuracyUnverified) || res == nil {
				t.Fatalf("%s: %v", api, err)
			}
			continue
		}
		var seeds []complex128
		for _, z := range res.Eig {
			for k := range 8 {
				seeds = append(seeds, z+cmplx.Rect(0.1*max(cmplx.Abs(z), 0.1), float64(k)*math.Pi/4))
			}
		}
		ratio, want, bound := closedLoopEigOracleRatio(A, B, res.K, E, res.Eig, seeds...)
		if want == nil || !(ratio <= 8) {
			t.Errorf("%s: Eig %v, exact closed loop %v (bounds %.3g): %.3g× the bound", api, res.Eig, want, bound, ratio)
		}
	}
}
