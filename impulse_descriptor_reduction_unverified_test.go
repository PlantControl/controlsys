package controlsys

import (
	"errors"
	"math"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// reductionDiscreteDescriptor is a frozen discrete descriptor (dt 0.1)
// whose E is singular to the rank floor, so Step and Impulse take the
// Weierstrass reduction, unverified on arm64 and amd64 (YCNOZV census:
// stfr/1505).
func reductionDiscreteDescriptor(t testing.TB) *System {
	t.Helper()
	sys, err := NewDescriptor(
		mat.NewDense(5, 5, []float64{-0.15953795000388057, -0.14824955553328434, -0.20512008854298297, -0.7957451268617672, -0.2596380951727044, 0.35591107248873244, -0.6365458310660904, -0.8103260148184238, -0.08193486717793547, 0.6055380387264087, -0.35269306786195265, -0.9676175996677194, 0.1834701635188849, -0.049928877226772805, 0.29813621722109684, -0.572857046307243, 0.6083663579612645, -0.5674578537307309, -0.7453134304569593, 0.4271781914245421, 0.1240491367703628, 0.33892013275008753, 0.4014619778496895, -0.5922238536810732, 0.11888100181654732}),
		mat.NewDense(5, 1, []float64{1.4964665953259448, -0.6429310748937198, -0.47120512091038746, 1.3788582672989809, -1.1133558862288861}),
		mat.NewDense(1, 5, []float64{0.35802079049829755, 0.5486650053265365, 1.3104872775065068, -0.17859138067200309, -0.05774082435950134}),
		mat.NewDense(1, 1, []float64{0.7498246411368656}),
		mat.NewDense(5, 5, []float64{0.09758350168579134, 0.04874469529673147, -0.13322870705908213, 0.21783890843440645, 0.1075089415520622, -0.1484413338396864, -0.06510383751468606, 0.23935313190797958, -0.12112434099922893, -0.32545430277254156, 0.31983837974278556, -0.07162695952382354, 0.1930494754612812, -0.2575697999668011, -0.010735201705662603, 0.25997978107109543, -0.4427460122670705, -0.17391887022886268, 0.08052390756552212, 0.07548086691837107, 0.7783716186778507, 0.31140730299694996, 0.0432939287264172, 0.2538359094806855, 0.24422261510043963}),
		0.1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

type reductionImpulseCase struct {
	name string
	sys  *System
}

func reductionImpulseCases(t testing.TB) []reductionImpulseCase {
	t.Helper()
	var cs []reductionImpulseCase
	for _, k := range reductionDescriptorCases {
		sys, err := NewDescriptor(k.a, k.b, k.c, k.d, k.e, 0)
		if err != nil {
			t.Fatalf("%s: %v", k.name, err)
		}
		cs = append(cs, reductionImpulseCase{k.name, sys})
	}
	return append(cs, reductionImpulseCase{"stfr/1505 (discrete)", reductionDiscreteDescriptor(t)})
}

// TestImpulseDescriptorReductionUnverifiedAsStep: Impulse of a singular-E
// descriptor returns ErrAccuracyUnverified exactly where Step does (an
// unverified reduction TransferFunction), with the grid and samples of the
// unflagged simulation bit for bit (YCNOZV). desc/183, stfr/2008 and
// stfr/1505 are unverified on arm64 and amd64; desc/184 is verified.
func TestImpulseDescriptorReductionUnverifiedAsStep(t *testing.T) {
	flagged := 0
	for _, k := range reductionImpulseCases(t) {
		sys := k.sys
		unv := sys.reductionUnverified()
		if unv {
			flagged++
		}
		step, serr := Step(sys, 0)
		if step == nil || (serr != nil) != unv || (serr != nil && !errors.Is(serr, ErrAccuracyUnverified)) {
			t.Fatalf("%s: Step response %t, err %v; reduction unverified %t", k.name, step != nil, serr, unv)
		}
		resp, err := Impulse(sys, 0)
		if resp == nil || (err != nil) != unv {
			t.Fatalf("%s: Impulse response %t, err %v; reduction unverified %t", k.name, resp != nil, err, unv)
		}
		if err != nil && (!errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "descriptor reduction")) {
			t.Fatalf("%s: Impulse err %v; want the descriptor reduction ErrAccuracyUnverified", k.name, err)
		}
		raw, rerr := impulse(sys, 0)
		if rerr != nil {
			t.Fatalf("%s: impulse: %v", k.name, rerr)
		}
		if len(resp.T) != len(raw.T) {
			t.Fatalf("%s: %d samples, unflagged %d", k.name, len(resp.T), len(raw.T))
		}
		for i := range raw.T {
			if math.Float64bits(resp.T[i]) != math.Float64bits(raw.T[i]) || math.Float64bits(resp.Y.At(0, i)) != math.Float64bits(raw.Y.At(0, i)) {
				t.Fatalf("%s: sample %d (%v, %v), unflagged (%v, %v)", k.name, i, resp.T[i], resp.Y.At(0, i), raw.T[i], raw.Y.At(0, i))
			}
		}
	}
	if flagged == 0 {
		t.Fatal("no case has an unverified reduction; the parity check is vacuous")
	}
}

// TestInitialDescriptorReductionZeroState: Initial reaches the reduction of
// these singular-E rows only with x0 = 0, whose free response is exactly
// zero for any model, so it carries no reduction flag; a nonzero x0 is
// rejected with ErrDescriptorInitialState (YCNOZV).
func TestInitialDescriptorReductionZeroState(t *testing.T) {
	for _, k := range reductionImpulseCases(t) {
		sys := k.sys
		n, _, _ := sys.Dims()
		resp, err := Initial(sys, mat.NewVecDense(n, nil), 0)
		if err != nil || resp == nil {
			t.Fatalf("%s: zero x0: response %t, err %v", k.name, resp != nil, err)
		}
		r, c := resp.Y.Dims()
		for i := range r {
			for j := range c {
				if v := resp.Y.At(i, j); v != 0 {
					t.Fatalf("%s: zero x0: Y[%d,%d] = %v, want 0", k.name, i, j, v)
				}
			}
		}
		x0 := mat.NewVecDense(n, nil)
		x0.SetVec(0, 1)
		if resp, err := Initial(sys, x0, 0); resp != nil || !errors.Is(err, ErrDescriptorInitialState) {
			t.Errorf("%s: nonzero x0: response %t, err %v; want ErrDescriptorInitialState", k.name, resp != nil, err)
		}
	}
}
