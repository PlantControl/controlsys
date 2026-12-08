package controlsys

import (
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pow2Scaling is an exact power-of-two scaling of a model: A by 2^a (time), B
// by 2^eb, C by 2^ec, D by 2^(eb+ec−a); G'(s) = 2^(eb+ec−a)·G(s/2^a).
type pow2Scaling struct {
	name      string
	a, eb, ec int
}

// ioScaledRepro is a census row whose ovf, edge, unf and time scalings
// Reduce cut wrongly with nil (DP5QM3; QMVNHR and VZ4SBG censuses, rows
// frozen from arm64): balancing [A B; C 0] with B or C far out of scale
// relative to A distorted Â and inflated the resolution ρ that grants
// kept-axis windows (newReduceBalancedRealization).
type ioScaledRepro struct {
	key     string
	a, b, c *mat.Dense
	dt      float64
	vars    []pow2Scaling
}

var ioScaledRepros = []ioScaledRepro{
	{
		key:  "axis-kept/4-unc",
		a:    mat.NewDense(5, 5, []float64{0x1.c10195876e507p-02, -0x1.1beac536a771cp-01, 0x1.bc2f590799225p-02, 0x1.ba9313506f634p-01, -0x1.6dafa8aa33037p-03, 0x1.4bcc73e61acf8p-02, -0x1.0208e6e02089fp-01, -0x1.522964e266c02p-02, -0x1.fc3025d534633p-05, -0x1.967e16f82c7a6p-07, 0x1.2d886c78bed48p-03, 0x1.6a2e243b1f2e7p-01, -0x1.084191acc73e9p+00, -0x1.2f74acb846a29p-02, -0x1.7fc9e06f139f9p-02, 0x1.3dd1b0334eefcp-01, 0x1.0ed464b04c476p-03, -0x1.c81af35d4acb8p-01, -0x1.3905f1062eed1p-01, 0x1.a7b2bd84577b3p-03, 0x1.759897146ce91p-01, -0x1.d647060f61ac2p-02, 0x1.1a805cc9728bep-02, 0x1.f1d8f8a36b69bp-02, -0x1.56d61184ba208p-01}),
		b:    mat.NewDense(5, 1, []float64{0x1.a0c903848b84bp-01, -0x1.10c4caf5829e3p-08, 0x1.09c22212e045ap+00, 0x1.33a11ef069bb7p+00, -0x1.0728aa223390ep-01}),
		c:    mat.NewDense(1, 5, []float64{-0x1.7e994357710aap-01, -0x1.9df9ab585ffecp-02, 0x1.16e8c87d4241bp+00, -0x1.555eb2f23dfa3p-02, 0x1.f2c8c20e23fe4p-02}),
		dt:   0x1.999999999999ap-04,
		vars: []pow2Scaling{{"ovf", 0, 507, 488}, {"edge", 0, 486, 538}, {"unf", 0, -303, -704}},
	},
	{
		key:  "axis-kept/14-unobs",
		a:    mat.NewDense(4, 4, []float64{0x1.1f7b056e6db53p-01, -0x1.61b4aeaa05272p-04, 0x1.065db20eb79dep-02, -0x1.4a7a9bc3ab4bp-01, -0x1.de468799dea96p-02, 0x1.66b3c1a2143e5p-01, 0x1.3be6fa3a0d07p-02, 0x1.010a9894fc2b9p-01, -0x1.37d752655111dp-01, 0x1.11db4ab5d6088p-04, 0x1.4665b822cf2f3p+00, -0x1.1f6b8bcdc505dp-03, 0x1.13307c3784635p-01, 0x1.d2ffb7ad1985cp-03, -0x1.22d88e5beaec2p-01, -0x1.0b3cd44a0a5e4p-03}),
		b:    mat.NewDense(4, 1, []float64{0x1.89ea019a7ed09p-02, -0x1.3fa8bf78a2026p-03, 0x1.6470df3798453p+00, -0x1.83a8a60ef587fp-01}),
		c:    mat.NewDense(1, 4, []float64{-0x1.956fc630f3102p-01, 0x1.f9f03c77b253fp+00, -0x1.7781d61dac7ecp-02, -0x1.098dda0064a95p-05}),
		dt:   0x1.999999999999ap-04,
		vars: []pow2Scaling{{"ovf", 0, 382, 605}, {"edge", 0, 450, 562}, {"unf", 0, -430, -609}},
	},
	{
		key:  "axis-kept/23-unobs",
		a:    mat.NewDense(4, 4, []float64{-0x1.9584023e1357bp-01, 0x1.da7ee1f90f2eep-02, 0x1.a5360ec54fb9ap-03, 0x1.4ffcbab3a85e3p-01, 0x1.686411d706973p-02, -0x1.f103eb5c1fa8ep-02, -0x1.b64652fd6f5c1p-02, -0x1.b3460fa30519dp-01, -0x1.0828e86dde2b1p-02, -0x1.491e817b82a99p-02, -0x1.eab263b7c40b7p-01, -0x1.461bf04ddd972p+00, 0x1.022c8c24d65e1p+00, -0x1.eb35536a3256p-01, 0x1.ad68d0310c971p-04, -0x1.36ed88c2d027cp-01}),
		b:    mat.NewDense(4, 1, []float64{0x1.2d48532ba0ee2p-01, -0x1.4a2dc4901bf34p-01, -0x1.d288fc595a1b4p-01, -0x1.da08461af76cap-02}),
		c:    mat.NewDense(1, 4, []float64{0x1.6ba0b17fe7574p+00, -0x1.c47ede05ea795p-01, -0x1.21b113d49d432p-05, -0x1.8d4ecc69eded2p-01}),
		dt:   0,
		vars: []pow2Scaling{{"ovf", 0, 548, 450}, {"edge", 0, 580, 446}, {"unf", 0, -311, -728}, {"time", -576, -438, -120}},
	},
	{
		key:  "axis-kept/37-unobs",
		a:    mat.NewDense(4, 4, []float64{-0x1.32e43f05d2b28p-02, 0x1.5696641b6405dp-02, 0x1.439aa4785a00cp-03, -0x1.41e1741271e37p-01, 0x1.f59dfc24add21p+00, -0x1.21cfd8f7056ccp+00, 0x1.ab2beb5925f12p-01, 0x1.a92810f51569fp-02, -0x1.f191526dbd456p-01, 0x1.e3b58cc763a4fp-02, -0x1.090803641476ap-01, 0x1.2eedeb0844fe5p-04, -0x1.1c91d2ebf704dp-02, 0x1.29c18768447b3p-01, 0x1.3a7aed3299702p-01, -0x1.aed1a7c64506ap+00}),
		b:    mat.NewDense(4, 1, []float64{0x1.042df84832437p-01, -0x1.21bb66fc13331p-03, -0x1.cb61b5f5111d9p-02, -0x1.c54a5e69ed15cp-01}),
		c:    mat.NewDense(1, 4, []float64{0x1.610f43e61ba8ap-01, -0x1.77bb000cae905p-02, -0x1.84be570a5c37fp-03, 0x1.ab42f52238c31p-02}),
		dt:   0,
		vars: []pow2Scaling{{"ovf", 0, 500, 486}, {"edge", 0, 566, 455}, {"unf", 0, -483, -508}, {"time", -472, -410, -73}},
	},
	{
		key:  "axis-kept/44-unobs",
		a:    mat.NewDense(4, 4, []float64{0x1.139bb5999e02fp-04, 0x1.1d773bf224c4p-02, -0x1.21cbc2def6e9fp-04, 0x1.3187220e61af6p-01, 0x1.f9631b35f2e4ep-02, 0x1.6bda3e48b3efep-02, 0x1.eb65b46d97861p-02, 0x1.3ac5191cd79cfp-01, 0x1.9d5c61104d3bep-01, -0x1.04faf5b04e555p+00, 0x1.14733c0a181cap+00, 0x1.c64a4cc422669p-03, 0x1.3e254c2c087cep-02, 0x1.6eb95521372dp-03, 0x1.38875298cc396p-02, 0x1.b3590d527c639p-01}),
		b:    mat.NewDense(4, 1, []float64{0x1.28a94ab4f8a09p-02, -0x1.a944b62c9fea8p-01, -0x1.7b0e4d1a23f8fp-08, 0x1.2f0e580518fd4p-01}),
		c:    mat.NewDense(1, 4, []float64{0x1.5f7f6739d344ap-01, 0x1.21c4e8e93192bp-01, 0x1.35f443a0b823ep-01, -0x1.a5b29f60f114cp-01}),
		dt:   0x1.999999999999ap-04,
		vars: []pow2Scaling{{"ovf", 0, 389, 601}, {"edge", 0, 524, 489}, {"unf", 0, -382, -650}},
	},
	{
		key:  "twin/1-true",
		a:    mat.NewDense(3, 3, []float64{0x1.7dc9a3b6ad32p-02, -0x1.106f3fd78bb1ap-01, -0x1.218050e89cc2bp-01, -0x1.a3b6ad31ef90cp-02, -0x1.6708379febc5bp-03, 0x1.d5046cb892a58p-02, 0x1.b2e24a9670835p-03, 0x1.e06522c3f35bap-02, 0x1.ce106f3fd78b9p-01}),
		b:    mat.NewDense(3, 1, []float64{0x1.5555555555556p-02, -0x1.5555555555555p-02, -0x1.5555555555555p+00}),
		c:    mat.NewDense(1, 3, []float64{0x1.c71c71c71c72p-04, -0x1.238e38e38e38ep+01, 0x1.c71c71c71c71cp-03}),
		dt:   0x1.999999999999ap-04,
		vars: []pow2Scaling{{"ovf", 0, 400, 592}, {"edge", 0, 577, 447}, {"unf", 0, -408, -666}},
	},
}

func ioScaledLdexp(m *mat.Dense, e int) *mat.Dense {
	out := mat.DenseCopyOf(m)
	out.Apply(func(_, _ int, v float64) float64 { return math.Ldexp(v, e) }, out)
	return out
}

// sys is the repro scaled by v, or false where an entry does not scale
// exactly.
func (r ioScaledRepro) sys(t *testing.T, v pow2Scaling) (*System, bool) {
	t.Helper()
	exact := func(m *mat.Dense, e int) bool {
		for _, x := range m.RawMatrix().Data {
			if y := math.Ldexp(x, e); math.IsInf(y, 0) || math.Ldexp(y, -e) != x {
				return false
			}
		}
		return true
	}
	if !exact(r.a, v.a) || !exact(r.b, v.eb) || !exact(r.c, v.ec) {
		return nil, false
	}
	_, m := r.b.Dims()
	p, _ := r.c.Dims()
	sys, err := New(ioScaledLdexp(r.a, v.a), ioScaledLdexp(r.b, v.eb), ioScaledLdexp(r.c, v.ec), mat.NewDense(p, m, nil), r.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys, true
}

// variants are the repro's census scalings plus B or C alone and A alone
// by small and large powers of two.
func (r ioScaledRepro) variants() []pow2Scaling {
	vs := slices.Clone(r.vars)
	for _, d := range []int{-64, -2, 2, 8, 64} {
		vs = append(vs, pow2Scaling{"B", 0, d, 0}, pow2Scaling{"C", 0, 0, d})
		if r.dt == 0 {
			vs = append(vs, pow2Scaling{"A", d, 0, 0})
		}
	}
	return vs
}

// TestReduceBalancedRealizationIOScaleInvariant: once B and C are at or above
// A's scale, Reduce's balancing of the model with B or C scaled up, or A
// scaled down, by an exact power of two is the balancing of the model
// scaled alike, entry for entry, so ‖Â‖ and the resolution ρ that Reduce's
// windows and band solves read do not grow with the I/O or time scale
// (DP5QM3).
func TestReduceBalancedRealizationIOScaleInvariant(t *testing.T) {
	for _, r := range ioScaledRepros {
		n, _ := r.a.Dims()
		_, m := r.b.Dims()
		p, _ := r.c.Dims()
		unscaled, _ := r.sys(t, pow2Scaling{})
		r0 := pow2Scaling{"lift", 0, ioScaledLift(unscaled.A, unscaled.B, n), ioScaledLift(unscaled.A, unscaled.C, n)}
		ref, ok := r.sys(t, r0)
		if !ok {
			t.Fatalf("%s: lift %+v not exact", r.key, r0)
		}
		br0 := newReduceBalancedRealization(ref, n, m, p)
		for _, d := range []int{2, 8, 64} {
			vs := []pow2Scaling{{"B", 0, r0.eb + d, r0.ec}, {"C", 0, r0.eb, r0.ec + d}, {"BC", 0, r0.eb + d, r0.ec + d}}
			if r.dt == 0 {
				vs = append(vs, pow2Scaling{"A", -d, r0.eb, r0.ec})
			}
			for _, v := range vs {
				sys, ok := r.sys(t, v)
				if !ok {
					continue
				}
				br := newReduceBalancedRealization(sys, n, m, p)
				for _, c := range []struct {
					name     string
					got, ref []float64
					e        int
				}{{"Â", br.a, br0.a, v.a}, {"B̂", br.b, br0.b, v.eb - r0.eb}, {"Ĉ", br.c, br0.c, v.ec - r0.ec}} {
					for i, x := range c.got {
						if want := math.Ldexp(c.ref[i], c.e); x != want {
							t.Errorf("%s %s(a=%d eb=%d ec=%d): %s[%d] = %x, want %x", r.key, v.name, v.a, v.eb, v.ec, c.name, i, x, want)
							break
						}
					}
				}
			}
		}
	}
}

// ioScaledLift returns the power of two that lifts max|M| to the binary
// exponent of the largest off-diagonal |A|.
func ioScaledLift(a, m *mat.Dense, n int) int {
	ref := 0.0
	for i := range n {
		for j := range n {
			if i != j {
				ref = math.Max(ref, math.Abs(a.At(i, j)))
			}
		}
	}
	_, eA := math.Frexp(ref)
	_, eM := math.Frexp(maxAbsSlice(m.RawMatrix().Data))
	return max(0, eA-eM)
}

// TestReduceIOScaledCutMatchesUnscaled: Reduce of an exactly scaled repro
// either refuses to cut (the band refuses responses beyond the double
// range) or returns the unscaled model's cut scaled alike. At base these
// scalings returned cuts wrong by 10⁶–10⁸·tol beside a kept axis pole
// (axis-kept/4-unc, 14-, 23-, 44-unobs) while the unscaled
// model is unreduced or cut correctly. Equalize is left out: its DGEBAL
// and TB01ID scalings read B and C at their stored scale, so its cut's
// coordinates follow the I/O scale (the census judges those cuts).
func TestReduceIOScaledCutMatchesUnscaled(t *testing.T) {
	modes := []*ReduceOpts{{}, {Mode: ReduceUncontrollable}, {Mode: ReduceUnobservable}}
	for _, r := range ioScaledRepros {
		ref, _ := r.sys(t, pow2Scaling{})
		for mi, opts := range modes {
			want, err := ref.Reduce(opts)
			if err != nil {
				t.Fatalf("%s mode %d unscaled: %v", r.key, mi, err)
			}
			for _, v := range r.variants() {
				sys, ok := r.sys(t, v)
				if !ok {
					continue
				}
				got, err := sys.Reduce(opts)
				if err != nil || got.Order == ref.A.RawMatrix().Rows {
					continue
				}
				if got.Order != want.Order {
					t.Errorf("%s mode %d %s(a=%d eb=%d ec=%d): order %d, unscaled %d", r.key, mi, v.name, v.a, v.eb, v.ec, got.Order, want.Order)
					continue
				}
				if got.Order == 0 {
					continue
				}
				k := v.eb + v.ec - v.a
				for _, c := range []struct {
					name     string
					got, ref *mat.Dense
					e        int
				}{{"A", got.Sys.A, want.Sys.A, v.a}, {"B", got.Sys.B, want.Sys.B, v.eb}, {"C", got.Sys.C, want.Sys.C, v.ec}, {"D", got.Sys.D, want.Sys.D, k}} {
					if !mat.Equal(c.got, ioScaledLdexp(c.ref, c.e)) {
						t.Errorf("%s mode %d %s(a=%d eb=%d ec=%d): cut %s differs from the unscaled cut scaled alike", r.key, mi, v.name, v.a, v.eb, v.ec, c.name)
						break
					}
				}
			}
		}
	}
}

// TestIOBalanceWeightsOffDiagonalReference: the weights refer B and C to
// the largest off-diagonal |A|, the entries the balancing sums read; a
// large diagonal, which no diagonal similarity changes, does not rescale
// them, and a B or C below that scale is never weighed up.
func TestIOBalanceWeightsOffDiagonalReference(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0x1p+40, 0x1.8p-1, -0x1.4p-2, -0x1p+40})
	b := mat.NewDense(2, 1, []float64{0x1p+3, 0x1.8p-1})
	c := mat.NewDense(1, 2, []float64{0x1.cp-6, 0x1p-9})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	br := newRealizationCopy(sys, 2, 1, 1)
	if wB, wC := br.ioWeights(); wB != 0x1p-4 || wC != 1 {
		t.Errorf("ioWeights = %x, %x; want 0x1p-4, 1", wB, wC)
	}
	if wB, wC := ioBalanceWeights(0x1.8p-1, 0x1.8p-1, 0x1p+1); wB != 1 || wC != 0x1p-2 {
		t.Errorf("ioBalanceWeights(B at scale, C above) = %x, %x; want 1, 0x1p-2", wB, wC)
	}
}

// TestReduceBandRealizationMatchesResolution: Reduce's band solves run on
// the balancing whose ‖Â‖_F sets the resolution ρ = nε‖Â‖_F of its pole
// windows (axisProbes), on each repro with B and C lifted to A's scale and
// scaled up by 2^d, where a plain balancing of [A B; C 0] would differ
// (DP5QM3).
func TestReduceBandRealizationMatchesResolution(t *testing.T) {
	for _, r := range ioScaledRepros {
		n, _ := r.a.Dims()
		unscaled, _ := r.sys(t, pow2Scaling{})
		eb, ec := ioScaledLift(unscaled.A, unscaled.B, n), ioScaledLift(unscaled.A, unscaled.C, n)
		pts := []complex128{complex(0, 0.3), complex(0, 2)}
		if r.dt != 0 {
			pts = []complex128{cmplx.Rect(1, 0.3), cmplx.Rect(1, 2)}
		}
		for _, d := range []int{0, 8, 64} {
			for _, v := range []pow2Scaling{{"B", 0, eb + d, ec}, {"C", 0, eb, ec + d}} {
				sys, ok := r.sys(t, v)
				if !ok {
					continue
				}
				_, mp, ok := axisProbes(sys, nil)
				if !ok {
					t.Fatalf("%s %s(d=%d): eigenvalues did not converge", r.key, v.name, d)
				}
				full, cut, _ := bandResponses(sys, sys, pts)
				norm := 0.0
				for _, a := range full.ev.br.a {
					norm = math.Hypot(norm, a)
				}
				full.release()
				cut.release()
				if norm != mp.norm {
					t.Errorf("%s %s(d=%d): band ‖Â‖_F = %g, resolution's %g", r.key, v.name, d, norm, mp.norm)
				}
			}
		}
	}
}
