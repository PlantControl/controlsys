package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// ratClosedDCGain is the exact DC gain of the LFT sys, by Gaussian
// elimination in big.Rat on its closed DC pencil [x0·E − A, −B2; −C2,
// I − D22] (E = I where nil, x0 = 0 continuous, 1 discrete): an oracle
// independent of the float pencil and its solve. ok is false where the
// pencil is singular.
func ratClosedDCGain(sys *System) (g [][]*big.Rat, ok bool) {
	return ratClosedGainAt(sys, new(big.Rat))
}

// ratClosedGainAt is ratClosedDCGain at x0 + s, the delays kept the
// identity.
func ratClosedGainAt(sys *System, s *big.Rat) (g [][]*big.Rat, ok bool) {
	n, m, p := sys.Dims()
	L := sys.LFT
	N := len(L.Tau)
	q := n + N
	x := new(big.Rat).Set(s)
	if sys.IsDiscrete() {
		x.Add(x, big.NewRat(1, 1))
	}
	r := func(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }
	M := make([][]*big.Rat, q)
	for i := range q {
		M[i] = make([]*big.Rat, q+m)
		for j := range q + m {
			M[i][j] = new(big.Rat)
		}
	}
	for i := range n {
		for j := range n {
			e := 0.0
			if sys.E != nil {
				e = sys.E.At(i, j)
			} else if i == j {
				e = 1
			}
			M[i][j].Sub(new(big.Rat).Mul(x, r(e)), r(sys.A.At(i, j)))
		}
		for k := range N {
			M[i][n+k].Neg(r(L.B2.At(i, k)))
			M[n+k][i].Neg(r(L.C2.At(k, i)))
		}
		for j := range m {
			M[i][q+j] = r(sys.B.At(i, j))
		}
	}
	for k := range N {
		for l := range N {
			M[n+k][n+l].Neg(r(L.D22.At(k, l)))
			if k == l {
				M[n+k][n+l].Add(M[n+k][n+l], big.NewRat(1, 1))
			}
		}
		for j := range m {
			M[n+k][q+j] = r(L.D21.At(k, j))
		}
	}
	for c := range q {
		piv := -1
		for i := c; i < q; i++ {
			if M[i][c].Sign() != 0 {
				piv = i
				break
			}
		}
		if piv < 0 {
			return nil, false
		}
		M[c], M[piv] = M[piv], M[c]
		for i := range q {
			if i == c || M[i][c].Sign() == 0 {
				continue
			}
			f := new(big.Rat).Quo(M[i][c], M[c][c])
			for j := c; j < q+m; j++ {
				M[i][j].Sub(M[i][j], new(big.Rat).Mul(f, M[c][j]))
			}
		}
	}
	g = make([][]*big.Rat, p)
	for i := range p {
		g[i] = make([]*big.Rat, m)
		for j := range m {
			s := r(sys.D.At(i, j))
			for l := range q {
				x := new(big.Rat).Quo(M[l][q+j], M[l][l])
				var c float64
				if l < n {
					c = sys.C.At(i, l)
				} else {
					c = L.D12.At(i, l-n)
				}
				s.Add(s, new(big.Rat).Mul(r(c), x))
			}
			g[i][j] = s
		}
	}
	return g, true
}

// assertDCGainExactLFT checks DCGain of sys nil and each entry the
// correctly rounded exact gain of its closed DC pencil, or within
// ε·T0 + ½ulp of it.
func assertDCGainExactLFT(t *testing.T, name string, sys *System) *mat.Dense {
	t.Helper()
	want, ok := ratClosedDCGain(sys)
	if !ok {
		t.Fatalf("%s: closed DC pencil singular", name)
	}
	got, err := sys.DCGain()
	if err != nil {
		t.Fatalf("%s: DCGain: %v", name, err)
	}
	for i := range want {
		for j := range want[i] {
			w, _ := want[i][j].Float64()
			if g := got.At(i, j); g != w {
				t.Errorf("%s: DCGain(%d,%d) = %v, exact %v", name, i, j, g, w)
			}
		}
	}
	return got
}

// The PT5WKA F1 constructed row: a near-singular closed DC pencil (d = 2⁻⁵²,
// C2 = [2⁻⁵⁰, 0]) on which the LFT evaluation returned nil 3.2e-4 relative
// off, 1.1e12 × its terms (AVPMWI). DCGain now returns the exact gain.
func TestDCGainInternalDelayNearSingularPencilExact(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 1, 1, -(1 + 0x1p-52)}), mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, 2}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(2, 1, []float64{0.3, -0.7}), mat.NewDense(1, 2, []float64{0x1p-50, 0}),
		mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	if g := assertDCGainExactLFT(t, "F1", sys); g.At(0, 0) != 7794691662756627 {
		t.Errorf("F1: DCGain %v, want 7794691662756627", g.At(0, 0))
	}
	g, err := sys.integratingDCGain()
	if err != nil || g.At(0, 0) != 7794691662756627 {
		t.Errorf("F1: integratingDCGain %v, %v; want 7794691662756627, nil", g, err)
	}
}

// A two-delay MIMO model with C2, D21 and D22 all nonzero, continuous and
// discrete (explicit and descriptor): DCGain is the exact gain of the
// closed DC pencil.
func TestDCGainInternalDelayMIMOExact(t *testing.T) {
	c2 := mat.NewDense(2, 3, []float64{0.4, -0.1, 0.2, 0, 0.3, -0.5})
	d21 := mat.NewDense(2, 2, []float64{0.2, -0.3, 0.1, 0.4})
	d22 := mat.NewDense(2, 2, []float64{0.1, 0.05, -0.2, 0.3})
	sys := internalDelayGateSystem(t, c2, d21, d22)
	assertDCGainExactLFT(t, "continuous", sys)
	for _, e := range []*mat.Dense{nil, mat.NewDense(3, 3, []float64{1, 0.25, 0, 0, 2, 0, 0, 0, 0.5})} {
		d := sys.Copy()
		d.E, d.Dt = e, 0.1
		d.A = mat.NewDense(3, 3, []float64{0.5, 0.1, 0, -0.2, 0.7, 0.1, 0, 0.05, 0.3})
		d.LFT.Tau = []float64{2, 3}
		assertDCGainExactLFT(t, map[bool]string{true: "discrete", false: "discrete descriptor"}[e == nil], d)
	}
}

// Above exactDetMaxOrder a closed DC pencil the certificate cannot prove
// keeps its value with ErrAccuracyUnverified instead of a nil error.
func TestDCGainInternalDelayLargeUnprovenUnverified(t *testing.T) {
	const n = 22
	A, B, C, E := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), mat.NewDense(n, n, nil)
	d := 0x1p-52
	A.Set(0, 0, -1)
	A.Set(0, 1, 1)
	A.Set(1, 0, 1)
	A.Set(1, 1, -(1 + d))
	B.Set(0, 0, 1)
	B.Set(1, 0, 0.5)
	C.Set(0, 0, 1)
	C.Set(0, 1, 2)
	for i := range n {
		E.Set(i, i, 1)
		if i >= 2 {
			A.Set(i, i, -float64(i))
			A.Set(i, i-1, 0.3)
			B.Set(i, 0, 1/float64(i))
			C.Set(0, i, 0.1)
		}
	}
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	c2 := mat.NewDense(1, n, nil)
	c2.Set(0, 0, 0x1p-50)
	b2 := mat.NewDense(n, 1, nil)
	b2.Set(0, 0, 0.3)
	b2.Set(1, 0, -0.7)
	if err := sys.SetInternalDelay([]float64{0.05}, b2, c2, mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	g, err := sys.DCGain()
	want, _ := ratClosedDCGain(sys)
	w, _ := want[0][0].Float64()
	if g == nil || !errors.Is(err, ErrAccuracyUnverified) || math.Abs(g.At(0, 0)-w) > 1e-14*math.Abs(w) {
		t.Fatalf("DCGain = %v, %v; want a value near %v with ErrAccuracyUnverified", g, err, w)
	}
}

// singularClosedLFT has a closed DC pencil exactly singular with exact
// closure products: B2 is A's first column, C2 = [0.5, 0], D22 = 1.5, so
// K = (I − D22)⁻¹ = −2 and A + B2·K·C2 has a zero first column, a pole
// at DC that the stored entries fix exactly.
func singularClosedLFT(t *testing.T, e *mat.Dense) *System {
	t.Helper()
	a := mat.NewDense(2, 2, []float64{-1.25, 0.5, 0.75, -2})
	sys, err := NewDescriptor(a, mat.NewDense(2, 1, []float64{1, 0.5}), mat.NewDense(1, 2, []float64{1, 2}), mat.NewDense(1, 1, []float64{0.5}), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(2, 1, []float64{-1.25, 0.75}), mat.NewDense(1, 2, []float64{0.5, 0}),
		mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(1, 1, []float64{1.5})); err != nil {
		t.Fatal(err)
	}
	return sys
}

// ratPoleSign is the sign of G(2⁻⁶⁰) of the rational closed pencil, entry
// (0, 0), where it grows as a pole at DC between 2⁻⁵⁰ and 2⁻⁶⁰.
func ratPoleSign(t *testing.T, sys *System) float64 {
	t.Helper()
	if _, ok := ratClosedDCGain(sys); ok {
		t.Fatal("closed DC pencil not singular")
	}
	near, _ := ratClosedGainAt(sys, new(big.Rat).SetFrac64(1, 1<<60))
	far, _ := ratClosedGainAt(sys, new(big.Rat).SetFrac64(1, 1<<50))
	nv, _ := near[0][0].Float64()
	fv, _ := far[0][0].Float64()
	if !(math.Abs(nv) > 100*math.Abs(fv)) {
		t.Fatalf("G(2⁻⁶⁰) = %v, G(2⁻⁵⁰) = %v: not a pole at DC", nv, fv)
	}
	return math.Copysign(1, nv)
}

// An exactly singular closed DC pencil returns the stored model's exact
// limit with a nil error, the signed Inf of its pole at DC (sign of G(s)
// for small s > 0), from the exact expansion of the pencil whether or not
// E⁻¹ rounds the delay closure.
func TestDCGainInternalDelaySingularClosedPencil(t *testing.T) {
	for _, e := range []*mat.Dense{mat.NewDense(2, 2, []float64{1, 0, 0, 2}), mat.NewDense(2, 2, []float64{3, 0, 0, 1})} {
		sys := singularClosedLFT(t, e)
		want := math.Inf(int(ratPoleSign(t, sys)))
		for _, offPole := range []bool{true, false} {
			g, err := sys.dcGain(offPole)
			if err != nil || g.At(0, 0) != want {
				t.Errorf("E %v offPole %v: DCGain = %v, %v; want %v, nil", e.RawMatrix().Data, offPole, g, err, want)
			}
		}
	}
}

// singularRoundedDelayLFT has a closed DC pencil exactly singular although
// 1 − D22 = 1 − 2⁵⁴ is not a float64: A = 1, B2 = 3, C2 = (2⁵⁴ − 1)/3, so
// A + B2·C2/(1 − D22) = 0. With D21 = 0 the delay closure is exact; with
// D21 = 1 its B rounds.
func singularRoundedDelayLFT(t *testing.T, d21 float64) *System {
	t.Helper()
	sys, err := New(mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.1}, mat.NewDense(1, 1, []float64{3}), mat.NewDense(1, 1, []float64{6004799503160661}),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{d21}), mat.NewDense(1, 1, []float64{0x1p54})); err != nil {
		t.Fatal(err)
	}
	return sys
}

// Where I − D22 rounds, the pencil's expansion cannot be formed in
// float64: an exact delay closure decides the limit (nil), else the
// rounded closure's gain is unverified.
func TestDCGainInternalDelaySingularPencilInexactDelayBlock(t *testing.T) {
	sys := singularRoundedDelayLFT(t, 0)
	want := math.Inf(int(ratPoleSign(t, sys)))
	if g, err := sys.DCGain(); err != nil || g.At(0, 0) != want {
		t.Errorf("exact closure: DCGain = %v, %v; want %v, nil", g, err, want)
	}
	sys = singularRoundedDelayLFT(t, 1)
	ratPoleSign(t, sys)
	if g, err := sys.DCGain(); g == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("rounded closure: DCGain = %v, %v; want a value with ErrAccuracyUnverified", g, err)
	}
}

// PT5WKA family row strad1m-lft:lft/308 (C2 = D21 = D22 = 0): the LFT
// evaluation returned nil 599 × ε·T0 off the exact gain (AVPMWI); DCGain is
// now the delay-free core's, the exact gain rounded.
func TestDCGainInternalDelayFreeCoreExact(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(5, 5, []float64{-0.45011497409901047, 0.8585677500748594, -0.899148381574644, 0.2559497626401437, 0.08287679190779546, 0.242405367164259, -0.7073497732654762, 0.8754403904021508, -0.6823707712592733, -0.17401281013327202, -1.2211510580038623, 0.03656550330095102, -0.5255758991381773, 0.6706340147607041, 0.5444354419811267, 0.12907335288932137, -0.5533123515342214, -0.8312272027076483, 0.6784046665406883, 0.1333512944326299, 0.004087364034467894, -0.67117694029806, 0.2279030200796632, -1.2088241044576207, -0.348798863390302}),
		mat.NewDense(5, 1, []float64{0.7547131174613814, 0.4573646618035796, 1.1930286289325764, -0.3391854938954698, 0.1256814733569203}),
		mat.NewDense(1, 5, []float64{0.5532761555346671, -0.37147264436701466, 0.5188930435123347, -0.09385381401121419, 0.35720223282846486}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(5, 5, []float64{0.21552655546576507, -0.2631628424661981, 0.07887123229367651, -0.24863337175199607, -0.15776603063922628, -0.14057017790161885, 0.1651337611124257, -0.24103742753549273, 0.3784806749401966, 0.08038423309370006, 0.29905603521316204, -0.36797361545050933, 0.026888889631658915, -0.25080000215053044, -0.2287161006417935, -0.3032758444037533, 0.39477324156587307, 0.6027843497931566, -0.46449007249380336, 0.3067584301740089, -0.2054843722161985, 0.24755830165892892, -0.17340959303363718, 0.3491336068750146, 0.13876623176460207}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(5, 1, []float64{0.8133443793519124, -0.6239079192771363, -1.2051393608954422, -0.2822910430551039, 0.5574513001657143}),
		mat.NewDense(1, 5, []float64{0, 0, 0, 0, 0}),
		mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{0})); err != nil {
		t.Fatal(err)
	}
	if g := assertDCGainExactLFT(t, "lft/308", sys); g.At(0, 0) != -2966.8093778929306 {
		t.Errorf("DCGain %v, want -2966.8093778929306", g.At(0, 0))
	}
}

// PT5WKA family row strad1h-lft:singnz/8: B2 is A's first column, C2's first
// entry 0.5 and D22 = 1.5, so the closed DC pencil is exactly singular; the
// float evaluation missed it and returned -1.06e17 with nil (AVPMWI). The
// exact limit is -Inf, from the pencil's exact expansion although E⁻¹
// rounds the delay closure.
func TestDCGainInternalDelaySingularPencilRoundedInverse(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(5, 5, []float64{1.0321174964937552, 0.9879041083887067, 0.0841655936472912, 0.1509781527260484, 0.03937865568424318, -1.4305821499936424, -1.0990524626644482, 0.6328805802014601, 0.3312578274757141, 0.9304949478758684, 0.5744054221942881, -0.4344166838468761, -0.6346206590387542, 0.5667782409740569, -0.018467289834890842, -0.8396556546099556, -0.45661244169658466, -0.6190748003062655, -0.4284767084007922, 0.6398975805723213, -0.27228280828721674, -0.6660893628514434, 0.21262718822793963, 0.2903691172970829, -0.3686892283575508}),
		mat.NewDense(5, 1, []float64{-1.0500852014874762, -0.11168658681565492, -0.18416572580878077, -1.0336146405698787, -1.4231278688744433}),
		mat.NewDense(1, 5, []float64{1.4551135791424636, -0.40915195396216986, -0.8629475355535317, 0.43795182401251914, 0.10755220641880477}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(5, 5, []float64{-0.35137005584372194, -0.6215842706615294, 0.06429784722634213, -0.13029560181735061, -0.07485510443440144, 0.6068487005763638, -0.006170151483175129, -0.22349259101745064, -0.047570624175676125, -0.5342899134770782, -0.1257403603083054, 0.3338175365887452, 0.08094600694796078, 0.09380684250884044, 0.3150921966069537, 0.2847314064941566, 0.040858299815705906, -0.10030899381556771, -0.011263211265955158, -0.22380497237824243, 0.11541409686269627, 0.538474620063167, 0.013710232572089325, 0.127211855904057, 0.23006911004540148}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(5, 1, []float64{1.0321174964937552, -1.4305821499936424, 0.5744054221942881, -0.8396556546099556, -0.27228280828721674}),
		mat.NewDense(1, 5, []float64{0.5, 0.04714268126561044, -0.03012210441211986, -0.24692117594474955, -0.4372424080321109}),
		mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{1.5})); err != nil {
		t.Fatal(err)
	}
	if _, ok := ratClosedDCGain(sys); ok {
		t.Fatal("closed DC pencil not singular")
	}
	near, _ := ratClosedGainAt(sys, new(big.Rat).SetFrac64(1, 1<<60))
	far, _ := ratClosedGainAt(sys, new(big.Rat).SetFrac64(1, 1<<50))
	nv, _ := near[0][0].Float64()
	fv, _ := far[0][0].Float64()
	if !(nv < 0 && math.Abs(nv) > 100*math.Abs(fv)) {
		t.Fatalf("G(2⁻⁶⁰) = %v, G(2⁻⁵⁰) = %v: not a pole at DC to -Inf", nv, fv)
	}
	g, err := sys.DCGain()
	if err != nil || !math.IsInf(g.At(0, 0), -1) {
		t.Errorf("DCGain = %v, %v; want -Inf, nil", g, err)
	}
}

// singularClosedMIMO is singularClosedLFT (E = I) with a second output that
// reads only the second state, which the pole at DC does not reach:
// its exact limit is finite, 1/16. dt > 0 gives the discrete twin, A + I,
// with the same pencil at z = 1.
func singularClosedMIMO(t *testing.T, dt float64) *System {
	t.Helper()
	a := []float64{-1.25, 0.5, 0.75, -2}
	if dt > 0 {
		a = []float64{-0.25, 0.5, 0.75, -1}
	}
	sys, err := New(mat.NewDense(2, 2, a), mat.NewDense(2, 1, []float64{1, 0.5}), mat.NewDense(2, 2, []float64{1, 2, 0, 1}), mat.NewDense(2, 1, []float64{0.5, 0}), dt)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(2, 1, []float64{-1.25, 0.75}), mat.NewDense(1, 2, []float64{0.5, 0}),
		mat.NewDense(2, 1, []float64{0.25, 0}), mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(1, 1, []float64{1.5})); err != nil {
		t.Fatal(err)
	}
	return sys
}

// At an exactly singular closed pencil, continuous and discrete, an entry
// the pole at DC reaches is its signed Inf and one it does not is the
// exact finite limit, nil; the exact expansion agrees with the exact
// delay closure's own DCGain.
func TestDCGainInternalDelaySingularPencilMixedEntries(t *testing.T) {
	for _, dt := range []float64{0, 0.1} {
		sys := singularClosedMIMO(t, dt)
		want := math.Inf(int(ratPoleSign(t, sys)))
		g, err := sys.DCGain()
		if err != nil || g.At(0, 0) != want || g.At(1, 0) != 0.0625 {
			t.Errorf("dt %v: DCGain = %v, %v; want [%v; 0.0625], nil", dt, g, err, want)
			continue
		}
		x, ok := exactDelayClosed(sys)
		if !ok {
			t.Fatalf("dt %v: delay closure not exact", dt)
		}
		if xg, err := x.DCGain(); err != nil || !mat.Equal(xg, g) {
			t.Errorf("dt %v: closure DCGain = %v, %v; expansion %v", dt, xg, err, g)
		}
	}
}

// A pure-delay MIMO model (no states) and a model with I/O delays beside
// its internal ones keep D + D12(I − D22)⁻¹D21 and the I/O delays drop
// out at DC: DCGain is the exact gain of the closed pencil.
func TestDCGainInternalDelayPureDelayAndIODelays(t *testing.T) {
	pure, err := NewGain(mat.NewDense(2, 2, []float64{0.5, 0, 0.1, -0.2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := pure.SetInternalDelay([]float64{0.3, 0.7}, nil, nil, mat.NewDense(2, 2, []float64{1, 0.3, 0, 0.7}),
		mat.NewDense(2, 2, []float64{0.4, 0, 0.2, 1}), mat.NewDense(2, 2, []float64{0.1, 0.2, 0, 0.3})); err != nil {
		t.Fatal(err)
	}
	want, _ := ratClosedDCGain(pure)
	g, err := pure.DCGain()
	if err != nil {
		t.Fatalf("pure delay: DCGain: %v", err)
	}
	for i := range 2 {
		for j := range 2 {
			w, _ := want[i][j].Float64()
			if d := math.Abs(g.At(i, j) - w); d > 0x1p-52*math.Max(math.Abs(w), 1) {
				t.Errorf("pure delay: DCGain(%d,%d) = %v, exact %v", i, j, g.At(i, j), w)
			}
		}
	}
	io := internalDelayGateSystem(t, mat.NewDense(2, 3, []float64{0.4, -0.1, 0.2, 0, 0.3, -0.5}),
		mat.NewDense(2, 2, []float64{0.2, -0.3, 0.1, 0.4}), mat.NewDense(2, 2, []float64{0.1, 0.05, -0.2, 0.3}))
	ref := assertDCGainExactLFT(t, "internal only", io)
	io.InputDelay, io.OutputDelay = []float64{0.2, 0.5}, []float64{0.1, 0}
	if g := assertDCGainExactLFT(t, "with I/O delays", io); !mat.Equal(g, ref) {
		t.Errorf("I/O delays changed DCGain: %v, want %v", g, ref)
	}
}
