package controlsys

import (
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
			if g := got.At(i, j); math.Abs(g-w) > 1e-14*math.Max(1, math.Abs(w)) {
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
