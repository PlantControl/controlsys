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
	n, m, p := sys.Dims()
	L := sys.LFT
	N := len(L.Tau)
	q := n + N
	x0 := int64(0)
	if sys.IsDiscrete() {
		x0 = 1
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
			M[i][j].Sub(new(big.Rat).Mul(big.NewRat(x0, 1), r(e)), r(sys.A.At(i, j)))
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
