package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// transferFamilyModel is a random SISO model with 2 to 8 states of a kind met
// in practice.
func transferFamilyModel(t *testing.T, r *rand.Rand, fam string) *System {
	n := 2 + r.IntN(7)
	A, B, C, D := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 1, nil)
	rnd := func(m *mat.Dense) { m.Apply(func(_, _ int, _ float64) float64 { return r.NormFloat64() }, m) }
	span := func(lo, hi float64) float64 { return math.Pow(10, lo+(hi-lo)*r.Float64()) }
	switch fam {
	case "random":
		rnd(A)
		rnd(B)
		rnd(C)
	case "feedthrough":
		rnd(A)
		rnd(B)
		rnd(C)
		rnd(D)
	case "companion", "slowcomp", "stiffcomp", "integcomp":
		lo, hi := -1.0, 1.0
		if fam == "slowcomp" {
			lo, hi = -6, -3
		}
		if fam == "stiffcomp" {
			lo, hi = -3, 4
		}
		roots := make([]complex128, n)
		for i := range roots {
			roots[i] = complex(-span(lo, hi), 0)
			if fam == "integcomp" && i < 2 {
				roots[i] = 0
			}
		}
		den := polyFromComplexRoots(roots)
		zs := make([]complex128, r.IntN(n))
		for i := range zs {
			zs[i] = complex(-span(lo, hi), 0)
		}
		num := polyFromComplexRoots(zs)
		res, err := (&TransferFunc{Num: [][][]float64{{num}}, Den: [][]float64{den}}).StateSpace()
		if err != nil {
			t.Fatal(err)
		}
		return res.Sys
	case "chain":
		for i := range n {
			A.Set(i, i, -span(-3, 3))
			if i > 0 {
				A.Set(i, i-1, -A.At(i, i))
			}
		}
		B.Set(0, 0, 1)
		C.Set(0, n-1, 1)
	case "integ":
		for i := range n - 1 {
			A.Set(i+1, i, 1)
		}
		B.Set(0, 0, 1)
		rnd(C)
	case "rotstiff", "rotslow":
		T := mat.NewDense(n, n, nil)
		rnd(T)
		var q mat.QR
		q.Factorize(T)
		var Q, w mat.Dense
		q.QTo(&Q)
		for i := range n {
			A.Set(i, i, -span(-2, 3))
			if fam == "rotslow" {
				A.Set(i, i, -span(-5, -3))
			}
		}
		w.Mul(&Q, A)
		A.Mul(&w, Q.T())
		rnd(B)
		rnd(C)
	case "hidden":
		s := transferFamilyModel(t, r, "random")
		k, _, _ := s.Dims()
		A, B, C = mat.NewDense(k+2, k+2, nil), mat.NewDense(k+2, 1, nil), mat.NewDense(1, k+2, nil)
		A.Slice(0, k, 0, k).(*mat.Dense).Copy(s.A)
		B.Slice(0, k, 0, 1).(*mat.Dense).Copy(s.B)
		C.Slice(0, 1, 0, k).(*mat.Dense).Copy(s.C)
		A.Set(k, k, -1.5)
		A.Set(k+1, k+1, -2.5)
		B.Set(k, 0, 1)
		C.Set(0, k+1, 1)
		T := mat.NewDense(k+2, k+2, nil)
		rnd(T)
		var ti, w mat.Dense
		if ti.Inverse(T) != nil {
			return transferFamilyModel(t, r, fam)
		}
		w.Mul(T, A)
		A.Mul(&w, &ti)
		w.Reset()
		w.Mul(T, B)
		B.Copy(&w)
		w.Reset()
		w.Mul(C, &ti)
		C.Copy(&w)
	}
	s, err := New(A, B, C, D, 0)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// transferFamilyError is the largest relative response error of the form at 41
// frequencies from a tenth of the slowest pole to ten times the fastest.
func transferFamilyError(t *testing.T, s *System, eval func(complex128) ([][]complex128, error)) float64 {
	t.Helper()
	poles, err := s.Poles()
	if err != nil {
		t.Fatal(err)
	}
	lo, hi := math.Inf(1), 0.0
	for _, z := range poles {
		if a := cmplx.Abs(z); a > 1e-9 {
			lo, hi = min(lo, a), max(hi, a)
		}
	}
	if hi == 0 {
		lo, hi = 1, 1
	}
	var g, h []complex128
	peak := 0.0
	for k := range 41 {
		z := complex(0, lo/10*math.Pow(100*hi/lo, float64(k)/40))
		want, err := s.EvalFr(z)
		if err != nil {
			continue
		}
		got, err := eval(z)
		if err != nil {
			t.Fatal(err)
		}
		g, h = append(g, want[0][0]), append(h, got[0][0])
		peak = max(peak, cmplx.Abs(want[0][0]))
	}
	worst := 0.0
	for k := range g {
		if e := cmplx.Abs(g[k]-h[k]) / (cmplx.Abs(g[k]) + 1e-9*peak); !(e <= worst) {
			worst = e
		}
	}
	return worst
}

func TestTransferFunctionAndZPKModelFamilies(t *testing.T) {
	for _, tc := range []struct {
		name   string
		hidden int
	}{
		{"random", 0}, {"feedthrough", 0}, {"companion", 0}, {"slowcomp", 0}, {"stiffcomp", 0}, {"integcomp", 0},
		{"chain", 0}, {"integ", 0}, {"rotstiff", 0}, {"rotslow", 0}, {"hidden", 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := rand.New(rand.NewPCG(7, uint64(len(tc.name))))
			for trial := range 200 {
				s := transferFamilyModel(t, r, tc.name)
				n, _, _ := s.Dims()
				tf, err := s.TransferFunction(nil)
				if err != nil {
					t.Fatalf("trial %d: %v", trial, err)
				}
				zpk, err := s.ZPKModel(nil)
				if err != nil {
					t.Fatalf("trial %d: %v", trial, err)
				}
				// A hidden mode may stay when rounding of the basis blurs it.
				if k := tf.MinimalOrder; k < n-tc.hidden || k > n || zpk.MinimalOrder != k {
					t.Errorf("trial %d: orders %d and %d, want %d", trial, k, zpk.MinimalOrder, n-tc.hidden)
				}
				if e := transferFamilyError(t, s, tf.TF.Eval); !(e <= 1e-8) {
					t.Errorf("trial %d: transfer function off by %.3g", trial, e)
				}
				if e := transferFamilyError(t, s, zpk.ZPK.Eval); !(e <= 1e-8) {
					t.Errorf("trial %d: zero-pole-gain form off by %.3g", trial, e)
				}
			}
		})
	}
}
