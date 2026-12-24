package controlsys

import (
	"math"
	"math/big"
	"testing"
)

// ratPolyFromRoots returns the monic real polynomial of roots (each complex
// root standing for its conjugate pair), formed exactly and rounded once.
func ratPolyFromRoots(roots []complex128) []float64 {
	one := big.NewRat(1, 1)
	p := []*big.Rat{one}
	mul := func(q ...*big.Rat) {
		out := make([]*big.Rat, len(p)+len(q)-1)
		for k := range out {
			out[k] = new(big.Rat)
		}
		for i, v := range p {
			for j, w := range q {
				out[i+j].Add(out[i+j], new(big.Rat).Mul(v, w))
			}
		}
		p = out
	}
	rat := func(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }
	for _, r := range roots {
		if imag(r) == 0 {
			mul(one, rat(-real(r)))
			continue
		}
		re, im := rat(real(r)), rat(imag(r))
		m2 := new(big.Rat).Add(new(big.Rat).Mul(re, re), new(big.Rat).Mul(im, im))
		mul(one, new(big.Rat).Mul(big.NewRat(-2, 1), re), m2)
	}
	out := make([]float64, len(p))
	for i, v := range p {
		out[i], _ = v.Float64()
	}
	return out
}

// observableCompanion returns the upper Hessenberg realization with unit
// subdiagonal, last column −den reversed, C = eₙᵀ; its num is reversed(b).
func observableCompanion(den []float64) []float64 {
	n := len(den) - 1
	a := make([]float64, n*n)
	for i := 1; i < n; i++ {
		a[i*n+i-1] = 1
	}
	for i := range n {
		a[i*n+n-1] = -den[n-i]
	}
	return a
}

// DZG5LV: an observable companion of slow poles with graded B. Dgebal's den
// was exact but the rotations put B's 1e12 entries into the high num
// coefficients; Osborne's num was right but its den had a wrong DC term and
// a right-half-plane root, and the check points above the poles took it.
func TestTransferFunctionObservableCompanionGraded(t *testing.T) {
	n := 6
	lc := []float64{-1.1012337036710466e-23, -3.947356904973473e-19, -6.2876063073946964e-15, -5.4056859020206906e-11, -4.3199904331973903e-07, -0.001190106885168501}
	a := make([]float64, n*n)
	for i := 1; i < n; i++ {
		a[i*n+i-1] = 1
	}
	for i := range n {
		a[i*n+n-1] = lc[i]
	}
	b := []float64{2.651244509846853e12, 1.017315241503764e9, 2.0472325116298143e6, 262.46457040571573, 0, 0}
	c := []float64{0, 0, 0, 0, 0, 1}
	sys, tf, den, num, e := oracleSISO(t, a, b, c, n)
	if e > 1e-14 {
		t.Errorf("oracle err %.3g: den %v num %v", e, tf.Den[0], tf.Num[0][0])
	}
	for k, v := range tf.Den[0] {
		if r := math.Abs(v-den[k]) / den[k]; !(r <= 1e-14) {
			t.Errorf("den[%d] = %.17g, want %.17g", k, v, den[k])
		}
	}
	if got := tf.Num[0][0]; len(got) != 4 {
		t.Errorf("num %v, want %v", got, num[3:])
	} else {
		for k, v := range got {
			if r := math.Abs(v-num[3+k]) / num[3+k]; !(r <= 1e-14) {
				t.Errorf("num[%d] = %.17g, want %.17g", k, v, num[3+k])
			}
		}
	}
	for _, w := range []float64{2e-4, 2e-3, 2.2, 223} {
		if e := evalFrRelErr(t, sys, tf, complex(0, w)); e > 1e-12 {
			t.Errorf("TF(%gj) off EvalFr by %.3g", w, e)
		}
	}
}

// DZG5LV: slow companions, den[6] was 4e-6 relative off from the rotations
// over Dgebal's partial grading (superdiagonal 2^-4..2^-9, last row
// 1e-12..1e-3), and a clustered triple root (s+p)³ lost up to 1e-6.
func TestTransferFunctionSlowCompanionExactDen(t *testing.T) {
	p := 37 / math.Ldexp(1, 14)
	cases := []struct {
		name string
		den  []float64
		c    []float64
	}{
		{"partial_grading", []float64{1, 0.01708984375, 7.277727127075195e-05, -4.3958425521850586e-07, -2.9905926623996493e-09, 1.6186166990062034e-12, 5.667825675345585e-16, 0}, []float64{3.375, 0, 0, 0, 0, 0, 0}},
		{"triple_root", ratPolyFromRoots([]complex128{complex(-p, 0), complex(-p, 0), complex(-p, 0), complex(-5/math.Ldexp(1, 11), 3/math.Ldexp(1, 11)), 0}),
			[]float64{7 / math.Ldexp(1, 33), 3 / math.Ldexp(1, 20), 0, 0, 0, 0}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.den) - 1
			res, err := slowCompanion(t, tc.den, tc.c, 0).TransferFunction(nil)
			if err != nil {
				t.Fatal(err)
			}
			got := res.TF.Den[0]
			if len(got) != n+1 {
				t.Fatalf("den %v, want %v", got, tc.den)
			}
			for k, want := range tc.den {
				if !(math.Abs(got[k]-want) <= 1e-12*math.Abs(want)) {
					t.Errorf("den[%d] = %.17g, want %.17g", k, got[k], want)
				}
			}
		})
	}
}

// DZG5LV: an observable companion with two graded inputs converts each
// input in the given basis.
func TestTransferFunctionObservableCompanionMIMO(t *testing.T) {
	den := ratPolyFromRoots([]complex128{-1 / 1024.0, complex(-3/2048.0, 1/512.0), -5 / 4096.0, 0})
	n := len(den) - 1
	a := observableCompanion(den)
	b := [][]float64{{3e9, 7e5, 11, 0, 0}, {0, 1, 0, 2.5e-6, 0}}
	bm := make([]float64, n*2)
	for i := range n {
		bm[2*i], bm[2*i+1] = b[0][i], b[1][i]
	}
	c := make([]float64, n)
	c[n-1] = 1
	sys, err := NewFromSlices(n, 2, 1, a, bm, c, []float64{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.TransferFunction(nil)
	if err != nil {
		t.Fatal(err)
	}
	for j := range 2 {
		exDen, exNum := ratSISOTF(a, b[j], c, n)
		for k, v := range res.TF.Den[0] {
			if !(math.Abs(v-exDen[k]) <= 1e-12*math.Abs(exDen[k])) {
				t.Errorf("den[%d] = %.17g, want %.17g", k, v, exDen[k])
			}
		}
		got := res.TF.Num[0][j]
		off := n + 1 - len(got)
		for k := range exNum[:off] {
			if exNum[k] != 0 {
				t.Fatalf("num %d = %v, want %v", j, got, exNum)
			}
		}
		for k, v := range got {
			if want := exNum[off+k]; math.Abs(v-want) > 1e-12*math.Abs(want)+1e-24 {
				t.Errorf("num %d[%d] = %.17g, want %.17g", j, k, v, want)
			}
		}
	}
}
