package controlsys

import (
	"errors"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestZerosRectangularRank(t *testing.T) {
	// In unscaled coordinates the last output sees the last state,
	// and the first sees the whole chain. No finite s can annul both.
	a := []float64{-1, 0x1p-910, 0, 0, -2, 0x1p720, 0, 0, -0x1p37}
	b := []float64{0x1p-526, 0, 0x1p-336}
	c := []float64{0x1p503, 0, 0, 0, 0, 0x1p313}
	for _, dual := range []bool{false, true} {
		m, p := 1, 2
		if dual {
			m, p = p, m
			a = []float64{-1, 0, 0, 0x1p-910, -2, 0, 0, 0x1p720, -0x1p37}
			b, c = c, b
		}
		sys, err := NewFromSlices(3, m, p, a, b, c, make([]float64, 2), 0)
		if err != nil {
			t.Fatal(err)
		}
		r, err := sys.ZerosDetail()
		if err != nil || r == nil || r.Rank != 1 || len(r.Zeros) != 0 {
			t.Fatalf("dual=%v: got %v, %v", dual, r, err)
		}
		z, err := sys.Zeros()
		if err != nil || len(z) != 0 {
			t.Fatalf("dual=%v: got %v, %v", dual, z, err)
		}
	}
}

func TestZerosRectangularRankMinors(t *testing.T) {
	for _, tc := range []struct {
		name string
		b, c []float64
		want []complex128
	}{
		{"shared", []float64{0, 1}, []float64{1, 1, 2, 2}, []complex128{-3}},
		{"extra minor", []float64{1, 0}, []float64{1, 0, 0, 1}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewFromSlices(2, 1, 2, []float64{-2, 1, 0, -3}, tc.b, tc.c, []float64{0, 0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			r, err := certifyZerosRun(s, &ZerosResult{})
			if err != nil || r == nil || r.Rank != 1 || !slices.Equal(r.Zeros, tc.want) {
				t.Fatalf("got %v, %v", r, err)
			}
		})
	}
}

func TestZerosRectangularRankZero(t *testing.T) {
	s, err := NewFromSlices(2, 1, 2, []float64{-2, 1, 0, -3}, []float64{1, 0}, []float64{0, 1, 0, 2}, []float64{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	base := &ZerosResult{}
	if r, e := certifyZerosRun(s, base); e != nil || r != base {
		t.Fatalf("got %v, %v", r, e)
	}
}
func TestZerosRectangularRankOutsideBudget(t *testing.T) {
	for _, n := range []int{2, exactPencilMaxStates + 1} {
		a, b, c, d := make([]float64, n*n), make([]float64, n), make([]float64, 2*n), make([]float64, 2)
		for i := range n {
			a[i*n+i] = -float64(i + 1)
			if i != 0 {
				a[(i-1)*n+i] = 1
			}
		}
		b[n-1], c[0] = 1, 1
		budget := newZerosBudget()
		if n == 2 {
			d[1] = 1
			budget.cap = 0
		}
		s, err := NewFromSlices(n, 1, 2, a, b, c, d, 0)
		if err != nil {
			t.Fatal(err)
		}
		orig := &ZerosResult{Zeros: []complex128{-2}}
		r, e := certifyZerosRunB(s, orig, budget)
		if !errors.Is(e, ErrAccuracyUnverified) || r == nil || r.Rank != 1 || !slices.Equal(r.Zeros, orig.Zeros) || orig.Rank != 0 {
			t.Fatalf("n=%d: got %v, %v", n, r, e)
		}
	}
}
func TestZerosRectangularRankManyOutputs(t *testing.T) {
	s, err := NewFromSlices(2, 1, 3, []float64{-2, 1, 0, -3}, []float64{0, 1}, []float64{1, 1, 2, 2, 0, 1}, []float64{0, 0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, e := certifyZerosRun(s, &ZerosResult{})
	if e != nil || r == nil || r.Rank != 1 || len(r.Zeros) != 0 {
		t.Fatalf("got %v, %v", r, e)
	}
}
func TestZerosRectangularRankRepeated(t *testing.T) {
	// With input in the last state the outputs have numerators s² and 2s².
	s, err := NewFromSlices(3, 1, 2, []float64{0, 1, 0, 0, 0, 1, -6, -11, -6}, []float64{0, 0, 1}, []float64{0, 0, 1, 0, 0, 2}, []float64{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, e := certifyZerosRun(s, &ZerosResult{})
	if e != nil || r == nil || r.Rank != 1 || !slices.Equal(r.Zeros, []complex128{0, 0}) {
		t.Fatalf("got %v, %v", r, e)
	}
}
func TestZerosRectangularRankSubnormal(t *testing.T) {
	// Prescaling the second feedthrough to one erases the first one,
	// which is the only term preventing a common zero near -1.
	s, err := NewFromSlices(1, 1, 2, []float64{-1}, []float64{1}, []float64{0, 1}, []float64{0x1p-1074, 0x1p500}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, e := certifyZerosRun(s, &ZerosResult{})
	if e != nil || r == nil || r.Rank != 1 || len(r.Zeros) != 0 {
		t.Fatalf("got %v, %v", r, e)
	}
}

func TestZerosRectangularRankStrided(t *testing.T) {
	block := func(rows, cols int, v []float64) *mat.Dense {
		a := mat.NewDense(rows, cols+1, nil)
		for i := range rows {
			a.SetRow(i, append(slices.Clone(v[i*cols:(i+1)*cols]), 13))
		}
		return a.Slice(0, rows, 0, cols).(*mat.Dense)
	}
	sys := &System{
		A: block(2, 2, []float64{-2, 0, 1, -3}),
		B: block(2, 2, []float64{1, 2, 1, 2}),
		C: block(1, 2, []float64{0, 1}),
		D: block(1, 2, []float64{0, 0}),
	}
	r, e := certifyZerosRun(sys, &ZerosResult{})
	if e != nil || r == nil || r.Rank != 1 || !slices.Equal(r.Zeros, []complex128{-3}) {
		t.Fatalf("got %v, %v", r, e)
	}
}

func TestZerosRectangularRankBitLimit(t *testing.T) {
	// A larger pencil with the same exponent span exceeds the exact
	// determinant budget. Its nonzero direct term still proves the rank.
	s, err := NewFromSlices(3, 1, 2, []float64{-1, 1, 0, 0, -2, 1, 0, 0, -3}, []float64{0, 0, 1}, []float64{0, 0, 0, 1, 0, 0}, []float64{0x1p-1074, 0x1p500}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, e := certifyZerosRun(s, &ZerosResult{})
	if !errors.Is(e, ErrAccuracyUnverified) || r == nil || r.Rank != 1 {
		t.Fatalf("got %v, %v", r, e)
	}
}
