package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestFreqResponseTinyCancellation(t *testing.T) {
	const k = 0x1p-1000
	for _, e := range []float64{1, 2} {
		for _, tc := range []struct {
			c, d, w    float64
			want       complex128
			unverified bool
		}{
			{-k, 0, 3, 0, false},
			{-k, 0x1p-1060, 3, 0x1p-1060, false},
			{-k * (1 + 0x1p-52), 0, 1, complex(-0x1p-1053/e, 0x1p-1053/e), false},
			{-k * (1 + 0x1p-52), 0, 3, 0, true},
		} {
			a := mat.NewDense(2, 2, []float64{-e, 0, 0, -e})
			b := mat.NewDense(2, 1, []float64{1, 1})
			c := mat.NewDense(1, 2, []float64{k, tc.c})
			d := mat.NewDense(1, 1, []float64{tc.d})
			var sys *System
			var err error
			if e == 1 {
				sys, err = New(a, b, c, d, 0)
			} else {
				sys, err = NewDescriptor(a, b, c, d, mat.NewDense(2, 2, []float64{e, 0, 0, e}), 0)
			}
			if err != nil {
				t.Fatal(err)
			}
			r, err := sys.FreqResponse([]float64{tc.w})
			g, gerr := sys.EvalFr(complex(0, tc.w))
			if r == nil || g == nil || r.Data[0] != g[0][0] {
				t.Errorf("E=%gI, %v: FreqResponse %v (%v), EvalFr %v (%v)", e, tc, r, err, g, gerr)
			} else if tc.unverified {
				if !errors.Is(err, errBelowNormalRange) || !errors.Is(gerr, errBelowNormalRange) || r.Data[0] == 0 {
					t.Errorf("E=%gI: rounded subnormal %v, %v %v", e, r.Data[0], err, gerr)
				}
			} else if err != nil || gerr != nil || r.Data[0] != tc.want {
				t.Errorf("E=%gI, %v: %v, %v %v", e, tc, r.Data[0], err, gerr)
			}
		}
	}
}

func TestFreqResponseBelowRangeDyadicUnderflow(t *testing.T) {
	for _, e := range []float64{1, 2} {
		a := mat.NewDense(1, 1, []float64{-e})
		b := mat.NewDense(1, 1, []float64{0x1p-600})
		c := mat.NewDense(1, 1, []float64{0x1p-600})
		d := mat.NewDense(1, 1, nil)
		sys, err := New(a, b, c, d, 0)
		if e != 1 {
			sys, err = NewDescriptor(a, b, c, d, mat.NewDense(1, 1, []float64{e}), 0)
		}
		if err != nil {
			t.Fatal(err)
		}
		r, err := sys.FreqResponse([]float64{1})
		if !errors.Is(err, errBelowNormalRange) || r == nil || r.Data[0] != 0 {
			t.Errorf("E=%g: exact response is 2^-1201(1-i)/E, got %v, %v", e, r, err)
		}
	}
}

func TestFreqResponseTinyDescriptorRetry(t *testing.T) {
	for _, tc := range []struct{ k, d, w float64 }{
		{0x1p-940, 0, 0x1.de350731014d2p82},
		{0x1p-946, 0x1p-1060, 0x1.bc83e1db710acp78},
	} {
		for _, off := range []bool{false, true} {
			c := -tc.k
			if off {
				c *= 1 + 0x1p-52
			}
			sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 0, 0, -2}), mat.NewDense(2, 1, []float64{1, 1}),
				mat.NewDense(1, 2, []float64{tc.k, c}), mat.NewDense(1, 1, []float64{tc.d}), mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
			if err != nil {
				t.Fatal(err)
			}
			g, err := sys.EvalFr(complex(0, tc.w))
			if g == nil || g[0][0] != complex(tc.d, 0) || off && !errors.Is(err, ErrAccuracyUnverified) || !off && err != nil {
				t.Errorf("k=%v d=%v offset=%v: %v %v", tc.k, tc.d, off, g, err)
			}
		}
	}
}
