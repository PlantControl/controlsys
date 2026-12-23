package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDareZeroGain(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0.5, 0.1, -0.2, 0.3})
	b := mat.NewDense(2, 1, []float64{1, 0.5})
	r := mat.NewDense(1, 1, []float64{1})
	x := mat.NewDense(2, 3, []float64{0, 0, 1, 0, 0, 2}).Slice(0, 2, 0, 2).(*mat.Dense)
	k := mat.NewDense(1, 2, nil)
	res := &RiccatiResult{X: x, K: k}
	for _, s := range []*mat.Dense{nil, mat.NewDense(2, 1, nil)} {
		if got, cond, ok := ddGain(a, b, r, s, x); !ok || cond != 0 || !mat.Equal(got, k) {
			t.Errorf("zero cost: ok=%v cond=%g K=%v", ok, cond, got)
		}
		opts := &RiccatiOpts{S: s}
		if miss := gainMissIn(a, b, r, opts, nil, res); miss.units(gainTol) != 0 {
			t.Errorf("zero gain mismatch %v", miss)
		}
		got, err := Dare(a, b, x, r, opts)
		if err != nil || got == nil || !mat.Equal(got.K, k) || !mat.Equal(got.X, x) {
			t.Errorf("Dare with zero cost: result=%v err=%v", got, err)
		}
	}
	res.K = mat.NewDense(1, 2, []float64{0, math.SmallestNonzeroFloat64})
	if miss := gainMissIn(a, b, r, nil, nil, res); !math.IsInf(miss.d, 1) {
		t.Errorf("nonzero candidate mismatch %v", miss)
	}
	res.K = k
	res.x1 = mat.NewDense(2, 2, []float64{1, 0, 0, 0})
	if miss := gainMissIn(a, b, r, nil, nil, res); !math.IsInf(miss.d, 1) {
		t.Errorf("nonzero Newton gain mismatch %v", miss)
	}
	if _, _, ok := ddGain(a, b, mat.NewDense(1, 1, nil), nil, x); ok {
		t.Error("accepted singular gain system")
	}
}

func TestDareZeroGainProducts(t *testing.T) {
	r := mat.NewDense(1, 1, []float64{1})
	a := mat.NewDense(2, 3, []float64{0.5, -0.25, 1, 0, 0, 1}).Slice(0, 2, 0, 2).(*mat.Dense)
	b := mat.NewDense(2, 2, []float64{1, 1, 0, 1}).Slice(0, 2, 0, 1).(*mat.Dense)
	x := mat.NewDense(2, 3, []float64{0, 1, 1, 1, 0, 1}).Slice(0, 2, 0, 2).(*mat.Dense)
	if k, cond, ok := ddGain(a, b, r, nil, x); !ok || cond != 0 || !zeroDense(k) {
		t.Errorf("disjoint factors: ok=%v cond=%g K=%v", ok, cond, k)
	}
	lo := []float64{0x1p-60, 0, 1, 0, 0, 1}
	if k, _, ok := ddGainOf(a, b, r, nil, x.RawMatrix().Data, lo, 3); !ok || k.At(0, 0) != 0x1p-61 {
		t.Errorf("nonzero low word: ok=%v K=%v", ok, k)
	}
	lo[0] = math.SmallestNonzeroFloat64
	if _, _, ok := ddGainOf(a, b, r, nil, x.RawMatrix().Data, lo, 3); ok {
		t.Error("accepted an underflowed low word")
	}
	x.Set(0, 0, math.SmallestNonzeroFloat64)
	if _, _, ok := ddGain(a, b, r, nil, x); ok {
		t.Error("accepted a nonzero product rounded to zero")
	}
	x.Set(0, 0, 0)
	s := mat.NewDense(2, 1, []float64{math.SmallestNonzeroFloat64, 0})
	if _, _, ok := ddGain(a, b, mat.NewDense(1, 1, []float64{4}), s, x); ok {
		t.Error("accepted an underflowed cross term")
	}
	x.Set(0, 0, 1)
	s = mat.NewDense(2, 1, []float64{-0.5, 0.25})
	if _, _, ok := ddGain(a, b, r, s, x); ok {
		t.Error("accepted cancellation as a structural zero")
	}
}
