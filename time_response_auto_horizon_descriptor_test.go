package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func autoHorizonResponses(sys *System, x0 *mat.VecDense) map[string]func() (*TimeResponse, error) {
	return map[string]func() (*TimeResponse, error){
		"Step":    func() (*TimeResponse, error) { return Step(sys, 0) },
		"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 0) },
		"Initial": func() (*TimeResponse, error) { return Initial(sys, x0, 0) },
	}
}

// VD7USZ: a descriptor whose E has full rank takes seven time constants of
// its fastest-growing pole, as an explicit model does: E = 2I with the
// NVRLPD repro dynamics gives the explicit model's 7/1.5 s horizon and
// samples, where the slowest-pole horizon 7/0.01 s overflowed. A free response ignores input delay.
func TestStepAutoHorizonDescriptorFullRankE(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-0.01, 0.6, 0, 3})
	b := mat.NewDense(2, 1, []float64{2, 2})
	c := mat.NewDense(1, 2, []float64{1, 1})
	d := mat.NewDense(1, 1, []float64{0.5})
	x0 := mat.NewVecDense(2, []float64{1, -1})
	desc, err := NewDescriptor(a, b, c, d, mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	var ea, eb mat.Dense
	ea.Scale(0.5, a)
	eb.Scale(0.5, b)
	explicit, err := New(&ea, &eb, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := autoHorizonResponses(explicit, x0)
	for api, run := range autoHorizonResponses(desc, x0) {
		got, err := run()
		requireAutoHorizon(t, "descriptor "+api, got, err, 141, 7.0/1.5, nil)
		ref, err := want[api]()
		requireAutoHorizon(t, "explicit "+api, ref, err, 141, 7.0/1.5, nil)
		for k := range got.T {
			if g, w := got.Y.At(0, k), ref.Y.At(0, k); math.Abs(g-w) > 1e-12*math.Max(1, math.Abs(w)) {
				t.Fatalf("%s: y[%d] = %.17g, explicit %.17g", api, k, g, w)
			}
		}
	}

	for _, d := range [][2]float64{{1, 0}, {0, .5}, {.4, .25}} {
		for _, sys := range []*System{desc, explicit} {
			if err := sys.SetInputDelay([]float64{d[0]}); err != nil {
				t.Fatal(err)
			}
			if err := sys.SetOutputDelay([]float64{d[1]}); err != nil {
				t.Fatal(err)
			}
		}
		want := autoHorizonResponses(explicit, x0)
		for api, run := range autoHorizonResponses(desc, x0) {
			end := 7.0/1.5 + d[1]
			if api != "Initial" {
				end += d[0]
			}
			ref, e := want[api]()
			if e != nil {
				t.Fatalf("%s delays %v: %v", api, d, e)
			}
			got, e := run()
			requireAutoHorizon(t, "delayed "+api, got, e, len(ref.T), end, nil)
			for j := range ref.T {
				y, w := got.Y.At(0, j), ref.Y.At(0, j)
				if got.T[j] != ref.T[j] || !(math.Abs(y-w) <= 1e-12*math.Max(1, math.Abs(w))) {
					t.Fatalf("%s delays %v: sample %d = %g, explicit %g", api, d, j, y, w)
				}
			}
		}
	}

}
