package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestTimeHoldResolutionPeak(t *testing.T) {
	const n = 2
	const cols = 2
	const samples = 7
	a := mat.NewDense(n, n, []float64{-1, 1, 0, -2})
	e := mat.NewDense(n, n, []float64{1, 0, 0, 0.5})
	for _, cfg := range []struct{ b, c, amp, dt float64 }{
		{1, 1, 1, 0.25}, {0x1p700, 0x1p-500, 0x1p300, 0x1p-300},
		{0x1p600, 0x1p600, 0x1p-600, 1}, {0x1p-400, 0x1p-400, 0x1p400, 1},
	} {
		sys := &System{A: a, E: e, B: mat.NewDense(n, 1, []float64{cfg.b, 0}), C: mat.NewDense(cols, n, []float64{cfg.c, 0, 0, -cfg.c}), D: mat.NewDense(cols, 1, nil)}
		raw := mat.NewDense(samples, cols+3, nil)
		for i := range samples {
			raw.Set(i, cols, math.MaxFloat64)
		}
		y := raw.Slice(0, samples, 0, cols).(*mat.Dense)
		u := mat.NewDense(samples, 1, nil)
		u.Set(1, 0, -cfg.amp)
		resp := &TimeResponse{T: make([]float64, samples), Y: y}
		for i := range samples {
			resp.T[i] = float64(i) * cfg.dt
		}
		shift := max(0, math.Ilogb(cfg.b)+math.Ilogb(cfg.dt)+1)
		threshold := float64(n+5) * math.SmallestNonzeroFloat64 / 0.25e-7
		for _, pos := range []int{0, 5, samples*cols - 1} {
			for _, v := range []float64{0, math.SmallestNonzeroFloat64, threshold / 2, threshold, threshold * 2, 0x1p-1022, 0x1p-900, 0x1p-610, 1, math.MaxFloat64} {
				y.Zero()
				y.Set(pos/cols, pos%cols, -v)
				if pos > 0 {
					y.Set(0, 0, math.Min(v, math.SmallestNonzeroFloat64))
				}
				peak := math.Ldexp(maxAbsDense(y)/cfg.c/cfg.amp, -shift)
				want := subnormalPeak(peak, n)
				if got := timeHoldResolution(sys, u, resp); got != want {
					t.Fatalf("%+v pos=%d peak=%g: got %t want %t", cfg, pos, peak, got, want)
				}
			}
		}
	}
}

func TestTimeWeakUpdateStridedSignal(t *testing.T) {
	const samples = 5
	const cols = 2
	sys := &System{
		A:  mat.NewDense(2, 2, []float64{0, 0x1p-500, 0, 0}),
		B:  mat.NewDense(2, cols, []float64{1, 0, 0, 1}),
		C:  mat.NewDense(1, 2, []float64{1, 0}),
		D:  mat.NewDense(1, cols, nil),
		Dt: 1,
	}
	resp := &TimeResponse{T: []float64{0, 1, 2, 3, 4}, Y: mat.NewDense(samples, 1, nil)}
	for _, padding := range []int{0, 3} {
		raw := mat.NewDense(samples, cols+padding, nil)
		if padding > 0 {
			raw.Set(0, cols, math.SmallestNonzeroFloat64)
		}
		u := raw.Slice(0, samples, 0, cols).(*mat.Dense)
		u.Set(0, 0, 1)
		for _, x := range []float64{0, 1, 0x1p-522, math.Nextafter(0x1p-522, 0), 0x1p-600, math.SmallestNonzeroFloat64} {
			u.Set(samples-2, cols-1, -x)
			want := x > 0 && x < 0x1p-522
			if got := timeWeakUpdate(sys, nil, u, resp, true); got != want {
				t.Errorf("padding=%d magnitude=%g: weak=%t want %t", padding, x, got, want)
			}
		}
	}
}
