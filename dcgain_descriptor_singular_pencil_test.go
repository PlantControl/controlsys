package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type singularPencilCase struct {
	name          string
	a, e, b, c, d *mat.Dense
	dt            float64
	limit         []float64
	foldFails     bool
}

// singularPencilCases are dyadic delay-free descriptors whose DC pencil
// x0·E − A is exactly singular, with their exact limits. xs/984, xsd/170
// and xsd/1113 are YNERCR rows: ToExplicit rounds E⁻¹A to a fold whose
// x0·I − A is exactly nonsingular, and DCGain returned the fold's finite
// gain with nil (xs/984 on arm64, xsd/170 and xsd/1113 on both arches).
// xs/3 and xsd/3 have a zero row in E: ToExplicit fails, and DCGain
// returned the evaluation's ErrSingularTransform.
func singularPencilCases() []singularPencilCase {
	inf := math.Inf(1)
	ev3 := mat.NewDense(4, 4, []float64{2.482421875, -1.755859375, 3.525390625, -3.19921875, -2.908203125, -0.955078125, -3.5556640625, 0.9208984375, -0.140625, -0.41796875, 1.515625, 0.501953125, 0, 0, 0, 0})
	b3 := mat.NewDense(4, 1, []float64{-3.3984375, -3.15625, -3.8251953125, -2.0693359375})
	c3 := mat.NewDense(2, 4, []float64{-0.158203125, -2.537109375, 3.8681640625, -1.8740234375, 2.2490234375, 0.18359375, -1.6806640625, 3.5068359375})
	d3 := mat.NewDense(2, 1, []float64{-1.830078125, -3.783203125})
	return []singularPencilCase{
		{
			name:  "xs/984",
			a:     mat.NewDense(2, 2, []float64{-1.005859375, -0.6689453125, -2.01171875, -1.337890625}),
			e:     mat.NewDense(2, 2, []float64{0.384765625, -2.4755859375, 2.3798828125, -2.447265625}),
			b:     mat.NewDense(2, 1, []float64{-1.90234375, -0.5595703125}),
			c:     mat.NewDense(1, 2, []float64{-0.9599609375, -1.546875}),
			d:     mat.NewDense(1, 1, []float64{-0.2978515625}),
			limit: []float64{-inf},
		},
		{
			name: "xsd/170",
			a:    mat.NewDense(2, 2, []float64{0.60546875, -4.6630859375, 1.8828125, -8.1875}),
			e:    mat.NewDense(2, 2, []float64{1.6396484375, -2.45703125, 3.951171875, -3.775390625}),
			b:    mat.NewDense(2, 1, []float64{-2.521484375, 1.3857421875}),
			c:    mat.NewDense(1, 2, []float64{2.009765625, 3.4150390625}),
			d:    mat.NewDense(1, 1, []float64{2.93359375}),
			dt:   1, limit: []float64{inf},
		},
		{
			name: "xsd/1113",
			a:    mat.NewDense(4, 4, []float64{-4.875, 138.46875, 3.10302734375, -2912, 0.010570526123046875, -0.0025691986083984375, -0.0001684427261352539, 3.7900390625, 0.6875, -0.185302734375, 0.001934051513671875, -99.84375, 307.25, -236.75, 5.697265625, 2496}),
			e:    mat.NewDense(4, 4, []float64{-29.6875, 116.6875, 1.59423828125, 3096, 0.0058536529541015625, -0.0069751739501953125, -9.09566879272461e-05, 1.94775390625, -0.031005859375, -0.7646484375, -0.01157379150390625, -173.125, 426.125, 165.375, -1.201171875, 89440}),
			b:    mat.NewDense(4, 1, []float64{46.171875, 0.0029926300048828125, 0.3006591796875, 29.125}),
			c:    mat.NewDense(2, 4, []float64{3.384765625, -5.5703125, -0.074554443359375, 1703, -1.650390625, -5.677734375, 0.04852294921875, 1069}),
			d:    mat.NewDense(2, 1, []float64{1.62890625, 1.2763671875}),
			dt:   1, limit: []float64{inf, inf},
		},
		{
			name: "xs/3",
			a:    mat.NewDense(4, 4, []float64{3.8291015625, 3.6064453125, -0.080078125, 3.3369140625, 2.9736328125, -3.0400390625, 3.80078125, 1.24609375, -0.5654296875, -1.306640625, 1.8251953125, -3.693359375, 3.263671875, 2.2998046875, 1.7451171875, -0.3564453125}),
			e:    ev3, b: b3, c: c3, d: d3,
			limit: []float64{-inf, inf}, foldFails: true,
		},
		{
			name: "xsd/3",
			a:    mat.NewDense(4, 4, []float64{-1.3466796875, -5.3623046875, 3.60546875, -6.5361328125, -5.8818359375, 2.0849609375, -7.3564453125, -0.3251953125, 0.4248046875, 0.888671875, -0.3095703125, 4.1953125, -3.263671875, -2.2998046875, -1.7451171875, 0.3564453125}),
			e:    ev3, b: b3, c: c3, d: d3,
			dt: 1, limit: []float64{-inf, inf}, foldFails: true,
		},
	}
}

func (tc singularPencilCase) system(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(tc.a, tc.b, tc.c, tc.d, tc.e, tc.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestDCGainDescriptorSingularPencilExactLimit checks DCGain at an exactly
// singular DC pencil (YNERCR): nil only with the stored exact limit;
// otherwise that value with ErrAccuracyUnverified, as where the fold
// itself reads a pole within rounding (xs/984 under some arithmetic).
// Where ToExplicit fails the exact limit is returned with nil.
func TestDCGainDescriptorSingularPencilExactLimit(t *testing.T) {
	for _, tc := range singularPencilCases() {
		t.Run(tc.name, func(t *testing.T) {
			sys := tc.system(t)
			x0 := 0.0
			var e *mat.Dense
			if tc.dt > 0 {
				x0, e = 1, tc.e
			}
			if _, _, ok := exactDCGainAtNonsingular(e, tc.a, tc.b, tc.c, tc.d, x0); ok {
				t.Fatal("DC pencil not exactly singular")
			}
			if _, err := sys.ToExplicit(); (err != nil) != tc.foldFails {
				t.Fatalf("ToExplicit error %v, want failure %t", err, tc.foldFails)
			}
			g, err := sys.DCGain()
			if g == nil {
				t.Fatalf("DCGain: no value, %v", err)
			}
			if err != nil && (tc.foldFails || !errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatalf("DCGain error %v", err)
			}
			for k, want := range tc.limit {
				if got := g.At(k, 0); got != want {
					t.Errorf("DCGain[%d] = %v (err %v), want exact limit %v", k, got, err, want)
				}
			}
		})
	}
}

// TestDCGainDescriptorSingularPencilZeroEntry checks xsd/170 with an
// identically zero second output: the exact limit is not formed there, so
// where the fold's x0·I − A is exactly nonsingular DCGain returns the fold's
// gain with ErrAccuracyUnverified, never nil.
func TestDCGainDescriptorSingularPencilZeroEntry(t *testing.T) {
	tc := singularPencilCases()[1]
	tc.c = mat.NewDense(2, 2, []float64{2.009765625, 3.4150390625, 0, 0})
	tc.d = mat.NewDense(2, 1, []float64{2.93359375, 0})
	sys := tc.system(t)
	if _, ok := closedPencilExactLimit(sys); ok {
		t.Fatal("exact limit formed for an identically zero entry")
	}
	g, err := sys.DCGain()
	if g == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("DCGain %v, %v; want a value with ErrAccuracyUnverified", g, err)
	}
	if v := g.At(1, 0); v != 0 {
		t.Errorf("DCGain[1] = %v, want 0", v)
	}
}

// TestFreqResponseDescriptorDCIsDCGain checks that a delay-free descriptor's
// FreqResponse and EvalFr at DC return DCGain's value and error (7MLOE7,
// VT53OV), and that a DC point left unverified does not drop the rest of
// the sweep.
func TestFreqResponseDescriptorDCIsDCGain(t *testing.T) {
	cases := singularPencilCases()
	cases = append(cases,
		singularPencilCase{
			name: "regular",
			a:    mat.NewDense(3, 3, []float64{0.0625, 3.5625, -1.375, -1, -2.40625, -3.5625, -2.34375, 1.5625, -2.0625}),
			e:    mat.NewDense(3, 3, []float64{2.03125, 0.03125, -2.8125, 1.53125, -1.0625, 1.15625, 0.09375, -1.15625, -3.8125}),
			b:    mat.NewDense(3, 1, []float64{-0.28125, 0.8125, -1.28125}),
			c:    mat.NewDense(1, 3, []float64{1.4375, -2.875, -0.34375}),
			d:    mat.NewDense(1, 1, []float64{-1.6875}),
		},
		singularPencilCase{
			name: "xs/0",
			a:    mat.NewDense(3, 3, []float64{1.748046875, -1.8369140625, 0.1845703125, 2.46484375, -1.666015625, -0.64453125, 4.212890625, -3.5029296875, -0.4599609375}),
			e:    mat.NewDense(3, 3, []float64{-0.998046875, 1.4853515625, 0.794921875, -3.037109375, -2.685546875, 3.4541015625, 1.2490234375, 1.73828125, -0.671875}),
			b:    mat.NewDense(3, 1, []float64{0.9375, 1.4384765625, 0.4404296875}),
			c:    mat.NewDense(1, 3, []float64{2.7900390625, -3.2236328125, -0.828125}),
			d:    mat.NewDense(1, 1, []float64{-1.7724609375}),
		},
	)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sys := tc.system(t)
			g, gerr := sys.DCGain()
			if g == nil {
				t.Fatalf("DCGain: no value, %v", gerr)
			}
			omega := []float64{0, 0.75}
			fr, err := sys.FreqResponse(omega)
			if fr == nil || errors.Is(err, ErrAccuracyUnverified) != errors.Is(gerr, ErrAccuracyUnverified) || (err == nil) != (gerr == nil) {
				t.Fatalf("FreqResponse error %v, DCGain error %v", err, gerr)
			}
			one, oerr := sys.FreqResponse(omega[1:])
			if oerr != nil {
				t.Fatal(oerr)
			}
			z := complex(0, 0)
			if tc.dt > 0 {
				z = 1
			}
			ev, everr := sys.EvalFr(z)
			if ev == nil || (everr == nil) != (gerr == nil) {
				t.Fatalf("EvalFr error %v, DCGain error %v", everr, gerr)
			}
			p, m := g.Dims()
			for i := range p {
				for j := range m {
					want := complex(g.At(i, j), 0)
					if got := fr.At(0, i, j); got != want {
						t.Errorf("FR(0)[%d,%d] = %v, DCGain %v", i, j, got, want)
					}
					if got := ev[i][j]; got != want {
						t.Errorf("EvalFr(DC)[%d,%d] = %v, DCGain %v", i, j, got, want)
					}
					if got, w := fr.At(1, i, j), one.At(0, i, j); got != w {
						t.Errorf("FR(%g)[%d,%d] = %v in the sweep, %v alone", omega[1], i, j, got, w)
					}
				}
			}
		})
	}
}

// TestFreqResponseDescriptorDCWithoutDCGainValue checks that where DCGain
// returns no value, a descriptor's FR(0) keeps its pole-limit value with
// ErrAccuracyUnverified. The second output is identically zero, which the
// stored pencil's exact limit does not form, and E is singular, so
// ToExplicit fails and DCGain returns ErrSingularTransform.
func TestFreqResponseDescriptorDCWithoutDCGainValue(t *testing.T) {
	for _, dt := range []float64{0, 1} {
		a00 := 0.0
		if dt > 0 {
			a00 = 1
		}
		sys, err := NewDescriptor(
			mat.NewDense(2, 2, []float64{a00, 0.5, 0, 1}),
			mat.NewDense(2, 1, []float64{1, 1}),
			mat.NewDense(2, 2, []float64{1, 1, 0, 0}),
			mat.NewDense(2, 1, nil),
			mat.NewDense(2, 2, []float64{1, 0, 0, 0}),
			dt,
		)
		if err != nil {
			t.Fatal(err)
		}
		if g, gerr := sys.DCGain(); g != nil || !errors.Is(gerr, ErrSingularTransform) {
			t.Fatalf("dt %g: DCGain %v, %v; want ErrSingularTransform", dt, g, gerr)
		}
		fr, err := sys.FreqResponse([]float64{0, 0.75})
		if fr == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("dt %g: FreqResponse %v, %v; want value with ErrAccuracyUnverified", dt, fr, err)
		}
		if v := fr.At(0, 0, 0); !cmplx.IsInf(v) {
			t.Errorf("dt %g: FR(0)[0] = %v, want Inf", dt, v)
		}
		if v := fr.At(0, 1, 0); v != 0 {
			t.Errorf("dt %g: FR(0)[1] = %v, want 0", dt, v)
		}
		if v := fr.At(1, 0, 0); cmplx.IsInf(v) || cmplx.IsNaN(v) || v == 0 {
			t.Errorf("dt %g: FR(0.75)[0] = %v", dt, v)
		}
		z := complex(0, 0)
		if dt > 0 {
			z = 1
		}
		if ev, everr := sys.EvalFr(z); ev == nil || !errors.Is(everr, ErrAccuracyUnverified) {
			t.Errorf("dt %g: EvalFr %v, %v; want value with ErrAccuracyUnverified", dt, ev, everr)
		}
	}
}
