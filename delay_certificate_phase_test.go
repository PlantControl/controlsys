package controlsys

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDelayCertificateStoredPhase(t *testing.T) {
	const tau, h = 0.1, 0.25
	plant, err := NewFromSlices(1, 1, 1, []float64{-2}, []float64{0}, []float64{0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	d := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	if err := plant.SetInternalDelay([]float64{tau}, d(0), d(0), d(1), d(1), d(h)); err != nil {
		t.Fatal(err)
	}
	r, err := newDescriptorResponse(plant)
	if err != nil {
		t.Fatal(err)
	}
	e, err := newDelayLFT(plant)
	if err != nil {
		t.Fatal(err)
	}
	det, err := newDetCertifier(e, false)
	if err != nil {
		t.Fatal(err)
	}
	eval := newFrequencyEvaluator(plant).pointEval(1)
	ddEval := newDDLFTSampler(plant)
	tf := &TransferFunc{Num: [][][]float64{{{1}}}, Den: [][]float64{{1}}, Delay: [][]float64{{tau}}}
	for _, tc := range []struct {
		w float64
		z complex128
	}{
		{1e4, complex(0.5623790762906571, -0.8268795405320338)},
		{1e12, complex(0.3708426368735738, -0.9286957191010706)},
		{1e16, complex(-0.5600224863303108, -0.8284774075401313)},
	} {
		w, z := tc.w, tc.z
		s := complex(0, w)
		check := func(label string, got, want complex128) {
			t.Helper()
			if !(cmplx.Abs(got-want) < 32*machineEps) {
				t.Errorf("%s w=%g got %v want %v", label, w, got, want)
			}
		}
		den := 1 - h*z
		want := z / den
		if u, ok := det.model(0, w); ok {
			check("det", u.f, den)
			check("det derivative", u.df, complex(0, h*tau)*z)
		} else {
			t.Error("det failed")
		}
		if u, ok := det.model(1, w); ok {
			check("chi", u.f/(s+2), cmplx.Conj(z)-h)
		} else {
			t.Error("chi failed")
		}
		check("loop", e.loopDet(s, []complex128{h}), den)
		r0 := r.sample(w)
		if !r0.regular {
			t.Fatal("singular response")
		}
		check("response", r0.g[0], want)
		check("response derivative", r0.g1[0], complex(0, -tau)*z/(den*den))
		dst := make([]complex128, 1)
		if err := eval(pointAt(s), dst); err != nil {
			t.Fatal(err)
		}
		check("point", dst[0], want)
		if !ddEval.lftInto(pointAt(s), dst) {
			t.Fatal("double-double response")
		}
		check("double-double", dst[0], want)
		v, err := tf.Eval(s)
		if err != nil {
			t.Fatal(err)
		}
		check("transfer function", v[0][0], z)
	}
}

func TestDelayCertificateSum(t *testing.T) {
	d := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	sys, err := NewGain(d(1), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.Delay = d(.1)
	sys.InputDelay = []float64{.2}
	sys.OutputDelay = []float64{.3}
	want := effectiveIODelayData(sys, 1, 1, true)[0]
	if marginLoopDelay(sys) != want || systemDelays(sys)[0] != want {
		t.Errorf("loop delay %g grid %v want %g", marginLoopDelay(sys), systemDelays(sys), want)
	}
	p := newExpPoly(mat.NewDense(2, 2, []float64{0, .5, .5, 0}), []float64{.1, .2})
	f, df, _ := p.at(1e4i)
	z := complex(-0.975682199885787, -0.21918997428265558)
	entryErrWithin(t, "determinant", f, 1-z/4, 16*machineEps)
	entryErrWithin(t, "derivative", df, .3*z/4, 16*machineEps)
}

func TestDelayCertificateCoupled(t *testing.T) {
	plant, err := NewFromSlices(1, 1, 1, []float64{-2}, []float64{0}, []float64{0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	tau := []float64{.1, .3}
	h := mat.NewDense(2, 2, []float64{.25, -.125, .375, .0625})
	d12 := mat.NewDense(1, 2, []float64{1, -.5})
	d21 := mat.NewDense(2, 1, []float64{1, .5})
	if err := plant.SetInternalDelay(tau, mat.NewDense(1, 2, nil), mat.NewDense(2, 1, nil), d12, d21, h); err != nil {
		t.Fatal(err)
	}
	r, err := newDescriptorResponse(plant)
	if err != nil {
		t.Fatal(err)
	}
	e, err := newDelayLFT(plant)
	if err != nil {
		t.Fatal(err)
	}
	det, err := newDetCertifier(e, false)
	if err != nil {
		t.Fatal(err)
	}
	p := newExpPoly(h, tau)
	eval := newFrequencyEvaluator(plant).pointEval(1)
	ddEval := newDDLFTSampler(plant)
	dst := make([]complex128, 1)
	for _, tc := range []struct {
		w    float64
		u, v complex128
	}{
		{1e4, complex(0.5623790762906571, -0.8268795405320338), complex(-0.9756821998857261, -0.2191899742829264)},
		{1e12, complex(0.3708426368735738, -0.9286957191010706), complex(-0.9085400683742367, 0.41779773115532504)},
		{1e16, complex(-0.5600224863303108, -0.8284774075401313), complex(0.9978808806558981, 0.0650672576754959)},
		{1.234567890123456e17, complex(-0.9374855990829714, -0.34802406743218545), complex(0.21763134570546366, 0.9760310432391118)},
	} {
		w, u, v := tc.w, tc.u, tc.v
		s := complex(0, w)
		den := 1 - u/4 - v/16 + u*v/16
		dden := (.1*u/4 + .3*v/16) - .4*u*v/16
		num := u - v/4 - u*v/4
		dnum := -.1*u + .3*v/4 + .4*u*v/4
		want := num / den
		check := func(label string, got, ref complex128) {
			t.Helper()
			if !(cmplx.Abs(got-ref) < 64*machineEps) {
				t.Errorf("%s w=%g got %v want %v", label, w, got, ref)
			}
		}
		f, df, _ := p.at(s)
		check("polynomial", f, den)
		check("polynomial derivative", df, dden)
		m, ok := det.model(0, w)
		if !ok {
			t.Fatal("determinant")
		}
		check("det", m.f, den)
		check("det derivative", m.df, 1i*dden)
		m, ok = det.model(1, w)
		if !ok {
			t.Fatal("characteristic")
		}
		check("chi", m.f/(s+2), den/(u*v))
		check("loop", e.loopDet(s, e.d22Complex()), den)
		g := r.sample(w)
		if !g.regular {
			t.Fatal("singular response")
		}
		check("response", g.g[0], want)
		check("response derivative", g.g1[0], 1i*(dnum-want*dden)/den)
		if err := eval(pointAt(s), dst); err != nil {
			t.Fatal(err)
		}
		check("point", dst[0], want)
		if !ddEval.lftInto(pointAt(s), dst) {
			t.Fatal("double-double response")
		}
		check("double-double", dst[0], want)
	}
}
