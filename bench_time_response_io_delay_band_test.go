package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Time responses and C2D of descriptors with an input delay and LU
// cond(E) in the band [1e4, 1e6): hio/108 (certified split of the core)
// and dio/108 (diagonal E, the split does not apply). Step, Impulse and
// Initial on the automatic grid, Lsim at dt 1e-2 and 1, ZOH C2D at dt
// 1e-2.
func BenchmarkTimeResponseIODelayBand(b *testing.B) {
	rows := []struct {
		name     string
		a, bb, c []float64
		d        float64
		e        []float64
		tau      float64
	}{
		{"hio108",
			[]float64{-5.882442446390478e+07, -2.4303883697461882e+08, 3.669466565226447e+07, 3.455781122128817e+06, 1.427789649467781e+07, -2.155717599794357e+06, 1.7362346663066637e+07, 7.173423494591935e+07, -1.083063078035377e+07},
			[]float64{0.33986937504046655, 0.3873269862177917, 0.38349099573074996},
			[]float64{0.010749710324544828, -0.17962130410497573, -0.6056905134914834},
			-0.5483921185349411,
			[]float64{0.274586180878363, -0.05635930122538562, 0.06687811300638216, -0.012915787355503559, 0.15209735073616296, 0.9866787409945827, 0.9328784227359939, -0.22123245629344393, 0.030200422664819766},
			1.02},
		{"dio108",
			[]float64{-1.6954257463732398, -0.39194878363207847, -0.28437760298064024, -0.10126528543708781, -2.2810505510439567, -0.1717322456543967, 0.19229000729608647, -0.43443214853407175, -2.6393122145113584e+08},
			[]float64{-0.11065326001599374, -0.6018492595462339, -0.1952743070170772},
			[]float64{-0.4105533283527685, 0.47319660384019163, 0.08228794557274655},
			0.567475974027386,
			[]float64{1, 0, 0, 0, 1, 0, 0, 0, 3.3256613580355377e-06},
			1.06},
	}
	for _, r := range rows {
		sys, err := NewDescriptor(mat.NewDense(3, 3, r.a), mat.NewDense(3, 1, r.bb), mat.NewDense(1, 3, r.c), mat.NewDense(1, 1, []float64{r.d}), mat.NewDense(3, 3, r.e), 0)
		if err != nil {
			b.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{r.tau}); err != nil {
			b.Fatal(err)
		}
		x0 := mat.NewVecDense(3, []float64{-0.39, 1.03, 0.37})
		lsimIn := func(dt float64) ([]float64, *mat.Dense) {
			t := make([]float64, 201)
			u := mat.NewDense(201, 1, nil)
			for k := range t {
				t[k] = float64(k) * dt
				u.Set(k, 0, 1)
			}
			return t, u
		}
		t2, u2 := lsimIn(1e-2)
		t0, u0 := lsimIn(1)
		for _, bc := range []struct {
			name string
			run  func()
		}{
			{"Step", func() { Step(sys, 0) }},
			{"Impulse", func() { Impulse(sys, 0) }},
			{"Initial", func() { Initial(sys, x0, 0) }},
			{"Lsim/dt1e-2", func() { Lsim(sys, u2, t2, nil) }},
			{"LsimX0/dt1e-2", func() { Lsim(sys, u2, t2, x0) }},
			{"Lsim/dt1", func() { Lsim(sys, u0, t0, nil) }},
			{"C2D/zoh", func() { sys.C2D(1e-2, C2DOptions{}) }},
		} {
			b.Run(r.name+"/"+bc.name, func(b *testing.B) {
				for b.Loop() {
					bc.run()
				}
			})
		}
	}
}
