package controlsys

import (
	"context"
	"math/big"
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pidExactPIStable reports whether the PI loop (forward-Euler integrator
// when discrete) of a delay-free SISO descriptor plant is strictly stable on
// the stored data: χ = s·det(sE−A) + (Kp·s+Ki)·N, N = det[sE−A, −B; C, D],
// built from big.Rat determinants at integer points, tested by the Routh
// array (discrete: after z = (1+w)/(1−w)).
func pidExactPIStable(t *testing.T, plant *System, kp, ki float64) bool {
	t.Helper()
	n, _, _ := plant.Dims()
	r := func(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }
	detAt := func(s int64, bordered bool) *big.Rat {
		m := n
		if bordered {
			m++
		}
		M := make([][]*big.Rat, m)
		for i := range m {
			M[i] = make([]*big.Rat, m)
			for j := range m {
				var v *big.Rat
				switch {
				case i < n && j < n:
					e := 0.0
					if plant.E != nil {
						e = plant.E.At(i, j)
					} else if i == j {
						e = 1
					}
					v = new(big.Rat).Sub(new(big.Rat).Mul(big.NewRat(s, 1), r(e)), r(plant.A.At(i, j)))
				case i < n:
					v = new(big.Rat).Neg(r(plant.B.At(i, 0)))
				case j < n:
					v = r(plant.C.At(0, j))
				default:
					v = r(plant.D.At(0, 0))
				}
				M[i][j] = v
			}
		}
		det := big.NewRat(1, 1)
		for k := range m {
			p := -1
			for i := k; i < m; i++ {
				if M[i][k].Sign() != 0 {
					p = i
					break
				}
			}
			if p < 0 {
				return new(big.Rat)
			}
			if p != k {
				M[k], M[p] = M[p], M[k]
				det.Neg(det)
			}
			det.Mul(det, M[k][k])
			for i := k + 1; i < m; i++ {
				f := new(big.Rat).Quo(M[i][k], M[k][k])
				for j := k; j < m; j++ {
					M[i][j].Sub(M[i][j], new(big.Rat).Mul(f, M[k][j]))
				}
			}
		}
		return det
	}
	interp := func(bordered bool) []*big.Rat {
		xs := make([]int64, n+1)
		ys := make([]*big.Rat, n+1)
		for i := range xs {
			xs[i] = int64(i)
			ys[i] = detAt(xs[i], bordered)
		}
		c := make([]*big.Rat, n+1)
		for i := range c {
			c[i] = new(big.Rat)
		}
		for i := range xs {
			num := []*big.Rat{big.NewRat(1, 1)}
			den := big.NewRat(1, 1)
			for j := range xs {
				if j == i {
					continue
				}
				next := make([]*big.Rat, len(num)+1)
				for k := range next {
					next[k] = new(big.Rat)
				}
				for k, v := range num {
					next[k+1].Add(next[k+1], v)
					next[k].Sub(next[k], new(big.Rat).Mul(big.NewRat(xs[j], 1), v))
				}
				num = next
				den.Mul(den, big.NewRat(xs[i]-xs[j], 1))
			}
			for k, v := range num {
				c[k].Add(c[k], new(big.Rat).Quo(new(big.Rat).Mul(ys[i], v), den))
			}
		}
		return c
	}
	den, num := interp(false), interp(true)
	chi := make([]*big.Rat, n+2)
	for i := range chi {
		chi[i] = new(big.Rat)
	}
	dt := plant.Dt
	lin0, lin1 := r(ki), r(kp)
	shift0 := big.NewRat(0, 1)
	if dt > 0 {
		lin0 = new(big.Rat).Sub(new(big.Rat).Mul(r(ki), r(dt)), r(kp))
		shift0 = big.NewRat(-1, 1)
	}
	for k := range den {
		chi[k+1].Add(chi[k+1], den[k])
		chi[k].Add(chi[k], new(big.Rat).Mul(shift0, den[k]))
		chi[k].Add(chi[k], new(big.Rat).Mul(lin0, num[k]))
		chi[k+1].Add(chi[k+1], new(big.Rat).Mul(lin1, num[k]))
	}
	for len(chi) > 1 && chi[len(chi)-1].Sign() == 0 {
		chi = chi[:len(chi)-1]
	}
	if dt > 0 {
		deg := len(chi) - 1
		w := make([]*big.Rat, deg+1)
		for i := range w {
			w[i] = new(big.Rat)
		}
		for k, c := range chi {
			term := []*big.Rat{new(big.Rat).Set(c)}
			mul := func(a, b int64) {
				next := make([]*big.Rat, len(term)+1)
				for i := range next {
					next[i] = new(big.Rat)
				}
				for i, v := range term {
					next[i].Add(next[i], new(big.Rat).Mul(big.NewRat(a, 1), v))
					next[i+1].Add(next[i+1], new(big.Rat).Mul(big.NewRat(b, 1), v))
				}
				term = next
			}
			for range k {
				mul(1, 1)
			}
			for range deg - k {
				mul(1, -1)
			}
			for i, v := range term {
				w[i].Add(w[i], v)
			}
		}
		chi = w
		for len(chi) > 1 && chi[len(chi)-1].Sign() == 0 {
			chi = chi[:len(chi)-1]
		}
	}
	a := make([]*big.Rat, len(chi))
	for i, v := range chi {
		a[len(chi)-1-i] = v
	}
	r0, r1 := []*big.Rat{}, []*big.Rat{}
	for i, v := range a {
		if i%2 == 0 {
			r0 = append(r0, v)
		} else {
			r1 = append(r1, v)
		}
	}
	first := []*big.Rat{a[0]}
	for len(r1) > 0 {
		if r1[0].Sign() == 0 {
			return false
		}
		first = append(first, r1[0])
		next := make([]*big.Rat, 0, len(r0))
		for i := 0; i+1 < len(r0); i++ {
			v := new(big.Rat).Mul(r1[0], r0[i+1])
			if i+1 < len(r1) {
				v.Sub(v, new(big.Rat).Mul(r0[0], r1[i+1]))
			}
			next = append(next, v.Quo(v, r1[0]))
		}
		for len(next) > 0 && next[len(next)-1].Sign() == 0 {
			next = next[:len(next)-1]
		}
		r0, r1 = r1, next
	}
	for _, v := range first {
		if v.Sign() != a[0].Sign() {
			return false
		}
	}
	return len(first) == len(a)
}

func pidDescriptorFromHex(t *testing.T, n int, a, b, c []string, d string, e []string, dt float64) *System {
	t.Helper()
	hx := func(v []string) []float64 {
		out := make([]float64, len(v))
		for i, s := range v {
			x, err := strconv.ParseFloat(s, 64)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = x
		}
		return out
	}
	dv := hx([]string{d})
	sys, err := NewDescriptor(mat.NewDense(n, n, hx(a)), mat.NewDense(n, 1, hx(b)), mat.NewDense(1, n, hx(c)), mat.NewDense(1, 1, dv), mat.NewDense(n, n, hx(e)), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// checkPIDescriptorDesigns asserts that Pidtune and TunePID PI on plant
// return an error or a design whose closed loop is exactly stable.
func checkPIDescriptorDesigns(t *testing.T, name string, plant *System) {
	t.Helper()
	pid, err := Pidtune(plant, PidtunePI, 0, nil)
	if err == nil && !pidExactPIStable(t, plant, pid.Kp, pid.Ki) {
		t.Errorf("%s: Pidtune nil error with Kp=%g Ki=%g, closed loop exactly unstable", name, pid.Kp, pid.Ki)
	}
	res, err := TunePID(context.Background(), plant, PidtunePI, PIDTuningOptions{})
	if err == nil && !pidExactPIStable(t, plant, res.Controller.Kp, res.Controller.Ki) {
		t.Errorf("%s: TunePID nil error with Kp=%g Ki=%g, closed loop exactly unstable", name, res.Controller.Kp, res.Controller.Ki)
	}
}

// Plants are frozen in hex: regenerated draws differ by an ulp across
// architectures, and σ₂(E) sits within a few ulps of the rank floor.

// A near-singular E puts a stiff pole near −4e15 beside an unstable pole
// 0.505 and a zero 0.583; the automatic crossover sits at the stiff pole,
// Ki ≈ 1e16, and a closed-loop root lands on the zero. The descriptor loop's
// float poles carry errors of order one there, so the verdict needs the exact
// pencil (BAGNEY: nsd/31, nsd/71).
func TestPidtuneDescriptorHighGainFiniteRoot(t *testing.T) {
	checkPIDescriptorDesigns(t, "nsd/31", pidDescriptorFromHex(t, 2,
		[]string{"0x1.7ddc0fcc27686p-03", "-0x1.1bba831be8554p-02", "-0x1.697778c4eabadp+00", "-0x1.a2294f528c50dp-03"},
		[]string{"0x1.f5f3b942a8256p-02", "0x1.205681ae551dep+00"},
		[]string{"0x1.a792992e574a8p-04", "0x1.1513dd19fc5d2p-03"},
		"0x1.b29dc123e8a48p-01",
		[]string{"0x1.dd207788967ddp-03", "-0x1.339fe4f719b43p-01", "-0x1.d4d98b127562p-03", "0x1.2e49bb3b7df95p-01"}, 0))
	checkPIDescriptorDesigns(t, "nsd/71", pidDescriptorFromHex(t, 2,
		[]string{"0x1.dff0e83ebec81p-01", "0x1.c660a1052aa37p-03", "0x1.4b80387480449p-01", "-0x1.b819650e5f83fp-04"},
		[]string{"-0x1.79db7062ae73ep-01", "0x1.7782551dde48bp-01"},
		[]string{"-0x1.148d26916d2b9p-01", "0x1.400f11525ffcep-02"},
		"0x1.12fa529e7f52cp-04",
		[]string{"0x1.4b6d2cb6fbe27p-01", "0x1.21a2f1b524c63p+00", "0x1.cbdad930c7e32p-03", "0x1.91df084703367p-02"}, 0))
}

// A discrete plant with an algebraic state and open-loop poles 1.874 and
// −2.021 behind 1e8-scale entries: QZ on the closed-loop pencil misplaces
// both poles inside the unit disk while its eigenvalue error estimate calls
// the verdict decided, so a descriptor loop the float test accepts is
// retested exactly (BAGNEY: sing/kalman-d8/9/3.2.0).
func TestPidtuneDescriptorMisplacedLoopPoles(t *testing.T) {
	sys := pidDescriptorFromHex(t, 6,
		[]string{"-0x1.314a73101b0ecp-01", "0x1.9c4cbd4253436p-19", "-0x1.3112d8e27f64bp-04", "0x0p+00", "0x0p+00", "0x0p+00",
			"-0x1.65153e93f02f3p+13", "-0x1.abc4b1d929c5fp-04", "-0x1.f37c4b1193dd5p+11", "0x0p+00", "0x0p+00", "0x1.3fcb7870c2d6ep-32",
			"0x1.bd645fb308c6dp-01", "0x1.372d31ff848e1p-18", "0x1.8776d7b00e4c8p-04", "0x0p+00", "0x0p+00", "0x0p+00",
			"-0x1.fa9fe87a2afd5p+17", "-0x1.1e86ac1ef041ep-02", "0x1.360601ace23b1p+16", "0x1.9c4f99e5ce73dp+00", "-0x1.1267fdf99d61dp+27", "0x0p+00",
			"-0x1.00a60a73f35b6p-16", "0x1.07914c6fe6fcbp-27", "0x1.39d1fe0bb5634p-15", "-0x1.c9398108259bbp-28", "-0x1.c1d969d817771p+00", "0x0p+00",
			"0x0p+00", "0x0p+00", "0x1.4p-01", "0x0p+00", "0x0p+00", "-0x1p+00"},
		[]string{"0x1.0b465cb5fb7b3p+13", "0x1.492b5c9b73e65p+29", "-0x1.b9b2f74a8340dp+11", "0x1.3365a923f8954p+32", "-0x1.40ec20e1a6de8p+01", "-0x1p-01"},
		[]string{"-0x1.7eafada88c5fdp+25", "0x1.8fdd51c22fd46p+09", "0x1.be02ea124a3b2p+24", "0x0p+00", "0x0p+00", "0x1p+01"},
		"0x0p+00",
		[]string{"0x1p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
			"0x0p+00", "0x1p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
			"0x0p+00", "0x0p+00", "0x1p+00", "0x0p+00", "0x0p+00", "0x0p+00",
			"0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00", "0x0p+00", "0x0p+00",
			"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00", "0x0p+00",
			"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00"},
		0x1.999999999999ap-04)
	checkPIDescriptorDesigns(t, "sing/kalman-d8", sys)
}

// The rank-floor witness (BAGNEY ruling 2026-12-10, VD7USZ): a loop
// unstable on the stored pencil only through E's near-infinite mode is
// stable for the model within E's rank floor n·ulp(σ₁) when a witness E
// there, singular along E's near-null direction, stabilizes it. nsd/20
// (σ₂(E) ≈ 0.27 floors) is accepted and Pidtune keeps its design; nsd/52
// (σ₂(E) ≈ 1.4 floors) is beyond the floor, so the same far mode is a
// finite closed-loop root and Pidtune must refuse that design.
func TestPidtuneDescriptorRankFloorWitness(t *testing.T) {
	within := pidDescriptorFromHex(t, 2,
		[]string{"0x1.6820b1d778cc5p-01", "0x1.78d5822c3fe79p-01", "-0x1.098c6f084a1fcp-03", "-0x1.413e970ba1503p-03"},
		[]string{"-0x1.67cd0eb65f43p-01", "0x1.2494fd7300258p-02"},
		[]string{"0x1.3e6d8a9fdfab3p-08", "0x1.47a936cbfb08cp-01"},
		"0x1.d484149419be4p-02",
		[]string{"0x1.36e05aa489f76p-01", "-0x1.7cf8e2a9831e3p-01", "-0x1.87c40960c33d3p-03", "0x1.e019b28f25b5cp-03"}, 0)
	beyond := pidDescriptorFromHex(t, 2,
		[]string{"0x1.5746b08a2b4fp-03", "0x1.3d2aa8ed6ddc3p-04", "0x1.f448f539c6d1bp-03", "0x1.515abbda769b8p-11"},
		[]string{"-0x1.b41d6c96f74a8p-01", "0x1.fa84c8ad95c88p-03"},
		[]string{"0x1.c68b884d39082p-01", "0x1.18e92b3797c7ap-01"},
		"0x1.20a77e26126f4p+00",
		[]string{"0x1.abe29013bd0e1p-04", "-0x1.6d84a0c420a53p-01", "-0x1.1be31386c4356p-04", "0x1.e5047404291cbp-02"}, 0)
	for _, c := range []struct {
		name   string
		sys    *System
		kp, ki float64
		want   bool
	}{
		{"nsd/20 within", within, 0x1.2ab534f4dafdp-01, 0x1.1a470d34d6e14p-01, true},
		{"nsd/52 beyond", beyond, 0.004029586082838096, 0.014735354177574343, false},
	} {
		if pidExactPIStable(t, c.sys, c.kp, c.ki) {
			t.Fatalf("%s: stored loop exactly stable; the far mode no longer tests the witness", c.name)
		}
		cs, err := (&PID{Kp: c.kp, Ki: c.ki}).System()
		if err != nil {
			t.Fatal(err)
		}
		if stable, ok := pidTuningExactStable(c.sys, cs); stable != c.want || !ok {
			t.Errorf("%s: exact pencil test %v,%v, want %v,true", c.name, stable, ok, c.want)
		}
		pid, err := Pidtune(c.sys, PidtunePI, 0, nil)
		switch {
		case c.want && err != nil:
			t.Errorf("%s: Pidtune: %v, want a design", c.name, err)
		case !c.want && err == nil && !pidExactPIStable(t, c.sys, pid.Kp, pid.Ki):
			t.Errorf("%s: Pidtune nil error with Kp=%g Ki=%g, closed loop unstable beyond the rank floor", c.name, pid.Kp, pid.Ki)
		}
	}
}
