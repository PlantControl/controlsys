package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestPIDHiddenModeStability(t *testing.T) {
	// The hidden block survives feedback unchanged. For the unstable
	// blocks det(I-A) or det(-A) is negative in exact arithmetic.
	for _, tc := range []struct {
		name   string
		n      int
		a      []float64
		dt     float64
		stable bool
	}{
		{"unstable discrete", 4, []float64{
			0x1.c654f7dfcac66p+9, -0x1.28e4949ee03a3p+9, -0x1.c6a15880c98b7p+7, -0x1.00540a256e4b6p+11,
			0x1.28a8383979c3ep+3, -0x1.9e4c68281d540p+9, 0x1.65c402eeb0157p+8, -0x1.4c0e0954c9849p+8,
			0x1.34e20a65ada73p+10, -0x1.d4e61527b9cc2p+9, 0x1.cbd7cc8f2d18ap+10, -0x1.c4a2a4a35c670p+8,
			0x1.a7b204aee2edcp+10, -0x1.438503f046e72p+9, 0x1.bee34e1e724b7p+9, -0x1.df79a9e5677f2p+10,
		}, 0.5, false},
		{"unstable continuous", 3, []float64{
			0x1.5fe169a463d38p+19, 0x1.c6bac51f44590p+18, 0x1.2843c6f80a46ap+20,
			-0x1.523fbf99cb217p+18, -0x1.72a6e80b23a37p+18, -0x1.e517af73e79bap+18,
			-0x1.e99b56aeadf6ap+16, 0x1.2dc7fdb91756dp+17, -0x1.4ddb351571aaap+18,
		}, 0, false},
		{"stable discrete", 4, []float64{
			-0x1.5ab770f1413eap+18, 0x1.a41b7eb56d5b1p+18, -0x1.18adf5c0b3aefp+19, 0x1.803c9152dff38p+17,
			-0x1.2ef475b6edc89p+18, 0x1.904aff4b5d315p+18, -0x1.88ebce100862ep+17, 0x1.f1d4592e1f4eep+16,
			0x1.3cb6f1ce26926p+16, -0x1.a0aad06235b8ap+16, 0x1.babc5044c3941p+15, -0x1.08f0883cc143dp+15,
			0x1.29a8ea6810ca6p+18, -0x1.9384de13ae4b9p+18, 0x1.9a03763cb7704p+16, -0x1.b3ab36e44b681p+16,
		}, 0.5, true},
		{"stable continuous", 3, []float64{
			-0x1.0000000000000p-33, -0x1.0000000000000p+0, -0x1.0000000000000p+1,
			0x0.0p+0, -0x1.0000000000000p-18, 0x0.0p+0,
			0x1.0000000000000p+1, -0x1.0000000000000p-1, -0x1.0000000000000p-33,
		}, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, dynamic := range []bool{false, true} {
				n := tc.n
				if dynamic {
					n++
				}
				a := mat.NewDense(n, n, nil)
				for i := range tc.n {
					copy(a.RawRowView(i), tc.a[i*tc.n:(i+1)*tc.n])
				}
				b, c, d := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 1, []float64{1})
				kp := 1.
				if dynamic {
					pole := -1.
					kp = math.Sqrt2
					if tc.dt != 0 {
						pole = .5
						kp = cmplx.Abs(cmplx.Exp(complex(0, tc.dt)) - .5)
					}
					a.Set(tc.n, tc.n, pole)
					b.Set(tc.n, 0, 1)
					c.Set(0, tc.n, 1)
					d.Set(0, 0, 0)
				}
				s, err := New(a, b, c, d, tc.dt)
				if err != nil {
					t.Fatal(err)
				}
				ctl, err := (&PID{Kp: kp, Dt: tc.dt}).explicitSystem()
				if err != nil {
					t.Fatal(err)
				}
				if st, ok := pidTuningExactStable(s, ctl); !ok || st != tc.stable {
					t.Fatalf("dynamic=%t exact stable=%t ok=%t want %t", dynamic, st, ok, tc.stable)
				}
				check := func(api string, has bool, gain float64, err error) {
					t.Helper()
					if !tc.stable {
						if has || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
							t.Errorf("%s dynamic=%t returned controller=%t gain=%g err=%v with unstable hidden states", api, dynamic, has, gain, err)
						}
					} else if !has || err != nil || !(math.Abs(gain-kp) < 1e-12) {
						t.Errorf("%s dynamic=%t got gain=%g err=%v want %g", api, dynamic, gain, err, kp)
					}
				}
				p, err := Pidtune(s, PidtuneP, 1, nil)
				var gain float64
				if p != nil {
					gain = p.Kp
				}
				check("Pidtune", p != nil, gain, err)
				if !dynamic {
					continue
				}
				q, err := TunePID(context.Background(), s, PidtuneP, PIDTuningOptions{CrossoverFrequency: 1})
				gain = 0
				if q != nil && q.Controller != nil {
					gain = q.Controller.Kp
				}
				check("TunePID", q != nil, gain, err)
			}
		})
	}
}
