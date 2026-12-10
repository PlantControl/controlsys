package controlsys

import (
	"context"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TunePID's DC and integrator signs and Pidtune's zero-at-integrator test
// read the eigenvalues of A as stored (timeResponsePoles), not the
// balance-first Poles (IHNWBO). The plants are graded similarity twins of
// fz census plants (dc-sign fz/12571 gradR, integrator-sign fz/2760 gradR,
// zero-at-integrator fz/14252 grad); the PI designs are exactly stable with
// PM 61–63°.
func TestTunePIDBeyondRangeStoredPoles(t *testing.T) {
	cases := []struct {
		name       string
		n          int
		a, b, c, d []float64
	}{
		{"dc-sign", 5,
			[]float64{-0x1.053651b347954p+17, -0x1.3d5f27abe429dp-573, 0x1.301aade8911cap-471, 0x1.611d3ee69673ep-398, -0x1.b403be4598927p+239, 0x1.574b59aa941bdp+605, 0x1.9f52a5baef0fdp+15, -0x1.8f1bbb0ecadedp+117, -0x1.cee0b7e01adb9p+190, 0x1.1dc60d9d4ba08p+828, -0x1.d57eebd26163ap+503, -0x1.1e078e6465b8cp-86, 0x1.118c5e8ccffb4p+16, 0x1.3de2bcf21c574p+89, -0x1.8883f830d225fp+726, -0x1.5386b62f56bf9p+404, -0x1.9db27461eef66p-186, 0x1.c51c6510e77d2p-84, 0x1.65d85e90fd3f6p-10, -0x1.2e1a90b02e5b4p+627, 0x1.987ed3c9dc4eap-234, 0x1.f1bb9eb196717p-824, -0x1.1093954fd310fp-721, -0x1.8fdae67b14b47p-648, 0x1.779f36abbb3f3p-11},
			[]float64{-0x1.c70385196a53cp-187, -0x1.f42ffb31e6e4ep+408, -0x1.de524cca020a6p+305, 0x1.743cab5f8f06dp+231, 0x1.b64e813f7e6a6p-405},
			[]float64{0x1.19cad07eba302p+166, -0x1.7c8ec13ae1efbp-425, -0x1.1dda5a2ab48ecp-326, 0x1.93a93449e44d3p-248, -0x1.c288c59f3f4ebp+387},
			[]float64{-0x1.55a6e837610d9p-05}},
		{"integrator-sign", 4,
			[]float64{0x1.05cd53676ceb5p+16, 0x1.48b6ff081df3p+48, 0x1.81e48ecbbe928p-62, -0x1.7247aa63e2d7cp+696, -0x1.5eaa06336150fp-17, -0x1.b849edde0d73cp+15, -0x1.026febbfdd0b9p-94, 0x1.ed1be3922c1afp+663, -0x1.3c3ae0f9ef26ap+92, -0x1.8d0dc2f511c6ep+124, -0x1.d21e6ec7f0669p+14, 0x1.be17928e316d3p+772, -0x1.1311c6fa5258dp-666, -0x1.595f87ee98ebp-634, -0x1.9572e20195605p-744, 0x1.2b5d092e887e3p+14},
			[]float64{-0x1.2cdef419562b4p+491, -0x1.dfa837b9d7241p+459, 0x1.620b3ce049a3bp+564, 0x1.f7556c33c8f15p-191},
			[]float64{-0x1.3cf46cf34c5d6p-513, 0x1.c99ca591438c5p-479, -0x1.b149873ca74dp-588, -0x1.3d88dfb913a61p+171},
			[]float64{0x1.a3303458a824dp+00}},
		{"zero-at-integrator", 4,
			[]float64{-0x1.9217813d08534p+13, -0x1.78dc3c006a76cp-778, -0x1.538d59a9dca9bp-100, -0x1.8a341c3116322p+162, -0x1.3bef5c902066fp+806, -0x1.281c20ea5bdbbp+15, -0x1.0acbb9d55e145p+693, -0x1.35be7db435d3fp+955, -0x1.7d67b30af3449p+127, -0x1.6578be839025ep-664, -0x1.42153b1485ebdp+14, -0x1.75fc413bb5eb8p+276, 0x1.27063a8c22d8fp-134, 0x1.1482e88683567p-925, 0x1.f24664c322076p-248, 0x1.213f96d2b8793p+15},
			[]float64{-0x1.fc66d51f5288fp-248, -0x1.84c44e73064dbp+544, 0x1.946832763397ap-132, 0x1.9abd7f02e0d6fp-394},
			[]float64{0x1.11e047f6a6a2ap+176, 0x1.f5b2495a01397p-618, -0x1.b411bef7e2958p+60, 0x1.f1ae851dce702p+318},
			[]float64{0x1.06bea90a7e272p-54}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sys, err := New(mat.NewDense(tc.n, tc.n, tc.a), mat.NewDense(tc.n, 1, tc.b),
				mat.NewDense(1, tc.n, tc.c), mat.NewDense(1, 1, tc.d), 0)
			if err != nil {
				t.Fatal(err)
			}
			res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{})
			if err != nil {
				t.Fatalf("TunePID: %v", err)
			}
			pm := res.Evidence.AchievedPhaseMargin
			if pm < 57 || pm > 66 {
				t.Fatalf("TunePID phase margin %v, want 63 as the unscaled twin", pm)
			}
		})
	}
}

// Pidtune's zero-at-integrator test compares legacy poles with zeros from
// the same legacy eigenvalues: mixed with balance-first zeros it reported a
// zero at the integrator on this graded twin of nse-rot/283 (IHNWBO).
func TestPidtuneBeyondRangeZeroAtIntegrator(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.597ed2c9676bdp+49, 0x1.c74af985cf614p-866, 0x1.c74af985cf53ep+954, -0x1.2bfde89dc916bp+40}),
		mat.NewDense(2, 1, []float64{-0x1.ba00e7acff647p-303, 0x1.233c4a2abc82ap+603}),
		mat.NewDense(1, 2, []float64{-0x1.d43c98d6507e2p+350, 0x1.e3d09d2a711b4p-560}),
		mat.NewDense(1, 1, []float64{0x1.759d64e3352b6p-04}), 0)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := Pidtune(sys, PidtunePI, 0, nil)
	if err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if math.Abs(pid.Kp-0.13774132407100453) > 1e-2*0.1377 || math.Abs(pid.Ki-1.0380553193177922) > 1e-2*1.038 {
		t.Fatalf("Pidtune Kp=%v Ki=%v, want the unscaled twin's 0.1377, 1.038", pid.Kp, pid.Ki)
	}
}

// TunePID's integrating-plant crossover reads the legacy poles too: from
// balance-first ones this graded twin of axis-kept/58-unobs (an integrator
// kept beside slow modes) was tuned at the wrong crossover, missed 60°±3°
// and reported a PM floor the unscaled twin meets at 63° (IHNWBO).
func TestTunePIDBeyondRangeIntegratingCrossover(t *testing.T) {
	sys, err := New(
		mat.NewDense(5, 5, []float64{-0x1.3625559da0b9fp+01, -0x1.72039c20b7935p-398, 0x1.89a2662839fb5p+426, 0x1.876c7697ae9f9p+579, 0x1.b94e7fab155bfp-415, 0x1.6a59526aacf08p+394, -0x1.0be82e92c9b03p+01, 0x1.b5e639bd78bdp+824, -0x1.f3e789817de68p+977, 0x1.596e0d63236eep-19, -0x1.35741b3aac90ep-430, 0x1.73011ea17f1dbp-826, -0x1.74f85fd017986p+00, 0x1.62b0e4de33181p+151, -0x1.494be8829f467p-844, 0x1.aa22ee12aedf8p-586, -0x1.20ba3f7ce90a4p-980, 0x1.c505ba30800ffp-156, -0x1.3d334db710c19p+01, 0x1.ba8b14b72ce3ep-999, 0x1.4078c8b5e554bp+413, 0x1.80f47e400b003p+17, -0x1.86a56d5119bacp+841, 0x1.2a707aad95b01p+996, -0x1.110a93cafcac2p-01}),
		mat.NewDense(5, 1, []float64{-0x1.61a313501934ep+102, 0x1.78412c1b74d32p+501, -0x1.f820037b97f91p-325, 0x1.b25d9c772e5fep-477, -0x1.fa6e773c9e12cp+518}),
		mat.NewDense(1, 5, []float64{0x1.a147b87670e6fp-188, -0x1.6d0218575b89p-587, -0x1.06a9d7ef0f07dp+243, 0x1.7c436cdf7162cp+395, 0x1.5d9e081da8d85p-600}),
		mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := TunePID(context.Background(), sys, PidtunePI, PIDTuningOptions{})
	if err != nil {
		t.Fatalf("TunePID: %v", err)
	}
	if pm := res.Evidence.AchievedPhaseMargin; pm < 57 || pm > 63.5 {
		t.Fatalf("TunePID phase margin %v, want 60°±3° as the unscaled twin's 63°", pm)
	}
}
