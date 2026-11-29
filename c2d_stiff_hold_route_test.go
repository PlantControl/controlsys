package controlsys

import (
	"math"
	"runtime"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The swap-free decoupling of the explicit hold is for the caller's
// explicit model's own A only (46DBRP): the descriptor parts, the fold of
// a descriptor with delays, the delay discretization, the delay chain of
// Step and Lsim and the exponential of impulse C2D keep today's swap, and
// a slow-first explicit form keeps its unswapped Sylvester split,
// bitwise (CG3W27). Fingerprints are FNV-1a of the float bits of Φ and Γ
// (Y for Step), frozen from the base per arch: arm64 fuses multiply-adds,
// amd64 does not.
func TestC2DStiffHoldTriangularOrderRouteKept(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{
		-1.9187790574711512, -0.14065718427031262, -1.4231162101260104,
		0, -8.827778807536744e+13, 1.4038241620556045e+13,
		0, 0, -1.1337043589966282})
	b := mat.NewDense(3, 1, []float64{1.2048758122291952, -1.686755380028864e+14, 0.932648540013746})
	c := mat.NewDense(1, 3, []float64{-0.43638110244247463, 0.9094000790768164, 1.2466423365270813})
	d := mat.NewDense(1, 1, []float64{-0.24099650250446558})
	desc, err := NewDescriptor(a, b, c, d, mat.NewDense(3, 3, []float64{2, 0, 0, 0, 2, 0, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	iod, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	iod.InputDelay = []float64{0.015}
	plain, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	lft := plain.Copy()
	if err := lft.SetInternalDelay([]float64{0.05}, mat.NewDense(3, 1, []float64{0.3, -1.1, 0.7}), mat.NewDense(1, 3, nil), mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	// strad2-iod/4 (EJDS3U census): dense descriptor, input delay 0.03,
	// folded to its Schur parts with the delay (stiffDescriptorExplicit).
	strad := struct{ a, b, c, e []float64 }{
		a: []float64{-2.5945510567593795, -0.45960235822961876, 2.941139560638191, 2.559483133710692, 1.301597791997519, 0.9811606296368558, -0.06615131684256648, 2.1627448750700924, -0.24738991784301648, -2.021139870592883, 0.3102054570822114, 1.1829959541858766, -2.848941009865557, 1.5091686323022109, -0.8725090924498735, 0.09961519430539002, -0.3732810856354963, -0.43613743440255226, -3.3794364607493836, -0.290104485799453, -1.240768098449203, 1.8412162459143195, -1.3465536480596176, 2.9179028881693996, 1.469842117536395},
		b: []float64{1.0859703087159795, 0.9809154315752566, 0.2718745075844311, -1.8107321185619336, -2.2532466988592734},
		c: []float64{0.6755025510239562, 1.019277654469658, -0.9104622325353305, 1.0717318384478836, -0.4800425948186212},
		e: []float64{0.11559326891778292, 0.2676208352763723, 0.10591461997497546, -0.0822403675317603, 0.17141645643696604, -0.42385745936344366, -0.5712684091987696, -0.303206988387293, -0.17443121391936056, 0.22997470082527435, -0.07050502512814306, 0.1562231295114514, 0.0017464034004182115, -0.3206705101223268, 0.5643024247990159, 0.2204693794205835, 0.19232838741019323, 0.13594355325952678, 0.21240456869977203, -0.3390801590489852, -0.1313777177728126, -0.42420614937073015, -0.145309076919353, 0.23281599782169496, -0.44615731689122257},
	}
	sd, err := NewDescriptor(mat.NewDense(5, 5, strad.a), mat.NewDense(5, 1, strad.b), mat.NewDense(1, 5, strad.c), mat.NewDense(1, 1, nil), mat.NewDense(5, 5, strad.e), 0)
	if err != nil {
		t.Fatal(err)
	}
	sd.InputDelay = []float64{0.03}
	sdCore := sd.Copy()
	sdCore.InputDelay = nil
	// tri/28/o1 (EJDS3U tri family): the slow modes already lead.
	slowFirst6, err := New(mat.NewDense(6, 6, []float64{
		0.5047626216641654, 0.14069564812428262, -0.09070336709871735, 0.20415107473693705, 0.40315796570348106, 0.8290435640230468,
		0, -8.031929257060433, -1.2116979369365817, 0.5654622850937728, -1.5467458140180381, -0.14773761913966232,
		0, 0, -0.12314721488449541, 0.38678556907733264, -0.00922826243195618, -1.0821514485621329,
		0, 0, 0, -2.188312817258486e+07, 2.725615627689012e+06, -975003.2038206662,
		0, 0, 0, 0, -2.650178446448986e+06, -500660.0323077886,
		0, 0, 0, 0, 0, -2.933625341700324e+06}),
		mat.NewDense(6, 1, []float64{0.621861619917098, 0.4220610955346786, -0.31556681009140886, 2.6845768192059856e+07, 254227.610455111, -880283.1966748754}),
		mat.NewDense(1, 6, []float64{-0.6466653223061494, -0.28881032706790355, -1.6201136757768022, 1.8215773604333096, 1.475643319415712, 0.6770785382849437}),
		mat.NewDense(1, 1, []float64{0.17070847635842135}), 0)
	if err != nil {
		t.Fatal(err)
	}
	// Ill-conditioned E: C2DMap FOH holds the descriptor's parts.
	illE, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-1.9187790574711512, -0.14065718427031262, -1.4231162101260104, 0, -8.827778807536744e+4, 1.4038241620556045e+4, 0, 0, -1.1337043589966282}),
		mat.NewDense(3, 1, []float64{1.2048758122291952, -1.686755380028864e+5, 0.932648540013746}), c, mat.NewDense(1, 1, []float64{-0.24}),
		mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1e-7, 0, 0, 0, 1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	slowFirst, err := New(mat.NewDense(3, 3, []float64{-0.3, 0.5, 0.2, 0, -1, 0.4, 0, 0, -3e12}), mat.NewDense(3, 1, []float64{-0.5, 1, 3e12}), mat.NewDense(1, 3, []float64{-0.7, 1, 0.3}), d, 0)
	if err != nil {
		t.Fatal(err)
	}
	fp := holdFingerprint
	c2d := func(s *System, m C2DMethod) func() (string, error) {
		return func() (string, error) {
			out, err := s.C2D(0.01, C2DOptions{Method: m})
			if out == nil {
				return "", err
			}
			return fp(out.A.RawMatrix().Data, out.B.RawMatrix().Data, out.C.RawMatrix().Data, out.D.RawMatrix().Data), err
		}
	}
	cases := []struct {
		name string
		run  func() (string, error)
		want map[string]string
	}{
		{"descriptor ZOH", c2d(desc, C2DMethodZOH), map[string]string{"arm64": "e0ab0a1bb985e496", "amd64": "0b124f1c70ac51d3"}},
		{"descriptor FOH", c2d(desc, C2DMethodFOH), map[string]string{"arm64": "504377c4bb45b26c", "amd64": "a270c7787b121a9e"}},
		{"input delay ZOH", c2d(iod, C2DMethodZOH), map[string]string{"arm64": "8ec60f7595fe147e", "amd64": "e4a78b4e1aa9048e"}},
		{"input delay FOH", c2d(iod, C2DMethodFOH), map[string]string{"arm64": "b0bc0409a25552c4", "amd64": "0a9511121f2f95b9"}},
		{"impulse", c2d(plain, C2DMethodImpulse), map[string]string{"arm64": "85e64a29cc437f99", "amd64": "b7dcad1d8ce439e8"}},
		{"descriptor with delay ZOH", c2d(sd, C2DMethodZOH), map[string]string{"arm64": "416c5eb482a7977c", "amd64": "e58e0bed2e0dd4e2"}},
		{"descriptor with delay FOH", c2d(sd, C2DMethodFOH), map[string]string{"arm64": "b4cdc6ae7592f9cb", "amd64": "be54c9e880749dcb"}},
		{"slow-first explicit ZOH", c2d(slowFirst, C2DMethodZOH), map[string]string{"arm64": "41610a3d69623e5e", "amd64": "80ff9d57676e230b"}},
		{"slow-first explicit FOH", c2d(slowFirst, C2DMethodFOH), map[string]string{"arm64": "975783b49e426967", "amd64": "df2ae840975c6060"}},
		{"slow-first tri ZOH", c2d(slowFirst6, C2DMethodZOH), map[string]string{"arm64": "48a18376c0a1452d", "amd64": "ba288d71f0964751"}},
		{"ill-conditioned E C2DMap FOH", func() (string, error) {
			out, g, err := illE.C2DMap(0.01, C2DOptions{Method: C2DMethodFOH})
			if out == nil {
				return "", err
			}
			return fp(out.A.RawMatrix().Data, out.B.RawMatrix().Data, g.RawMatrix().Data), err
		}, map[string]string{"arm64": "2fa4fe3d445b5069", "amd64": "2fa4fe3d445b5069"}},
		{"internal delay ZOH", c2d(lft, C2DMethodZOH), map[string]string{"arm64": "d7254a6421778049", "amd64": "ca11fa1d41678db1"}},
		{"internal delay FOH", c2d(lft, C2DMethodFOH), map[string]string{"arm64": "4186b412f5e08d94", "amd64": "4186b412f5e08d94"}},
		{"descriptor C2DMap FOH", func() (string, error) {
			out, g, err := sdCore.C2DMap(0.01, C2DOptions{Method: C2DMethodFOH})
			if out == nil {
				return "", err
			}
			return fp(out.A.RawMatrix().Data, out.B.RawMatrix().Data, g.RawMatrix().Data), err
		}, map[string]string{"arm64": "9c03c8407f6bc395", "amd64": "a746b1c31cf950bd"}},
		{"internal delay Lsim", func() (string, error) {
			tt := make([]float64, 41)
			u := mat.NewDense(41, 1, nil)
			for k := range tt {
				tt[k] = 0.005 * float64(k)
				u.Set(k, 0, math.Sin(float64(k)/3)+0.5)
			}
			r, err := Lsim(lft, u, tt, nil)
			if r == nil {
				return "", err
			}
			return fp(r.Y.RawMatrix().Data), err
		}, map[string]string{"arm64": "c5b738ac5f69532f", "amd64": "2f3ba224e93b81bc"}},
		{"internal delay Step", func() (string, error) {
			r, err := Step(lft, 0)
			if r == nil {
				return "", err
			}
			return fp(r.Y.RawMatrix().Data), err
		}, map[string]string{"arm64": "9881381ff44cf14c", "amd64": "c1249813801a6b05"}},
	}
	for _, tc := range cases {
		got, err := tc.run()
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		want, ok := tc.want[holdFingerprintArch()]
		if !ok {
			t.Skipf("no frozen fingerprint for %s (race %t)", runtime.GOARCH, raceEnabled)
		}
		if got != want {
			t.Errorf("%s: fingerprint %s, want %s (base)", tc.name, got, want)
		}
	}
}
