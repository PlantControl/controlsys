package controlsys

import (
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"runtime"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Explicit stiff upper-triangular A whose slow modes (|λ| < 1e-3·ρ) do not
// lead in one run: the slow-first Schur swap rotated a slow mode past stiff
// rows (coupling ~0.1·|λ|) and put ε·‖b‖ of their B into its Γ, DC up to
// 3.4e-3·T0 off with nil, inside U-1's normwise bar (46DBRP; rows of the
// EJDS3U tri family, census/46dbrp). The swap-free decoupling holds each
// to the rounding of its terms T0 = |D| + Σ|C||A⁻¹B|. Fingerprints (FNV-1a
// of Φ, Γ, C, D float bits) freeze the result per arch.
func TestC2DStiffHoldTriangularOrder(t *testing.T) {
	for _, tc := range []struct {
		name    string
		a, b, c []float64
		d, t0   float64
		fp      map[string]string
	}{
		// tri/46/o0: generated fast-first, interleaved at the root
		// (−4.3e9 counts slow beside ρ = 3.4e13); base 3.4e-3·T0.
		{"fast first", []float64{
			-4.315699830517394e+09, -5.217114205993662e+08, -2.5371312573891366e+08, 1.620909250770119e+08,
			0, -1.39699327738788e+11, -5.16491460372816e+09, -2.571202423809377e+09,
			0, 0, -3.3747020548943895e+13, 4.654584402413669e+12,
			0, 0, 0, -0.16554540730133765},
			[]float64{1.7149523538642883e+08, 2.3809731840554147e+11, 2.5448359821104914e+13, -0.27108200651378594},
			[]float64{-0.21580110205641595, -0.348067633419756, 0.023424809723453066, -1.5357502396149636},
			0.6309603879905276, 3.8111994538436171, map[string]string{
				"arm64/zoh/0.01": "3929d728f73abc70",
				"arm64/foh/0.01": "9e9509f15900f397",
				"arm64/zoh/1":    "94699e6b341ec081",
				"arm64/foh/1":    "f3dc90aa6c6cbcb0",
				"amd64/zoh/0.01": "3929d728f73abc70",
				"amd64/foh/0.01": "7db8c6064ae63182",
				"amd64/zoh/1":    "dc91de28f0e42001",
				"amd64/foh/1":    "f3dc90aa6c6cbcb0",
			}},
		// tri/240/o2: base 2.4e-3·T0.
		{"interleaved", []float64{
			-1.9187790574711512, -0.14065718427031262, -1.4231162101260104,
			0, -8.827778807536744e+13, 1.4038241620556045e+13,
			0, 0, -1.1337043589966282},
			[]float64{1.2048758122291952, -1.686755380028864e+14, 0.932648540013746},
			[]float64{-0.43638110244247463, 0.9094000790768164, 1.2466423365270813},
			-0.24099650250446558, 2.9499108416159565, map[string]string{
				"arm64/zoh/0.01": "efd3eda2ba3e7240",
				"arm64/foh/0.01": "a1c4847b8f92e88b",
				"arm64/zoh/1":    "f98a677f8203ca3c",
				"arm64/foh/1":    "57a2994ac7b69b0e",
				"amd64/zoh/0.01": "2feddcaaf6b12947",
				"amd64/foh/0.01": "914a70df71b55db3",
				"amd64/zoh/1":    "f98a677f8203ca3c",
				"amd64/foh/1":    "57a5f74ac7b9709f",
			}},
		// tri/239/o1: generated slow-first, −2.2e6 and −3.8e7 count slow
		// and trail stiff rows; base 1.7e-9·T0.
		{"slow first", []float64{
			-0.25361989527182277, -0.21741613961765702, -0.951474948625498, -0.35730919481675727, 0.3258809499860134, 0.9113069904920088,
			0, -0.19689859142914024, 0.4051025625431911, 2.179260226556356, -0.5597069211141084, 1.1665189506523548,
			0, 0, -7.644806917940627e+13, 1.2371427180752646e+13, -6.477773523103661e+12, 4.2325880046361147e+12,
			0, 0, 0, -2.1744241471394296e+06, -91013.73927702248, -9249.908819210106,
			0, 0, 0, 0, -9.012265189168263e+10, -1.2551582052848122e+10,
			0, 0, 0, 0, 0, -3.849056718426396e+07},
			[]float64{-0.1287448433725219, 0.027773249397754496, -6.450374269139088e+13, 107090.07881713308, -6.7767630661693085e+10, 6.414657604622239e+07},
			[]float64{-1.3642114572741288, 0.7900326345712629, 1.4868798517913024, 0.8183515515356294, -1.6104222897086236, -0.7587244177656851},
			-0.5556710312983659, 19.777813674712323, map[string]string{
				"arm64/zoh/0.01": "d93d48bb0ad66634",
				"arm64/foh/0.01": "23e6851c2620371f",
				"arm64/zoh/1":    "336262d98d31c8a2",
				"arm64/foh/1":    "06befda113c206c0",
				"amd64/zoh/0.01": "3c1bc9cdb18c0b6d",
				"amd64/foh/0.01": "23e6851c2620371f",
				"amd64/zoh/1":    "b4980b88fb6e02b3",
				"amd64/foh/1":    "d2a3bca29ef34da4",
			}},
	} {
		n := len(tc.b)
		sys, err := New(mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b), mat.NewDense(1, n, tc.c), mat.NewDense(1, 1, []float64{tc.d}), 0)
		if err != nil {
			t.Fatal(err)
		}
		g0, _, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, 0)
		if !ok {
			t.Fatalf("%s: exact DC gain singular", tc.name)
		}
		for _, dt := range []float64{1e-2, 1} {
			for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
				out, err := sys.C2D(dt, C2DOptions{Method: m})
				if err != nil {
					t.Fatalf("%s dt=%g %s: %v", tc.name, dt, m, err)
				}
				h, _, ok := exactDCGainAtNonsingular(nil, out.A, out.B, out.C, out.D, 1)
				if !ok {
					t.Fatalf("%s dt=%g %s: discrete DC gain singular", tc.name, dt, m)
				}
				if rel := math.Abs(h.At(0, 0)-g0.At(0, 0)) / tc.t0; !(rel <= 1e-12) {
					t.Errorf("%s dt=%g %s: DC %.3g·T0 off G(0)", tc.name, dt, m, rel)
				}
				key := fmt.Sprintf("%s/%s/%g", holdFingerprintArch(), m, dt)
				got := holdFingerprint(out.A.RawMatrix().Data, out.B.RawMatrix().Data, out.C.RawMatrix().Data, out.D.RawMatrix().Data)
				if want, ok := tc.fp[key]; ok && got != want {
					t.Errorf("%s %s: fingerprint %s, want %s", tc.name, key, got, want)
				}
			}
		}
	}
}

// Moving the last slow mode ahead of the fast pair mixes an input
// of order 1e12 into the slow row, spoiling both input integrals.
func TestC2DStiffHoldInterleavedComplexPair(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-0.4, 0.3, 0.2, 0.5,
		0, -1e12, 2e12, 1e11,
		0, -2e12, -1e12, -3e11,
		0, 0, 0, -0.7})
	tt, _, ok := realSchur(a)
	if !ok {
		t.Fatal("Schur form failed")
	}
	rho := math.Hypot(1e12, 2e12)
	slow := func(l complex128) bool { return math.Hypot(real(l), imag(l)) < qzLargeRatio*rho }
	if !slowAfterFast(tt, 4, slow) {
		t.Fatal("slow modes lead; the row does not exercise the swap")
	}
	if _, _, _, ok := swapFreeDecoupling(tt, 4, slow); !ok {
		t.Fatal("failed to separate a 2×2 block")
	}
	sys, err := New(a, mat.NewDense(4, 1, []float64{0.6, 1e12, -2e12, 0.9}), mat.NewDense(1, 4, []float64{1, -0.5, 0.3, 0.8}), mat.NewDense(1, 1, []float64{0.1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	// References from the augmented exponential at 144 and 213
	// decimal digits, rounded once after forming the modified FOH.
	for _, tc := range []struct {
		dt          float64
		a, zoh, foh []float64
		feed        float64
	}{
		{0.01, []float64{
			0.9960079893439915, -1.9920159786906927e-14, 1.593612782950482e-13, 0.004475319616148398,
			0, 0, 0, -0.09930244429336521,
			0, 0, 0, -0.0993024442933096,
			0, 0, 0, 0.9930244429332351,
		},
			[]float64{0.002614982833217688, -0.6008968573371019, -0.8008968573371733, 0.008968573371554866},
			[]float64{0.0026298652892603326, -0.0008937256920110754, -0.000893725640010575, 0.008937256480107}, 0.16498640488957522},
		{1, []float64{
			0.6703200460356393, -1.3406400920731023e-14, 1.0725120736570872e-13, 0.26060211336634836,
			0, 0, 0, -0.04965853037916181,
			0, 0, 0, -0.049658530379134,
			0, 0, 0, 0.4965853037914095,
		},
			[]float64{0.35609061487578375, -0.6647247466553634, -0.8647247466553991, 0.6472474665539021},
			[]float64{0.39546630336153266, -0.046547698107175614, -0.04654769810662955, 0.4654769810671606}, 0.622064430742958},
	} {
		for _, mt := range []struct {
			method C2DMethod
			b      []float64
			d      float64
		}{
			{C2DMethodZOH, tc.zoh, .1}, {C2DMethodFOH, tc.foh, tc.feed},
		} {
			out, err := sys.C2D(tc.dt, C2DOptions{Method: mt.method})
			if err != nil && (out == nil || !errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatal(err)
			}
			if !mat.EqualApprox(out.A, mat.NewDense(4, 4, tc.a), 2e-14) ||
				!mat.EqualApprox(out.B, mat.NewDense(4, 1, mt.b), 2e-14) ||
				!(math.Abs(out.D.At(0, 0)-mt.d) <= 2e-14) {
				t.Errorf("%s dt %g: incorrect hold A=%v B=%v D=%g", mt.method, tc.dt, mat.Formatted(out.A), mat.Formatted(out.B), out.D.At(0, 0))
			}
		}
	}
}

// holdFingerprintArch is the key of frozen outputs: the arch, or "" under
// the race detector, whose build does not fuse multiply-adds as the plain
// arm64 build does.
func holdFingerprintArch() string {
	if raceEnabled {
		return ""
	}
	return runtime.GOARCH
}

// holdFingerprint is FNV-1a of the float bits of v.
func holdFingerprint(v ...[]float64) string {
	h := fnv.New64a()
	for _, s := range v {
		for _, x := range s {
			fmt.Fprintf(h, "%x,", math.Float64bits(x))
		}
	}
	return fmt.Sprintf("%016x", h.Sum64())
}
