package controlsys

import (
	"errors"
	"runtime"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Nyquist counts RHP poles and indents its contour from the eigenvalues of A
// as stored (timeResponsePoles), not the balance-first Poles (IHNWBO).
func TestNyquistBeyondRangeStoredPoles(t *testing.T) {
	t.Run("graded-2x2-no-wrong-count", func(t *testing.T) {
		sys, err := New(
			mat.NewDense(2, 2, []float64{-0x1.24e376a134affp+48, -0x1.7bcbd64bf3379p+864, -0x1.7bcbd64bf337dp-774, -0x1.ec7de30c3dd5p+42}),
			mat.NewDense(2, 1, []float64{-0x1.5be939ad3056fp+659, -0x1.c32536ccb1eb6p-163}),
			mat.NewDense(1, 2, []float64{0x1.cc6dbce4f789fp-610, -0x1.493572ca6e488p+211}),
			mat.NewDense(1, 1, []float64{-0x1.480271866bfe4p-01}), 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.Nyquist(nil, 0)
		if err == nil && res.RHPPoles != 1 {
			t.Fatalf("Nyquist RHPPoles = %d with nil error, exact count 1", res.RHPPoles)
		}
	})
	t.Run("time-scaled-5x5-kept", func(t *testing.T) {
		sys, err := New(
			mat.NewDense(5, 5, []float64{
				-0x1.13dd23382cd15p+654, -0x1.e14314649e11p+654, 0x1.2be77ca55dc3ap+650, -0x1.1469a81722265p+654, -0x1.8bb0fd9ae2232p+652,
				0x1.b2a07cd03d2ddp+651, -0x1.214344a817bd5p+653, 0x1.0dedb01a8a1d4p+652, -0x1.de022bdeaf49fp+654, 0x1.292ecc4dcab15p+651,
				0x1.008753d573385p+654, -0x1.71981b4a6b8a9p+654, -0x1.0faae90cfe47ep+654, -0x1.197e5f4578482p+656, -0x1.0f4faceabe485p+654,
				-0x1.1a0a62ac82869p+652, -0x1.687d6d3b0686ep+654, -0x1.1c7fa6b581e17p+651, -0x1.8d22410dd61b7p+655, 0x1.a4bec012ea49ap+651,
				0x1.46ca4a47ba7e4p+653, -0x1.776b8bca2b842p+653, -0x1.c39a32370ab02p+653, -0x1.4f6749e20d487p+653, -0x1.aa3e1bfadaf92p+654,
			}),
			mat.NewDense(5, 1, []float64{-0x1.4ba30dbc02389p+548, -0x1.8348e393d4835p+548, -0x1.a8afd87d1e844p+548, 0x1.7425f28b907ccp+549, -0x1.e6463962de072p+549}),
			mat.NewDense(1, 5, []float64{0x1.6d9d9c2087d02p+105, 0x1.758f6a875aa95p+107, 0x1.d0135d18f7831p+107, -0x1.47ac9e6d76d49p+109, 0x1.fdd50ce3a25b9p+106}),
			mat.NewDense(1, 1, []float64{0}), 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.Nyquist(nil, 0)
		if err != nil && runtime.GOARCH == "amd64" && errors.Is(err, ErrSingularTransform) {
			t.Skipf("Nyquist: %v (amd64 mat.Eigen poles of this A)", err)
		}
		if err != nil {
			t.Fatalf("Nyquist: %v", err)
		}
		if res.RHPPoles != 0 || res.Encirclements != 1 {
			t.Fatalf("Nyquist RHPPoles=%d Encirclements=%d, want 0 and 1 as the unscaled twin", res.RHPPoles, res.Encirclements)
		}
	})
}
