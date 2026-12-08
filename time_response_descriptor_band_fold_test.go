package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// delayFreeBandResponses runs Step, Impulse, Initial and Lsim (from rest
// and from x0, dt 1e-2) on sys.
func delayFreeBandResponses(sys *System) map[string]func() (*TimeResponse, error) {
	n, _, _ := sys.Dims()
	x0 := onesVec(n)
	tt := makeTimeVector(201, 0.01)
	u := mat.NewDense(len(tt), 1, nil)
	for s := range tt {
		u.Set(s, 0, 1)
	}
	return map[string]func() (*TimeResponse, error){
		"Step":    func() (*TimeResponse, error) { return Step(sys, 0) },
		"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 0) },
		"Initial": func() (*TimeResponse, error) { return Initial(sys, x0, 0) },
		"Lsim":    func() (*TimeResponse, error) { return Lsim(sys, u, tt, nil) },
		"LsimX0":  func() (*TimeResponse, error) { return Lsim(sys, u, tt, x0) },
	}
}

// A delay-free descriptor whose E has an LU condition estimate in the band
// [1e4, 1e6) and whose split does not apply (a diagonal E, which
// equilibration makes well conditioned) returns the LU fold's response
// with an error wrapping ErrAccuracyUnverified from Step, Impulse,
// Initial and Lsim, as at 1e6 or more (T35VTE, C6 of FW6QOL): the fold's
// error follows ε·‖E⁻¹A‖, which cond(E) does not bound. ddf/108 (the
// core of dio/108, cond 3.0e5, ε·‖E⁻¹A‖ = 1.8e-2, line 9.6e-7) was over
// the line with nil before: Step 239×, Impulse 459×, Initial 505×, Lsim at
// dt 1e-2 74×. A band core whose split is certified (hdf/108) and a
// diagonal E below the band stay nil.
func TestTimeResponseDelayFreeBandDescriptorFoldUnverified(t *testing.T) {
	fold := ioDelayFoldRows[0].core(t)
	if sp, ok := stiffDescriptorParts(fold); ok || !sp.foldUncertified {
		t.Fatalf("ddf/108: parts ok %t, fold uncertified %t; want the uncertified fold", ok, sp.foldUncertified)
	}
	for api, f := range delayFreeBandResponses(fold) {
		resp, err := f()
		if !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("ddf/108 %s: err = %v, want ErrAccuracyUnverified", api, err)
		}
		if resp == nil || resp.Y == nil || !allFiniteDense(resp.Y) {
			t.Errorf("ddf/108 %s: no finite response", api)
		}
	}

	low := ioDelayFoldRows[0]
	low.name = "ddf/108 with E₃₃ = 1e-3"
	low.a, low.e = mat.DenseCopyOf(low.a), mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1e-3})
	low.a.Set(2, 2, -1e3)
	for _, r := range []ioDelayBandRow{ioDelayBandCertifiedRow, low} {
		sys := r.core(t)
		if sp, ok := stiffDescriptorParts(sys); !ok && sp.foldUncertified {
			t.Errorf("%s: fold uncertified", r.name)
		}
		for api, f := range delayFreeBandResponses(sys) {
			if resp, err := f(); err != nil || resp == nil {
				t.Errorf("%s %s: response %t, err %v; want nil", r.name, api, resp != nil, err)
			}
		}
	}
}
