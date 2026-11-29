package controlsys

import (
	"testing"
)

// BenchmarkC2DExplicitDCGate times C2D of frozen explicit rows of the
// SJ4EWW census, which carries the DC gate, and the gate alone on the
// converted model (reference DCGain and the result's DC). The dt = 1 rows of
// condx/644, condx/221 and mimox/218, condx/1233 FOH and near1/180 fail the
// gate in the caller's coordinates and take the real Schur retry (condx/644
// FOH fails it too).
func BenchmarkC2DExplicitDCGate(b *testing.B) {
	for _, tc := range []struct {
		row    string
		dt     float64
		method C2DMethod
	}{
		{"condx/644", 0.01, C2DMethodZOH},
		{"condx/644", 0.01, C2DMethodFOH},
		{"condx/644", 0.01, C2DMethodTustin},
		{"tri/7/o2", 0.01, C2DMethodZOH},
		{"tri/7/o2", 0.01, C2DMethodTustin},
		{"near1/78", 0.01, C2DMethodZOH},
		{"near1/78", 0.01, C2DMethodTustin},
		{"near1/150", 0.01, C2DMethodZOH},
		{"condx/644", 1, C2DMethodZOH},
		{"condx/644", 1, C2DMethodFOH},
		{"condx/221", 1, C2DMethodZOH},
		{"condx/1233", 0.01, C2DMethodFOH},
		{"near1/180", 1e-4, C2DMethodZOH},
		{"near1/180", 1e-4, C2DMethodFOH},
		{"mimox/218", 1, C2DMethodZOH},
		{"near1/48", 1e-4, C2DMethodTustin},
	} {
		var sys *System
		for _, r := range explicitDCGateRows {
			if r.name == tc.row {
				var err error
				if sys, err = New(r.A, r.B, r.C, r.D, 0); err != nil {
					b.Fatal(err)
				}
			}
		}
		opts := C2DOptions{Method: tc.method}
		name := tc.row + "/" + string(tc.method) + "/" + formatBenchDt(tc.dt)
		b.Run("c2d/"+name, func(b *testing.B) {
			for b.Loop() {
				_, _ = sys.C2D(tc.dt, opts)
			}
		})
		out, _ := sys.C2D(tc.dt, opts)
		if out == nil {
			b.Fatal("no model")
		}
		b.Run("gate/"+name, func(b *testing.B) {
			for b.Loop() {
				_ = newHoldGate(sys).check(out)
			}
		})
	}
}
