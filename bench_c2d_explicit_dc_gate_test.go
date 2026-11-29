package controlsys

import (
	"testing"
)

// BenchmarkC2DExplicitDCGate times C2D of frozen explicit rows of the
// SJ4EWW census, which carries the DC gate, and the gate alone on the
// converted model (reference DCGain and the result's DC).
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
