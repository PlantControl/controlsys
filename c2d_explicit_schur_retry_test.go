package controlsys

import (
	"errors"
	"testing"
)

// A hold that overflows returns ErrOverflow without a model, as before the
// retry: stfrx/201 (a pole near 123) by ZOH at dt = 10.
func TestC2DExplicitSchurRetryOverflow(t *testing.T) {
	sys := explicitDCGateSystem(t, "stfrx/201")
	for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
		out, err := sys.C2D(10, C2DOptions{Method: meth})
		if out != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("%s: %v (model %t), want ErrOverflow without a model", meth, err, out != nil)
		}
	}
}
