package controlsys

import (
	"testing"
)

// TransferFunction keeps judging the fold the split falls back to: on the
// unseparable and marginal pencils it returns nil, which the judge
// (descriptorTFVerified) certifies, never the split's error.
func TestTransferFunctionStiffDescriptorUnseparableSplitStaysJudged(t *testing.T) {
	for _, name := range []string{"unseparable4", "unseparable43", "marginal1350"} {
		sys := stiffSplitLiteral(t, name)
		res, err := sys.TransferFunction(nil)
		if err != nil {
			t.Errorf("%s: TransferFunction: %v", name, err)
			continue
		}
		if !descriptorTFVerified(sys, res.TF) {
			t.Errorf("%s: nil TransferFunction the judge does not verify", name)
		}
	}
}
