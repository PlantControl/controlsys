package controlsys

import (
	"math/cmplx"
	"slices"
	"testing"
)

// TestTransferFunctionSISONoiseNumerator pins frozen-sweep cases
// whose TF kept a rounding-level leading numerator coefficient (a far zero
// ~1e10 that Zeros drops), giving RootLocus a far spurious break point or
// the wrong real-axis segments. Each intended model has len(zeros) = n − r
// finite zeros; the TF must have those and the exact breakaway set.
func TestTransferFunctionSISONoiseNumerator(t *testing.T) {
	cases := rlswGenerate()
	for _, i := range []int{36, 142, 184, 274, 529, 725, 968, 1323} {
		c := &cases[i]
		sys, err := c.system()
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.TransferFunction(nil)
		if valueErr(err) != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		num := res.TF.Num[0][0]
		if len(num)-1 != len(c.zeros) {
			t.Errorf("case %d: num %v, want degree %d (zeros %v)", i, num, len(c.zeros), c.zeros)
			continue
		}
		roots, err := Poly(num).Roots()
		if err != nil {
			t.Fatal(err)
		}
		for _, z := range c.zeros {
			if !slices.ContainsFunc(roots, func(x complex128) bool { return cmplx.Abs(x-z) <= 1e-6*max(cmplx.Abs(z), 1) }) {
				t.Errorf("case %d: num roots %v miss intended zero %v", i, roots, z)
			}
		}
	}
}
