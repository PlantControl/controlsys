package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// Generated singular-E models with known responses, their finite poles beside
// infinite chains of index 1 to 3 and one pole stiff by up to 1/rel. A result
// without the accuracy warning must be right, and few may carry it.
func TestDescriptorChainFamilies(t *testing.T) {
	const models = 60
	for _, proper := range []bool{true, false} {
		for _, chains := range [][]int{{1}, {1, 1}, {2}, {2, 1}, {3}} {
			for _, rel := range []float64{0, 1e-2, 1e-4, 1e-6} {
				t.Run(fmt.Sprintf("proper=%v/%v/%g", proper, chains, rel), func(t *testing.T) {
					flagged := 0
					for seed := range uint64(models) {
						rng := rand.New(rand.NewPCG(seed, 7))
						sys, oracle, poles := chainDescriptor(t, rng, 1+rng.IntN(4), chains, rel, proper)
						if got, err := sys.Poles(); valueErr(err) != nil || poles != nil && len(got) != len(poles) {
							t.Errorf("seed %d: poles %v, %v, want %v", seed, got, err, poles)
						}
						res, err := sys.TransferFunction(nil)
						if errors.Is(err, ErrAccuracyUnverified) {
							flagged++
							continue
						}
						if err != nil {
							t.Fatalf("seed %d: %v", seed, err)
						}
						for _, s := range []complex128{0.37i, complex(0.5, 3), 30i, 1e3i} {
							g, err := res.TF.Eval(s)
							if err != nil {
								t.Fatal(err)
							}
							want := pencilResponse(t, oracle, s)[0][0]
							if d := cmplx.Abs(g[0][0] - want); !(d <= 1e-4*math.Max(1, cmplx.Abs(want))) {
								t.Errorf("seed %d: G(%v) = %v, want %v", seed, s, g[0][0], want)
							}
						}
					}
					if flagged > models/20 {
						t.Errorf("%d of %d results not verified", flagged, models)
					}
				})
			}
		}
	}
}
