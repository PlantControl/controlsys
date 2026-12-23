package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestQZSelectedSubspaceKeepsWholeBlocks(t *testing.T) {
	const n = 3
	stable := func(ar, ai, be float64) bool { return math.Hypot(ar, ai) < math.Abs(be) }
	for _, tc := range []struct {
		name string
		a, b []float64
	}{
		{"seed709",
			[]float64{-0.6970538713924908, -0.5155033475846109, -1.112578390514361, -1.5042124070577358, -0.5349632038861207, 0.2243246898039345, 0.747304012351684, 0.03480333120985979, 0.5861523809465896},
			[]float64{1.5598683233497532, 0.18805930540255408, 1.3707770392092375, 0.8438956249048745, 0.016842033595826783, -0.5362886280228087, -1.297605667136212, 0.7845229825598781, -0.6600085611664092}},
		{"seed118",
			[]float64{-0.6212960735906756, 0.6661825249506139, -0.5128632776129598, -0.9223442669021575, 0.47438787415445166, -0.5577645043476992, 1.0612219985985476, 0.9924835182363174, -0.0025435145691916072},
			[]float64{-0.033535948344106226, 0.5064554523481442, -2.1856831521564044, 0.8243744447579577, -0.2526121402383622, 0.03700261291314144, -0.46314545978564964, -0.7407276555827833, -0.8736404865965293}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ar, ai, be := make([]float64, n), make([]float64, n), make([]float64, n)
			q, z := make([]float64, n*n), make([]float64, n*n)
			s, tmat := append([]float64(nil), tc.a...), append([]float64(nil), tc.b...)
			check := func(name string, dim int, ok bool) {
				if !ok || dim == 0 || dim == n {
					return
				}
				k := dim*n + dim - 1
				if s[k] != 0 || tmat[k] != 0 {
					t.Errorf("%s selected %d inside a block with subdiagonals %g, %g", name, dim, s[k], tmat[k])
				}
			}
			var work []float64
			dim, ok := stableDeflatingQZ(n, s, tmat, tc.a, tc.b, stable, ar, ai, be, z, &work, make([]bool, n))
			check("stableDeflatingQZ", dim, ok)
			a, b := mat.NewDense(n, n, tc.a), mat.NewDense(n, n, tc.b)
			dim, _, ok = orderedQZ(n, a.RawMatrix(), b.RawMatrix(), stable, s, tmat, q, z, ar, ai, be)
			check("orderedQZ", dim, ok)
		})
	}
}
