package controlsys

import (
	"testing"
)

// companionShape returns (A, b, c) of the SISO observable companion
// (observableCompanion(den), b, c) in shape t of companionRowTF: 0 as is,
// 1 reversed (superdiagonal, first column), 2 transposed (superdiagonal,
// last row), 3 both (subdiagonal, first row, as MATLAB tf2ss).
func companionShape(den, b, c []float64, t int) (a, bt, ct []float64) {
	n := len(den) - 1
	ao := observableCompanion(den)
	a, bt, ct = make([]float64, n*n), make([]float64, n), make([]float64, n)
	rev := func(k int) int { return n - 1 - k }
	for i := range n {
		for j := range n {
			switch t {
			case 0:
				a[i*n+j] = ao[i*n+j]
			case 1:
				a[i*n+j] = ao[rev(i)*n+rev(j)]
			case 2:
				a[i*n+j] = ao[j*n+i]
			default:
				a[i*n+j] = ao[rev(j)*n+rev(i)]
			}
		}
		switch t {
		case 0:
			bt[i], ct[i] = b[i], c[i]
		case 1:
			bt[i], ct[i] = b[rev(i)], c[rev(i)]
		case 2:
			bt[i], ct[i] = c[i], b[i]
		default:
			bt[i], ct[i] = c[rev(i)], b[rev(i)]
		}
	}
	return a, bt, ct
}

func BenchmarkTransferFunctionCompanionDense(b *testing.B) {
	den := []float64{1, 0.00075531005859375, 2.2356107365339994e-07, 3.2775782088378946e-11, 2.48872997100772e-15, 9.360271606279925e-20, 1.3795732784857206e-24}
	cs := newObservableMIMO(den, []float64{0, 480, -6.4373016357421875e-06, 0, 0, 0.0126953125}, []float64{-0.5, 0.75, -0.75, 1, -2, 0.25}, 1, 1)
	sys, err := NewFromSlices(cs.n, 1, 1, cs.a, cs.b, cs.c, []float64{0}, 0)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.TransferFunction(nil); err != nil {
			b.Fatal(err)
		}
	}
}
