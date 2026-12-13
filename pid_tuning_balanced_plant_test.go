package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pidTuningBalancedPlant applies DGEBAL's power-of-two similarity only
// beyond geevBignum and only where every entry scales exactly.
func TestPidTuningBalancedPlantExactSimilarity(t *testing.T) {
	sys := pidGradedZeroRefusal3.system(t)
	bal := pidTuningBalancedPlant(sys)
	if bal == sys {
		t.Fatal("graded plant not balanced")
	}
	if big := maxAbsEntry(bal.A); big > geevBignum {
		t.Fatalf("balanced max |a| = %g, want <= 2^459", big)
	}
	n, _, _ := sys.Dims()
	e := make([]int, n)
	for i := range n {
		_, eb := math.Frexp(bal.B.At(i, 0))
		_, es := math.Frexp(sys.B.At(i, 0))
		e[i] = es - eb
		if math.Ldexp(bal.B.At(i, 0), e[i]) != sys.B.At(i, 0) || math.Ldexp(bal.C.At(0, i), -e[i]) != sys.C.At(0, i) {
			t.Fatalf("state %d: B, C not scaled by 2^%d", i, -e[i])
		}
	}
	for i := range n {
		for j := range n {
			if math.Ldexp(bal.A.At(i, j), e[i]-e[j]) != sys.A.At(i, j) {
				t.Fatalf("A[%d,%d] not the similarity", i, j)
			}
		}
	}
	if bal.D.At(0, 0) != sys.D.At(0, 0) {
		t.Fatal("D changed")
	}

	delayed := sys.Copy()
	delayed.LFT = &LFTDelay{Tau: []float64{0.5}, B2: mat.DenseCopyOf(sys.B), C2: mat.DenseCopyOf(sys.C),
		D12: mat.NewDense(1, 1, nil), D21: mat.NewDense(1, 1, nil), D22: mat.NewDense(1, 1, nil)}
	balDelayed := pidTuningBalancedPlant(delayed)
	if balDelayed == delayed || balDelayed.LFT == nil {
		t.Fatal("internal-delay graded plant not balanced")
	}
	for i := range n {
		if math.Ldexp(balDelayed.LFT.B2.At(i, 0), e[i]) != sys.B.At(i, 0) || math.Ldexp(balDelayed.LFT.C2.At(0, i), -e[i]) != sys.C.At(0, i) {
			t.Fatalf("state %d: B2, C2 not scaled with B, C", i)
		}
	}

	ev := make([]float64, n*n)
	for i := range n {
		ev[i*n+i] = 1
	}
	ev[1] = 0.5
	desc, err := NewDescriptor(sys.A, sys.B, sys.C, sys.D, mat.NewDense(n, n, ev), 0)
	if err != nil {
		t.Fatal(err)
	}
	if pidTuningBalancedPlant(desc) != desc {
		t.Fatal("descriptor plant rebalanced")
	}

	plain, err := New(mat.NewDense(2, 2, []float64{-1, 0x1p40, -0x1p-40, -4}), mat.NewDense(2, 1, []float64{1, 0}), mat.NewDense(1, 2, []float64{0, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if pidTuningBalancedPlant(plain) != plain {
		t.Fatal("plant within xGEEV's range rebalanced")
	}

	lossy := sys.Copy()
	k := -1
	for i := range n {
		if e[i] < 0 && (k < 0 || e[i] < e[k]) {
			k = i
		}
	}
	if k < 0 {
		t.Fatal("no state scaled up")
	}
	lossy.C.Set(0, k, math.Ldexp(0x1.0000000000001p0, -1032-e[k]))
	if pidTuningBalancedPlant(lossy) != lossy {
		t.Fatal("inexact scaling applied")
	}
}
