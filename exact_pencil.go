package controlsys

import (
	"math/big"
)

// exactPencilMaxStates and exactPencilBitBudget cap the exact pencil
// tier's cost: a descriptor of order n gives (n + 1)×(n + 1) bordered
// pencils, each with N² cofactor determinants, so the tier takes n at most
// exactPencilMaxStates and N·(s + 64) at most exactPencilBitBudget, s the
// largest scaled entry's bit length, which bounds the integer size of the
// determinants. Beyond either the float path decides alone.
const (
	exactPencilMaxStates = 11
	exactPencilBitBudget = 4800
)

// exactPencilWithinBudget applies exactWithinBudget-style gates to an N×N
// integer pencil: N at most exactPencilMaxStates + 1 and N·(s+64) at most
// exactPencilBitBudget, s the largest entry's bit length.
func exactPencilWithinBudget(li, mi []*big.Int, N int) bool {
	if N > exactPencilMaxStates+1 {
		return false
	}
	s := 0
	for _, v := range [][]*big.Int{li, mi} {
		for _, x := range v {
			s = max(s, x.BitLen())
		}
	}
	return N*(s+64) <= exactPencilBitBudget
}
