package controlsys

import (
	"math/big"

	"plantcontrol.org/v1/gonum/blas/blas64"
)

func stripCommonTwos(p []*big.Int) {
	shift := ^uint(0)
	for _, v := range p {
		if v.Sign() != 0 {
			shift = min(shift, v.TrailingZeroBits())
		}
		if shift == 0 {
			return
		}
	}
	if shift != ^uint(0) {
		for _, v := range p {
			v.Rsh(v, shift)
		}
	}
}

// tarjanBlocks returns the strongly connected components of the graph with
// an edge k → l when A[k,l] ≠ 0 (x_l drives x_k), each emitted after every
// component it depends on.
func tarjanBlocks(a blas64.General, n int) [][]int {
	index := make([]int, n)
	low := make([]int, n)
	onStack := make([]bool, n)
	for i := range index {
		index[i] = -1
	}
	var stack []int
	var blocks [][]int
	next := 0
	type frame struct{ v, l int }
	for root := range n {
		if index[root] >= 0 {
			continue
		}
		call := []frame{{root, 0}}
		index[root], low[root] = next, next
		next++
		stack = append(stack, root)
		onStack[root] = true
		for len(call) > 0 {
			f := &call[len(call)-1]
			v := f.v
			if f.l < n {
				l := f.l
				f.l++
				if l == v || a.Data[v*a.Stride+l] == 0 {
					continue
				}
				if index[l] < 0 {
					index[l], low[l] = next, next
					next++
					stack = append(stack, l)
					onStack[l] = true
					call = append(call, frame{l, 0})
				} else if onStack[l] {
					low[v] = min(low[v], index[l])
				}
				continue
			}
			call = call[:len(call)-1]
			if len(call) > 0 {
				u := call[len(call)-1].v
				low[u] = min(low[u], low[v])
			}
			if low[v] == index[v] {
				var blk []int
				for {
					x := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					onStack[x] = false
					blk = append(blk, x)
					if x == v {
						break
					}
				}
				blocks = append(blocks, blk)
			}
		}
	}
	return blocks
}

// structuralClosure grows set to every state driven by a member through a
// nonzero A entry (A[i,k] ≠ 0: x_k drives x_i), or with reverse to every
// state driving a member.
func structuralClosure(a blas64.General, set []bool, reverse bool) {
	n := len(set)
	for changed := true; changed; {
		changed = false
		for i := range n {
			if set[i] {
				continue
			}
			for k := range n {
				v := a.Data[i*a.Stride+k]
				if reverse {
					v = a.Data[k*a.Stride+i]
				}
				if set[k] && v != 0 {
					set[i] = true
					changed = true
					break
				}
			}
		}
	}
}
