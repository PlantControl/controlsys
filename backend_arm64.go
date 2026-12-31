//go:build arm64 && !noasm && !gccgo && !safe

package controlsys

// gonumKernels mirrors the build constraint of Gonum's internal/asm/gemm
// NEON kernels.
const gonumKernels = "arm64-asm"
