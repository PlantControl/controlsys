//go:build (!amd64 && !arm64) || noasm || gccgo || safe

package controlsys

const gonumKernels = "pure-go"
