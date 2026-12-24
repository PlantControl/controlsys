package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// oracleStrictlyProper is the 320-bit C(sI−A)⁻¹B of sys at s, row-major
// p×m; nil at a pole.
func oracleStrictlyProper(sys *System, s complex128) []stepOracleComplex {
	o := newStepOraclePencil(sys)
	out := make([]stepOracleComplex, o.p*o.m)
	if o.n == 0 {
		for i := range out {
			out[i] = stepOracleComplex{stepOracleFloat(0), stepOracleFloat(0)}
		}
		return out
	}
	xr, xi := o.solveShifted(stepOracleComplex{stepOracleFloat(real(s)), stepOracleFloat(imag(s))}, o.b)
	if xr == nil {
		return nil
	}
	for i := range o.p {
		for j := range o.m {
			r, q := stepOracleFloat(0), stepOracleFloat(0)
			for k := range o.n {
				r.Add(r, stepOracleNew().Mul(o.c[i][k], xr[k][j]))
				q.Add(q, stepOracleNew().Mul(o.c[i][k], xi[k][j]))
			}
			out[i*o.m+j] = stepOracleComplex{r, q}
		}
	}
	return out
}

// oracleDist is |a − b| for 320-bit values, b as stored.
func oracleDist(a, b stepOracleComplex) float64 {
	re, im := stepOracleNew().Sub(a.re, b.re), stepOracleNew().Sub(a.im, b.im)
	v := stepOracleNew().Add(stepOracleNew().Mul(re, re), stepOracleNew().Mul(im, im))
	f, _ := v.Float64()
	return math.Sqrt(f)
}

func oracleOf(z complex128) stepOracleComplex {
	return stepOracleComplex{stepOracleFloat(real(z)), stepOracleFloat(imag(z))}
}

// oracleTerms is, per entry of oracleStrictlyProper at s, the own-terms
// scale Σ_l |C_il||X_lj|, X = (sI−A)⁻¹B, at 320 bits; nil at a pole.
func oracleTerms(sys *System, s complex128) []float64 {
	o := newStepOraclePencil(sys)
	out := make([]float64, o.p*o.m)
	if o.n == 0 {
		return out
	}
	xr, xi := o.solveShifted(oracleOf(s), o.b)
	if xr == nil {
		return nil
	}
	for i := range o.p {
		for j := range o.m {
			t := stepOracleFloat(0)
			for k := range o.n {
				x := stepOracleNew().Add(stepOracleNew().Mul(xr[k][j], xr[k][j]), stepOracleNew().Mul(xi[k][j], xi[k][j]))
				t.Add(t, stepOracleNew().Mul(stepOracleNew().Abs(o.c[i][k]), stepOracleNew().Sqrt(x)))
			}
			out[i*o.m+j], _ = t.Float64()
		}
	}
	return out
}

// axisPoleDisks returns the disks around the poles of sys within rounding of
// the frequency axis inside which a rounding-level move of the pole changes
// the response by more than tol, none when it would also hold a pole off the
// axis.
func axisPoleDisks(sys *System, tol float64) poleWindows {
	var w poleWindows
	evals, beta, ok := eigenRoundingBounds(sys.A)
	if !ok {
		return w
	}
	rho := float64(len(evals)) * eps() * mat.Norm(sys.A, 2)
	for i, ev := range evals {
		foot := complex(0, imag(ev))
		if sys.Dt != 0 {
			if foot = 1; ev != 0 {
				foot = ev / complex(cmplx.Abs(ev), 0)
			}
		}
		b := min(4*float64(len(evals))*beta[i], 2*rho)
		b += float64(len(evals)) * eps() * cmplx.Abs(foot)
		hidesPole := false
		for j, o := range evals {
			off := math.Abs(real(o))
			if sys.Dt != 0 {
				off = math.Abs(cmplx.Abs(o) - 1)
			}
			hidesPole = hidesPole || off > beta[j] && j != i && cmplx.Abs(o-foot) <= 2*b/tol
		}
		if cmplx.Abs(ev-foot) <= b && !hidesPole {
			w.centre, w.radius = append(w.centre, foot), append(w.radius, 2*b/tol)
		}
	}
	return w
}

// contractSweep is the largest exact |G_ij − R_ij|/(tol·max(scale,
// terms_ij)) of Reduce's contract over a dense axis sweep (8 points a
// decade, θ from 1e-16 to π on the unit circle, |s| from 1e-20 to 1e3
// times the largest |λ| on the imaginary axis, and the band's probes of
// sys) outside axisPoleDisks, with the point it is at;
// scale is the larger exact |G|, |R| of the point.
func contractSweep(sys, red *System, tol float64) (float64, complex128) {
	pts, ok := axisProbes(sys, red, nil, tol)
	evals, _, okG := eigenRoundingBounds(sys.A)
	if !ok || !okG {
		return math.Inf(1), 0
	}
	win := axisPoleDisks(sys, tol)
	if sys.Dt != 0 {
		for e := -16.0; e < math.Log10(math.Pi); e += 0.125 {
			pts = append(pts, cmplx.Rect(1, math.Pow(10, e)))
		}
		pts = append(pts, 1, -1)
	} else {
		hi := 1.0
		for _, ev := range evals {
			hi = math.Max(hi, cmplx.Abs(ev))
		}
		for e := -20.0; e <= 3; e += 0.125 {
			pts = append(pts, complex(0, hi*math.Pow(10, e)))
		}
		pts = append(pts, 0)
	}
	worst, at := 0.0, complex128(0)
	for _, s := range pts {
		if win.contain(s) {
			continue
		}
		g, r, tg := oracleStrictlyProper(sys, s), oracleStrictlyProper(red, s), oracleTerms(sys, s)
		if g == nil || r == nil || tg == nil {
			continue
		}
		scale := 0.0
		for i := range g {
			scale = math.Max(scale, math.Max(oracleDist(g[i], oracleOf(0)), oracleDist(r[i], oracleOf(0))))
		}
		for i := range g {
			if d := oracleDist(g[i], r[i]) / (tol * math.Max(scale, tg[i])); d > worst {
				worst, at = d, s
			}
		}
	}
	return worst, at
}

// bandStaircaseCut is the staircase cut of sys under opts with the
// structural pre-pass skipped, and its removed stage blocks.
func bandStaircaseCut(t *testing.T, sys *System, opts *ReduceOpts) (*System, []*mat.Dense) {
	t.Helper()
	cut, removed, err := reduceByStaircase(sys, newRealizationTransformPolicy(sys), opts, true, -1)
	if err != nil {
		t.Fatal(err)
	}
	return cut.Sys, removed
}

// bandLiteral is a model of the AYT3ND census corpora (set/id) frozen as
// IEEE-754 bit patterns, row-major.
type bandLiteral struct {
	n, m, p    int
	dt         float64
	a, b, c, d []uint64
}

func (l bandLiteral) system(t *testing.T) *System {
	t.Helper()
	f := func(bits []uint64) []float64 {
		out := make([]float64, len(bits))
		for i, b := range bits {
			out[i] = math.Float64frombits(b)
		}
		return out
	}
	sys, err := NewFromSlices(l.n, l.m, l.p, f(l.a), f(l.b), f(l.c), f(l.d), l.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// bandLiterals are census models of NGG5TW (ruling literals), drawn on
// amd64 unless the key ends in @arm64: the corpora round differently there.
var bandLiterals = map[string]bandLiteral{
	"rotfast/13": {
		n: 3, m: 1, p: 1, dt: 0,
		a: []uint64{0xc2f0e32ddd610a14, 0xc2f7984b8f95435c, 0x428c115d1a18a232, 0xc2f7984b8f954363, 0xc3007bb6f8fd1b8c, 0x42939ba72348d095, 0x428c115d1a189c5a, 0x42939ba72348d193, 0xc227533c91820143},
		b: []uint64{0x3fe50aad4ce04564, 0xbfde58bb6743a23d, 0xbfd8602902b03322},
		c: []uint64{0x3fd634955a925115, 0x3fd830a96657e2ec, 0x400698811b7b9b68},
		d: []uint64{0},
	},
	"matched-hid/144-unobs-true": {
		n: 6, m: 1, p: 1, dt: 0.001,
		a: []uint64{0xbfec37436f7109ce, 0x4055b60454ead832, 0xc0434c54b2678ce1, 0x4049bf660c11f9eb, 0xc03669649c978d17, 0xc043f1536e5bfc5f, 0xc0292e1c36e7ffe3, 0x40848118a9dceef6, 0xc0723fae89cc666e, 0x407857bdf0b4bab7, 0xc0651c477349b069, 0xc072d50bd8648283, 0xc02c7853758d8778, 0x40874de722ec0fb4, 0xc074b59410592d0d, 0x407bb433178fc8cc, 0xc0680b2754a0fcc2, 0xc075788113846607, 0x4010b3c7c495b439, 0xc069de5bb7e3d896, 0x405709d24f399306, 0xc05e7d891504323e, 0x404aa9c3b4d18828, 0x4057bb80c0a9d744, 0x4031e74bf3e8e880, 0xc08c1d47f422684c, 0x407905f32839202a, 0xc080ae966ee8066b, 0x406d30cdd11fc262, 0x4079ff32700ef80f, 0xc0321de78c16fefe, 0x408d2e096abf9b5c, 0xc079ff15bf92b114, 0x408155c3faf143b6, 0xc06e1f1bd0e7e3ec, 0xc07ad7a3ebecdf9b},
		b: []uint64{0xbfe1829edf3344a9, 0x3fd33e2be391d10a, 0x3fc5ece73f5763a5, 0xbfe78a0758125206, 0x3f8e49090f334360, 0xbfdc77f085f43031},
		c: []uint64{0x3e4d9f3956498f85, 0xbea7c3dcfaebe6fc, 0x3e952b7cdd2b4901, 0xbe9c3b8ef189ce4c, 0x3e88891d9783aac1, 0x3e95eadb53ad79cd},
		d: []uint64{0},
	},
	"nse-rot/171": {
		n: 3, m: 1, p: 1, dt: 0,
		a: []uint64{
			0x42e10df0de1cf245, 0x42e9a3d83c5fe4a2, 0x42f6bf26c19c9355, 0x42e9a3d83c5fe456,
			0x42f3461bea6a972f, 0x430119528547d6e9, 0x42f6bf26c19c9358, 0x430119528547d6f1,
			0x430e56bb5a1b70ce,
		},
		b: []uint64{
			0x42ef6ff026937b55, 0x42f7a1b79b947134, 0x4304f70a54b8cec4,
		},
		c: []uint64{
			0xbfdb9db7d6ee84bf, 0xbfe29223aca38a1c, 0x3fed7a01844d932a,
		},
		d: []uint64{
			0xbfb0dff51e9a5250,
		},
	},
	"nse-rot/1517": {
		n: 2, m: 1, p: 1, dt: 0,
		a: []uint64{
			0xc30ca8e59742e496, 0xc31130ec8c9cdeea, 0xc31130ec8c9cdeec, 0xc3149fa6fee5293b,
		},
		b: []uint64{
			0x4322bb846b23bc1a, 0x432679089b78188f,
		},
		c: []uint64{
			0x3ff1ea69d04ea3e4, 0x3fccf82d8565f5ff,
		},
		d: []uint64{
			0xbfdc8cdd2b26ba40,
		},
	},
	"fz/7727": {
		n: 6, m: 1, p: 3, dt: 7.145549447652503,
		a: []uint64{
			0xbfa9ed078b87ae9a, 0x3fe15df6c751bc8a, 0x40072a40581d71f1, 0xc024c95d79a0cc62,
			0xc03d401b9d8f3d00, 0x404425faff46aafe, 0xbfb2d7f4cd8b5ac2, 0x3fe93edf377c183c,
			0x4010d640a6152608, 0xc02c864e560654b8, 0xc0443fa459b9a978, 0x404a0f288d229f86,
			0xbfac14c331e72845, 0x3fe2cf8e066d1ea5, 0x4009173af0846ada, 0xc01cd4dec4782a28,
			0xc035ffcba619d6da, 0x40297417d6e5879b, 0xbf912e89255bf950, 0x3fc704eab6851258,
			0x3feeb4452a215421, 0xc019ef9e71f4f35c, 0xc035489fc88bf3c3, 0x4055b83519cc2986,
			0x3fb94fa5a8ff641c, 0xbff0f489b09eb24a, 0xc0169da0ef32c1b2, 0x4035a8c0e03d52ff,
			0x404d7171d29a50ca, 0x4052b9a7ba3c3b96, 0xbfcfbe6aef6b36be, 0x400543aa0ffb6d54,
			0x402c5d08d1187372, 0xc0492d8e1c4359bd, 0xc060c6a1750eaab7, 0x4058d0a4eab2d7ac,
		},
		b: []uint64{
			0xbfeff30e4e5d45cf, 0xbfd48ee55fe6cd7d, 0x3fea733cc43fafc8, 0x3fe86e0b4be29d6e,
			0xbfdac2ad44860f7a, 0xbfef96979758fd4e,
		},
		c: []uint64{
			0xbf24c4b80df51842, 0xbf1fe17dc76410a0, 0x3f2f133e7407aaff, 0xbf009bcbdcf57a82,
			0xbf2c63f6982a2f8b, 0x3f2682433172bbbd, 0xbf2f4eaa4cdea3c9, 0x3f05d1f136792183,
			0x3f2bc7ba105d57f1, 0xbf276ac79bc9f2b9, 0xbf19474131d7461f, 0x3f2f96de6c3e98b4,
			0xbf2b1f3070663ca4, 0x3f2848ed846331f1, 0x3f16d6e8270a6061, 0xbf2fab2bf9f7e3e8,
			0x3f121cf309fbfb64, 0x3f29d0182c834fc3,
		},
		d: []uint64{
			0xc00b0fb4a25a90cb, 0x400941741d595f59, 0xc005fbaa0dd4db38,
		},
	},
	"kalman-d0/1582/4.1.1": {
		n: 6, m: 2, p: 2, dt: 0,
		a: []uint64{
			0xbff4ed8dbe5f2d76, 0xbfe936e0386f043a, 0x3fdf974643975815, 0x3f81843656fd11bc,
			0x3ffa72e26fe91513, 0xbffa67b421dffde6, 0xbfbb7a4499769485, 0x3ff44715230f12d8,
			0xbfd8d07a15418ec4, 0x3ff2620cc15b082b, 0x3ffb72a95d6113c0, 0xbfbbf785caedba29,
			0xbfed254df26edb6b, 0xbff5f3a45dea3694, 0xbfea8b1b4c9f2c94, 0x40000ab2a1bff81e,
			0x3ff1683291fa1811, 0x3fdb1c6b2b04ee4a, 0x3fe082f84804942a, 0x3fec5a1435285fb6,
			0x3ff6988d0cf6bc11, 0xc008e6d6d14cedfb, 0x3ffe77aea54b4632, 0x3fd60a5029b5a227,
			0x400113ba20a9492d, 0x3fc11e64e44c295c, 0xbfe8aa731342180b, 0x3feec6b622b6ac0b,
			0xbff591934c5555fb, 0x3fd771c0486500e7, 0xc00233d80cbaad5e, 0xc00848a0f9c5525c,
			0xbffdc125ec9323f2, 0x3fe52114c973a5bd, 0x3fafa8032ca8f3db, 0xc008b86d22503f48,
		},
		b: []uint64{
			0xc16e83c9f179cf59, 0x4156e0d7d9f464aa, 0xc17375384337cd74, 0xc18f9d71d4ef79aa,
			0xc190868193b28f09, 0xc182e63b6164454c, 0x41b4f82bd725d042, 0x419ea80326ac778e,
			0xc1925195624b77da, 0xc17f8efa725a33fc, 0x4187dac23cfd303e, 0xc1955d8ceea07a10,
		},
		c: []uint64{
			0xc0b7801380885e23, 0xc0b15a2e57ee5ff3, 0xc0901b0709ffa72d, 0xc0d4346e204d2926,
			0x40c5f1df5e2a8ad4, 0xc0a078e7db753551, 0xc07f22461ad6c6a7, 0xc0b528c8a404ea2e,
			0xc0c12df76a129247, 0x40c3391c5407d341, 0xc09d2b056f3e0d2a, 0xc0826ca4348198e4,
		},
		d: []uint64{
			0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
		},
	},
	"matched-hid/221-unc-true": {
		n: 6, m: 1, p: 1, dt: 0.01,
		a: []uint64{
			0xc01ac64eca4110e2, 0x401766bc251a335b, 0xc023d857bc5175de, 0xc01622e49eef9a35,
			0xc02e1da156e8ed97, 0x402f892de31c830b, 0xc03267fd1ad4a2f0, 0x402a06513e4a3948,
			0xc038d5c5c3cd8023, 0xc029723a654e1a9a, 0xc0426f95413ecc2c, 0x4043ea090e214606,
			0x404610acf55af642, 0xc03d6e3d9611b497, 0x404e1a0aafbf9dad, 0x403eac3dcaef0bc6,
			0x405608d082eb300a, 0xc057b61cbcb24ab6, 0xc03dcc6b13ac979f, 0x40345fabefca7c9b,
			0xc043da7236451536, 0xc033d8b9e9badd34, 0xc04da71ae152d4e4, 0x404fc32e0cc74cbf,
			0xc02b6fd65af09dc2, 0x40209bec3e958303, 0xc032dab2bee347a2, 0xc022994f6b21e535,
			0xc03ac3de1110eadd, 0x403e5546f21c18c3, 0x401e41ec8d36eb9b, 0xc01913eaf2df7f7b,
			0x4022f69561cc6e7f, 0x401653fcfa646fb5, 0x402d2fae603d823d, 0xc02bf6df9bff3c5e,
		},
		b: []uint64{
			0xbfc6901c83e0ca71, 0xbfbd26818cb78ec0, 0x3ff51e8e0a562972, 0x3fe1947158116f06,
			0xbfee88c4f5f2654a, 0x3fa2f5b5a26ce6f8,
		},
		c: []uint64{
			0xbf996a8097ec2b96, 0x3fbe5c37dffc25e5, 0x3f9704c3a96a882b, 0xbfa6b4a0b567b42f,
			0xbf78e88923264013, 0xbfab669332470be3,
		},
		d: []uint64{
			0x0000000000000000,
		},
	},
	"matched-hid/253-unc-true": {
		n: 6, m: 1, p: 1, dt: 0.01,
		a: []uint64{
			0x401c70d02978fb53, 0x4036104816c84459, 0xc02b0af8e34d23ad, 0x40468b71da9faf52,
			0xc056423fcb121cc0, 0xc012b23eb9bd633c, 0x40427a14b0915d51, 0x40609738cc8c28ff,
			0xc054b92f21bd5203, 0x407050da09b235d7, 0xc080506382a45a18, 0xc03b58b124fc17c9,
			0x4036978b90f88c46, 0x405424e1eea80763, 0xc048d35e6534ea44, 0x4063fcd7cec1f439,
			0xc073f948e34172c9, 0xc030bdd8afdd321f, 0x400c9a3cdfe63dc1, 0x402992f11ec2aaa0,
			0xc01ff80d7a5d42b1, 0x403a88eb180009b2, 0xc0497487ee1b84d5, 0xc0055bb2697cb088,
			0x402078316d80f5ec, 0x403d3fa616f1dae6, 0xc03289fce8a590e2, 0x404cb91ba6cc0eaa,
			0xc05c94c0db94d8ea, 0xc0181f43fa610106, 0xc009b21a962dd51b, 0xc0276e3e6c80456a,
			0x401bde784b0fa16e, 0xc038bcfa28d57569, 0x40481b34de913b4f, 0x400c33049da8f047,
		},
		b: []uint64{
			0x3fd105099dfc7ebf, 0xbff975c4aefc65ce, 0xbfe03d77b91792be, 0xbfdef12610d8f343,
			0xbfe254b7fb0bdcea, 0x3fe852b782bce520,
		},
		c: []uint64{
			0xbf7a04e69f590418, 0xbf8d8a0ad5632e27, 0x3f962bde2703aead, 0x3f931bd9becf65d6,
			0x3f5e5bb31e4cb86e, 0xbf3061908d1e6e73,
		},
		d: []uint64{
			0x0000000000000000,
		},
	},
	"matched-hid/462-unc-true": {
		n: 7, m: 1, p: 1, dt: 0.01,
		a: []uint64{
			0xc01ab0105a88b0ec, 0x3fd37a8472b98bd5, 0xc0115aadba70e623, 0xc01dbada64bdb93b,
			0xc01812b928136162, 0x4017300ca3da3d8f, 0xc014354dd3253914, 0xc03f7db484f003ee,
			0x40042812dd89b187, 0xc03194f430ea34cf, 0xc03e7efe1968bd59, 0xc0386eecad12d9f3,
			0x40377abfccf17df9, 0xc03458c5fcb92c20, 0x3ff95b85bd6979b0, 0x3fd8b5b3610d672e,
			0x40034ddd24482995, 0x3ffb0a258090fbe0, 0x3ffd3b1b992e0357, 0xbffc62950e6b9ae4,
			0x3ffc87f23c634676, 0x403556a67c87da19, 0xbff1c37aa1559f40, 0x4027ac645736ef70,
			0x4035a12315ddc25f, 0x40307ab3a0a98025, 0xc02fae2bf3913ffe, 0x402b5d3567ca1730,
			0x40302accde2db015, 0xbff8811ae6e831fb, 0x40205f0c30ef442c, 0x402ed72f28688ca6,
			0x402930e760e397f7, 0xc0263c14a89a5949, 0x40227e1094ae57eb, 0x405e0266660526f9,
			0xc017f18deb487c8d, 0x4050b53a35149cce, 0x405d0c6451b114f5, 0x40573b152cfc107c,
			0xc056141be5eba7cf, 0x405353c953375bb2, 0x4057f4131519c3e6, 0xc013097d51356380,
			0x404ab0a089da3ffa, 0x40573052929e85f7, 0x40528da21dd38fb2, 0xc051d4371150f815,
			0x404f5e34c365245e,
		},
		b: []uint64{
			0xbfdd028e88356d0a, 0xbfef02c3183c1a57, 0x3fdc4718b14638c5, 0x3fbb662479550502,
			0x3fe084c2b56ee308, 0x3fef53ffa7b1caa1, 0x3fe4d510431c0b60,
		},
		c: []uint64{
			0xbf75625d4df4802b, 0x3f760c6be62bcd58, 0x3f685c1d6bc91df6, 0xbf6bc63a75e41f48,
			0x3f64115a86e52174, 0xbf65d68790acf489, 0x3f7469a292f428b0,
		},
		d: []uint64{
			0x0000000000000000,
		},
	},
	"rotfast/13@arm64": {
		n: 3, m: 1, p: 1, dt: 0,
		a: []uint64{0xc2f0e32ddd610a14, 0xc2f7984b8f95435c, 0x428c115d1a18a0d1, 0xc2f7984b8f954362, 0xc3007bb6f8fd1b8a, 0x42939ba72348cf9d, 0x428c115d1a189af8, 0x42939ba72348d09b, 0xc227533c9181fef6},
		b: []uint64{0x3fe50aad4ce04564, 0xbfde58bb6743a23c, 0xbfd8602902b03322},
		c: []uint64{0x3fd634955a92510e, 0x3fd830a96657e2e3, 0x400698811b7b9b67},
		d: []uint64{0},
	},
	"matched-hid/20-unobs-true@arm64": {
		n: 6, m: 1, p: 1, dt: 0.01,
		a: []uint64{0x3fe56e781e94e9e3, 0x3fe6184f461fdb2b, 0x40022020aa1059e8, 0x3fe670fb40f40ceb, 0xbf6e16e5dbbe6314, 0xbfe0362bbbacaecd, 0xbfeb717c7d525a97, 0x3ffe43d20c65b78c, 0x3ff11a953278cbcf, 0x3fff8bd72942e291, 0xbfee1ec4d0f85a51, 0xbfeeb672730e0108, 0xbfa390641067f6e7, 0xbfd7077d813de7b9, 0x3ffb0c61f9e85f35, 0xbfe0481b6e630653, 0xbfd39ddef6eae715, 0xbfd26849e0ad0c7a, 0xbfb629a8a95d5d26, 0x3f7b8f280d203beb, 0x40036489fb170a8e, 0x3fe3664420a7f86c, 0xbfcd9161f181206b, 0xbfe3c8d197e51808, 0x3fd310dc4ae91281, 0x3ff87a1e7e490468, 0x3fe20b74c4ce2975, 0x3ff119cf1f16b1ca, 0x3f9a9e3460a3bbac, 0xbfc10a94eb328977, 0xbfc5b1f70f256369, 0xbffa9edd47f28026, 0xbff2c1d2296bb990, 0xbff753e376551d3a, 0xbfd3928471486c08, 0x3ff0c438ef509d7d},
		b: []uint64{0x3fd27821a322fced, 0xbfdff49dd4005845, 0xbfe50e6fa8919313, 0x3feefe65915612c2, 0xbfb7720f67251c6f, 0x3fdef0030c71c0af},
		c: []uint64{0xbdaae5329c0586c1, 0xbdb9e8b8dad2a155, 0xbdb8a110346f383c, 0xbdb9cf8386999bab, 0xbd9a51cf0f30466a, 0x3db8d2a19973930d},
		d: []uint64{0},
	},
	"fz/13634@arm64": {
		n: 5, m: 3, p: 1, dt: 0.4961308755831542,
		a: []uint64{0x40c04b845cd6f463, 0x40f45fbcd4276ef5, 0x411957fe27253dd7, 0x4134f9795e0f925b, 0x414a0eea41cf7760, 0x40c600426d021c3b, 0x40fb826a2441d5ef, 0x41211c2e81e3b4cf, 0x413c52162bf9dfc9, 0x415197ac44f32528, 0x40d6ca2526147f87, 0x410c7e2ec9e7129f, 0x4131b8c464587da2, 0x414d5544d51d6c04, 0x416238ac969db4e2, 0x40ec1cf9d5062fb7, 0x41219312ce78a6fc, 0x4145dc9545078ae4, 0x416217bd4a638450, 0x41767a5eae1c6386, 0x40ffb1656bce41dc, 0x4133cff575431824, 0x4158a5380439e701, 0x41746584860a77a7, 0x41895718e2712e9d},
		b: []uint64{0x3fe6e97bcab09a03, 0xbfeed9b5db538ba4, 0x3fd0798bd0d18dcb, 0xbfdecad29152564e, 0xbfe0715809f7255a, 0x3fefff8d91fab869, 0xbfef26211d617605, 0x3fe60db8a3f4563e, 0x3fd1c3608f0c0d30, 0xbfa44bab0ac7b4a9, 0x3fec3dcaa2b53c1b, 0xbfeb3f228b5d2cd5, 0x3fee786663eada97, 0xbfcbc732e7df7c8c, 0xbfe7755e93cc9d83},
		c: []uint64{0x3eb65d8148138f63, 0xbe9a9d071cc99ac4, 0xbeb21036f063a6ee, 0x3eb2552d787a01c9, 0x3e98d6d0c7743070},
		d: []uint64{0x3ff22e1bd4cdb4a2, 0x3fe6357c9265e405, 0x3fc23491e1cdefc0},
	},
	"nse-rot/355@arm64": {
		n: 2, m: 1, p: 1, dt: 0,
		a: []uint64{0xc2f6ea644f8a9bc9, 0xc30e2d9f61eba9a7, 0xc30e2d9f61eba9b1, 0xc323df0c851abb1b},
		b: []uint64{0xc30726fae9d91d52, 0xc31e7d69bf73d831},
		c: []uint64{0xbff88f99b69f131d, 0xbffbd230cd50fb81},
		d: []uint64{0xbfd217dfadf43d5c},
	},
	"matched-hid/197-unobs-true": {
		n: 6, m: 1, p: 1, dt: 0.001,
		a: []uint64{0xc03b596e36bc5183, 0xc050b29c8574faef, 0xc0803470b0b82ce0, 0x407bc6c43be4e68b, 0xc052131fa5bb0b98, 0xc05fb4d233e165f5, 0xc068629ef499690c, 0xc07c33d1cc2dd4c6, 0xc0aa9ab0c221f069, 0x40a6ea96bcbd87b1, 0xc07e1db6e3878a91, 0xc089fc6d72d7eaf4, 0xc04a66e7081b566e, 0xc05ec664a11ef649, 0xc08cfbb22995d4cc, 0x4088f5370e5643f9, 0xc0606a19fda60e08, 0xc06c4ee133134ed2, 0xc056472b181edf34, 0xc069eeed351b2384, 0xc09870c357e9791e, 0x40950bc0c29a73dc, 0xc06ba873c58a0a89, 0xc077da60de3e7100, 0xc060ae3b73455987, 0xc0735fc6b47ae406, 0xc0a23cd579065447, 0x409f6782b95d216e, 0xc0748c444fb4bdfb, 0xc081c702a269e063, 0x4056ff6d6023ecc2, 0x406ab23eec2fccc9, 0x40992d00f342f3c0, 0xc095ad428d14d639, 0x406c6d0daf447928, 0x40789de94006cead},
		b: []uint64{0xbfdba92308d2d67a, 0xbfe536f448aa05e4, 0x3fbc607d019a523c, 0xbfd249c8caf74f40, 0xbff1a0c97fe545a8, 0xbfd6fc1cbb403d62},
		c: []uint64{0xbd4a5da3955a0706, 0xbd535db15410b60e, 0x3d47cd202d65b921, 0x3d4aa967218ef04e, 0xbd296feff9650b26, 0x3d4b770ffe5ef6fc},
		d: []uint64{0},
	},
	"nse-rot/355": {
		n: 2, m: 1, p: 1, dt: 0,
		a: []uint64{0xc2f6eaebfcdbb53a, 0xc30e2e520f3d2a5f, 0xc30e2e520f3d2a6a, 0xc323df822c249145},
		b: []uint64{0xc3072783fde44a73, 0xc31e7e1e453052a5},
		c: []uint64{0xbff88f99b69f131d, 0xbffbd230cd50fb82},
		d: []uint64{0xbfd217dfadf43d5c},
	},
	"nse-rot/1518": {
		n: 3, m: 1, p: 1, dt: 0,
		a: []uint64{0xc2eb4b66432f0066, 0xc2f1bef3ed2c4a55, 0x42ea749d0f8e0973, 0xc2f1bef3ed2c4a1a, 0xc2f7135340b6e9eb, 0x42f1334e8ca60258, 0x42ea749d0f8e09a0, 0x42f1334e8ca6024d, 0xc2e9a46e0d24a874},
		b: []uint64{0xc2ffd90c54a827a1, 0xc304b4d0b12f17bb, 0x42fede6e69cc06eb},
		c: []uint64{0x3fdde000802a8135, 0xbf9a0863685c0360, 0xbfdcc947ef74e9e8},
		d: []uint64{0xbfd2d9e67cb13092},
	},
	"nse-rot/1197@arm64": {
		n: 3, m: 1, p: 1, dt: 0,
		a: []uint64{0x42e8c41959fa56a2, 0xc2e2da5996e51f3a, 0xc2dfea9d35ecf746, 0xc2e2da5996e51f19, 0x42dcb40a816e6451, 0x42d84bd0a3d8e9c9, 0xc2dfea9d35ecf709, 0x42d84bd0a3d8e9cb, 0x42d490d167b4cec6},
		b: []uint64{0xc310fdff2248cdcd, 0x4309deccf788951c, 0x4305e5edc5819d46},
		c: []uint64{0xbff09cddda757bf3, 0xbfe02a80e3d03f3b, 0xbfc04ec607cd7eef},
		d: []uint64{0x3fb0c0400da9cbc0},
	},
}

// TestReduceRefusesCutWrongBelowVerifiedProbes freezes census cuts that
// verify at n + nr probes yet are wrong against the stored model where no
// probe verifies: rotfast 13 (ReduceUnobservable,
// gap cut, 0.1–0.35% of the response at s = 0 against verified probes at
// |s| ≥ 1e6, both corpora), matched-hid 20- and 197-unobs-true (the
// matched-C2D zero z = −1 missed by 149 and 2.2e4·tol·terms), fz 13634
// (16·tol·scale at two probes the cut's own bound leaves undecided) and
// nse-rot 355 (200% of the response at s = 0). Reduce must keep the order
// on every arch, and the exact oracle confirms each staircase cut off by
// more than tol·max(scale, terms) somewhere on the axis outside the
// shared-pole windows. matched-hid 144-unobs-true (ReduceOpts{} and
// ReduceUnobservable) is off by a few percent of the response at θ = 4e-7
// inside the z ≈ 1 cluster, below the band's lowest probe, beyond the data
// bound but within the contract (0.55·tol·terms: the cluster's terms are
// 1e8 times the response); the band keeps it, its cluster probes being
// undecided.
func TestReduceRefusesCutWrongBelowVerifiedProbes(t *testing.T) {
	tol := math.Sqrt(eps())
	unobs := &ReduceOpts{Mode: ReduceUnobservable}
	for _, tc := range []struct {
		name     string
		opts     *ReduceOpts
		contract bool
	}{
		{"matched-hid/144-unobs-true", &ReduceOpts{}, true},
		{"matched-hid/144-unobs-true", unobs, true},
		{"rotfast/13", unobs, false},
		{"rotfast/13@arm64", unobs, false},
		{"matched-hid/20-unobs-true@arm64", &ReduceOpts{}, false},
		{"matched-hid/20-unobs-true@arm64", unobs, false},
		{"matched-hid/197-unobs-true", &ReduceOpts{}, false},
		{"matched-hid/197-unobs-true", unobs, false},
		{"fz/13634@arm64", &ReduceOpts{}, false},
		{"fz/13634@arm64", unobs, false},
		{"nse-rot/355", &ReduceOpts{}, false},
		{"nse-rot/355@arm64", &ReduceOpts{}, false},
	} {
		sys := bandLiterals[tc.name].system(t)
		n, _, _ := sys.Dims()
		res, err := sys.Reduce(tc.opts)
		if err != nil {
			t.Fatalf("%s %+v: %v", tc.name, tc.opts, err)
		}
		if c, at := contractSweep(sys, res.Sys, tol); c > 1 || !tc.contract && res.Order != n {
			t.Errorf("%s %+v: order %d, want %d (off by %.3g·tol·max(scale, terms) at %v)", tc.name, tc.opts, res.Order, n, c, at)
		}
		red, _ := bandStaircaseCut(t, sys, tc.opts)
		if c, at := contractSweepAtPoles(sys, red, tol); !(c > 1) != tc.contract {
			t.Errorf("%s %+v: staircase cut off by %.3g·tol·max(scale, terms) at %v, within the contract %v", tc.name, tc.opts, c, at, tc.contract)
		}
	}
}
