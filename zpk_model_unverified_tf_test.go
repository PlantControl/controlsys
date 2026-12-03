package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestZPKModelKeepsValueOnUnverifiedTF: where TransferFunction returns a
// value, ZPKModel returns one, with ErrAccuracyUnverified when the TF's
// route is unverified (3SXQON, FVYEBH). Input: census row sst/260, whose
// TransferFunction is unverified on arm64 and amd64.
func TestZPKModelKeepsValueOnUnverifiedTF(t *testing.T) {
	a := mat.NewDense(7, 7, []float64{0x1.c14d086466afdp+16, -0x1.244822a98d53cp+18, -0x1.8f6aebb288bb1p+16, -0x1.3bd1fe15a6093p+15, 0x1.dc381bf30317p+17, -0x1.e4ac7f0561804p+17, 0x1.ab3f0c7acfaa7p+14, 0x1.579150af37fdfp+18, -0x1.bf01e3c82c69dp+19, -0x1.31701b7af339bp+18, -0x1.e3042ed5f4e05p+16, 0x1.6c295dc3bf415p+19, -0x1.72a14839df63ap+19, 0x1.46bb4d3d80c46p+16, -0x1.8e01503f4048bp+18, 0x1.02ea99eff80adp+20, 0x1.61d63c95eb11cp+18, 0x1.17c75e55f1466p+17, -0x1.a5dcb6d25a09p+19, 0x1.ad5b3b1dffc1p+19, -0x1.7a7f9557c5951p+16, 0x1.4f01926e2665bp+17, -0x1.b3dde7c07dd9bp+18, -0x1.29d403c19d637p+17, -0x1.d6fa8c89b63a7p+15, 0x1.6315ed848ff6ep+18, -0x1.69650e176a97bp+18, 0x1.3e960aeea41b3p+15, -0x1.0917be4c2e568p+16, 0x1.58e95ba83f8c5p+17, 0x1.d7637a8999045p+15, 0x1.74aa34144b247p+14, -0x1.18fcdf91ddebdp+17, 0x1.1dfb4f5cc7d54p+17, -0x1.f8416ba26d18bp+13, 0x1.2ff22654ae68bp+19, -0x1.8b7443b067f7fp+20, -0x1.0e3734540d36fp+19, -0x1.ab4f21c7604e9p+17, 0x1.4229ef3f4b10ap+20, -0x1.47e289c62c51ap+20, 0x1.210c31a5ef83ep+17, -0x1.110fff9707549p+18, 0x1.6344fe9b3566cp+19, 0x1.e5856fe2e839dp+17, 0x1.7fe28fd746e6ep+16, -0x1.216d42a1ff56cp+19, 0x1.26912a91203p+19, -0x1.03abcad368db8p+16})
	b := mat.NewDense(7, 1, []float64{0x1.f850e26fdd21fp-02, -0x1.34df3c1146805p+00, 0x1.c394befe949e3p+00, -0x1.06a8aee0f4cb1p+00, 0x1.686f29adbb2b6p-01, -0x1.eabf2257eae28p+00, 0x1.f13222bd9fa2bp-01})
	c := mat.NewDense(1, 7, []float64{-0x1.c28c84ec8a4fbp+01, 0x1.c6b8063d982adp+01, 0x1.4eff8e24e2168p-01, -0x1.2b5f7f5eb15cap+01, -0x1.14b2020eee2dbp+01, -0x1.40806c810845bp+00, 0x1.0bf03350f3efcp-01})
	d := mat.NewDense(1, 1, []float64{-0x1.d98f981a75382p-01})
	e := mat.NewDense(7, 7, []float64{-0x1.492202180f3d8p-01, -0x1.3eaad3a1c88c5p+00, 0x1.b4755902c509p+01, 0x1.e11a33ba2636ap-01, -0x1.dabadf528024ap+00, -0x1.a20c17e6af98ap+00, 0x1.ce7c03974f706p-02, 0x1.06bc2ff85bfbcp+01, -0x1.ca632dd88b18dp+00, -0x1.5986c4adf4559p+01, 0x1.935a31f9947afp-02, 0x1.be72ceaafef51p+01, -0x1.8e9d30d9dcdap-01, 0x1.18b0d90cf0f87p-02, -0x1.6fd5d7b7ab4p-03, -0x1.140387a19f18bp+00, 0x1.5c585230c26e6p+02, 0x1.3c8fcda26a1b9p+00, -0x1.335df5a2b6718p+02, 0x1.0d7d1a871da7fp+00, -0x1.377f908fbfb9fp+00, 0x1.4849343afc4bcp-02, 0x1.5b20af74198acp-03, -0x1.23c80587afa7ep+01, 0x1.3f177ca5dd7cbp-01, -0x1.dc6d245740d36p-03, 0x1.376ea3808fdc3p-03, -0x1.9b54d120048cap-03, 0x1.9371907b84167p-02, 0x1.71a9c00ff1abp-01, 0x1.0bbdeaafa0ebdp+00, -0x1.fb39e4f181c83p+00, 0x1.9cf7c3ec0e592p+00, -0x1.6cc6de88250d8p+00, -0x1.d82af8ca922c9p-06, -0x1.32c40a399247ap+00, -0x1.45d078be0c40bp-02, 0x1.b7b63bcc733e5p-01, -0x1.baeb92f0a78acp+00, 0x1.7426fa97aa203p+01, -0x1.87bbab3e69754p+00, 0x1.6ee3af0ad3a9ep+00, 0x1.6f831a14584d1p+01, -0x1.13c73fd5aff09p+02, 0x1.128bcb42f9f81p-03, 0x1.ab803596be47dp+01, 0x1.4d5eb758948a3p-01, 0x1.3a45fb433bccbp+01, -0x1.343b24a79505p-01})
	sys, err := NewDescriptor(a, b, c, d, e, 0)
	if err != nil {
		t.Fatal(err)
	}
	tf, tfErr := sys.TransferFunction(nil)
	if tf == nil {
		t.Fatalf("TransferFunction: %v", tfErr)
	}
	res, err := sys.ZPKModel(nil)
	if res == nil {
		t.Fatalf("ZPKModel returned no value: %v", err)
	}
	if errors.Is(tfErr, ErrAccuracyUnverified) && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("TransferFunction unverified, ZPKModel err %v", err)
	}
	want, err := tf.TF.ZPK()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []complex128{0.5i, 3i, 40i} {
		g, err1 := res.ZPK.Eval(s)
		w, err2 := want.Eval(s)
		if err1 != nil || err2 != nil {
			t.Fatal(err1, err2)
		}
		if g[0][0] != w[0][0] {
			t.Errorf("Z(%v) = %v, TF's form %v", s, g[0][0], w[0][0])
		}
	}
}
