package controlsys

import (
	"errors"
	"math/cmplx"
	"plantcontrol.org/v1/gonum/mat"
	"testing"
)

func TestZPKRowPeakBetweenAxisPoints(t *testing.T) {
	ref, err := New(
		mat.NewDense(6, 6, []float64{
			0.29292770205998914, 2.3308030175021806, -4.987367765260365, 10.711381591865566, -19.602180634810995, 61.36670032624383,
			-0.19492610588289458, 1.5763502469950734, -1.1681274923540346, 2.5051025905100235, -4.584456165926546, 14.352154190161691,
			0.012350352897607136, -0.036914308353410925, 1.075215537972126, -0.16127084483706988, 0.2951102582588462, -0.9238403822023068,
			-1.2332079658910898e-08, -4.299518035559787e-07, -7.491941352172262e-06, 1.000025460475637, -5.103806871257831e-05, 0.0001889719188810859,
			1.8457043293496977e-09, 6.434956042970158e-08, 1.1212957563849841e-06, -4.6855289796730274e-06, 1.000003726380097, 6.7118350780185325e-06,
			-1.553435596930895e-11, -5.415975691706504e-10, -9.437376913287632e-09, -1.0961601245736391e-07, -9.550256962185165e-07, 1.000005435041502,
		}),
		mat.NewDense(6, 3, []float64{
			-0.9533624828504093, 0.7418418560948945, 0.20433054029313757,
			0.03580522873317991, 0.8445797355215734, -0.8885708077372685,
			0.9725181963399311, -0.2899936762307256, -0.6797138407325832,
			0.4844897279408766, -0.9997256729220869, 0.5249254953454978,
			-0.7133173269302713, -0.24485721667444776, 0.960547750972787,
			-0.866112826723816, 0.8687276356407042, -0.011034698899092837,
		}),
		mat.NewDense(1, 6, []float64{-67.37425510600974, 103.22407536917538, 0.6317218740371834, -103.63253355124668, 66.37491189546294, 60.71590051667197}),
		mat.NewDense(1, 3, []float64{0.8760132564804385, 0.9036933101588143, 0.788700060576832}), 0.006140644978096672)
	if err != nil {
		t.Fatal(err)
	}
	poles := []complex128{0.972262276165295 + 0.23384773172125412i, 0.972262276165295 - 0.23384773172125412i, 1.0000013678501394 + 1.3294868793719052e-05i, 1.0000013678501394 - 1.3294868793719052e-05i, 1.0000004104467772 + 3.1035247327550396e-06i, 1.0000004104467772 - 3.1035247327550396e-06i}
	bad := &zpkCandidate{
		zeros: [][]complex128{
			{0.982792215949142, 0.9999962949849766, 0.9999996052364387, 1.0000259543955317, 30.574255691594704, 64.53637197283987},
			{0.982516383561996, 0.9999982053394735 + 8.676500028758564e-07i, 0.9999982053394735 - 8.676500028758564e-07i, 1.000026520061296, 12.554357639518813, -206.5814630799987},
			{0.9816862555357424, 0.9999988902525565 + 3.051769159000647e-06i, 0.9999988902525565 - 3.051769159000647e-06i, 1.0000282176481896, 6.8612031348978295, 118.38165450609118},
		},
		poles: [][]complex128{poles, poles, poles},
		gains: []float64{0.8760132564804385, 0.9036933101588143, 0.788700060576832},
	}
	s := cmplx.Rect(1, 4.55e-6)
	point := func(c *zpkRowCheck, z *zpkCandidate) zpkPointVerdict {
		t.Helper()
		if !c.ensureBeta() {
			t.Fatal("pole bounds")
		}
		if drop, ok := c.dropped(s); drop || !ok || c.inWindow(z, s) {
			t.Fatal("unusable point")
		}
		v, ok := c.ddPoint(c.normalised(z), s, false, true)
		if !ok {
			t.Fatal("point check failed")
		}
		return v
	}
	check := func() *zpkRowCheck {
		t.Helper()
		c, ok := newZPKRowCheck(ref)
		if !ok {
			t.Fatal("row check failed")
		}
		return c
	}
	if v := point(check(), bad); v != zpkPointRefuted {
		t.Fatalf("witness verdict %v", v)
	}
	if v := check().check(bad); v != zpkRefuted {
		t.Errorf("accepted row with an error peak between axis points, verdict %v", v)
	}
	zr, err := ref.ZPKModel(nil)
	if zr == nil || zr.ZPK == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("missing model: %v", err)
	}
	if err == nil && point(check(), zpkRowCandidate(zr.ZPK, 0, nil, nil, nil)) != zpkPointVerified {
		t.Fatal("model misses the witness")
	}
}

func TestZPKRowCheckAboveGrid(t *testing.T) {
	ref, err := New(
		mat.NewDense(2, 2, []float64{-1, 1, 0, -1}),
		mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{1, 0x1p-36}),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	cand := &zpkCandidate{zeros: [][]complex128{nil}, poles: [][]complex128{{-1, -1}}, gains: []float64{1}}
	c, ok := newZPKRowCheck(ref)
	if !ok || c.infinityRefutes(cand) {
		t.Fatal("both responses vanish at infinity")
	}
	if v := c.check(cand); v != zpkRefuted {
		t.Errorf("missing first Markov parameter, verdict %v", v)
	}
	cand.zeros[0] = []complex128{-(1 + 0x1p36)}
	cand.gains[0] = 0x1p-36
	if v := c.check(cand); v != zpkVerified {
		t.Errorf("exact response rejected, verdict %v", v)
	}
}
