package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestAllMarginIOScaledPencil: B and C far above A's scale (B·2^442,
// C·2^586; census row axis-hid/1-unc, edge scaling) leave AllMargin and
// Margin with a nil error, as on main. The margin loop's QZ crossing
// pencils contain B and C and need [A B; C 0] balanced at their stored
// scale: balancing with Reduce's I/O weights made QZ fail to converge
// (DP5QM3 multi-API census).
func TestAllMarginIOScaledPencil(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{-0x1.2050ff686e042p+00, 0x1.3067ca853000bp+01, 0x1.9fd50896202c1p+03, 0x1.421260df197f9p+01, -0x1.d4e90964f7857p+00, 0x1.a3823b77ef445p-03, -0x1.9ed2ec0bfbe95p+03, -0x1.21e62c8a06ddbp+02, -0x1.8166753d4b068p+03, 0x1.a95689af1358bp+03, 0x1.5e42e8f9048a3p-02, -0x1.b1cde415311d4p+02, -0x1.1de00a996f5bbp+00, 0x1.6adbe268476b6p+01, 0x1.5e8d4d401dc13p+02, -0x1.687584ce91369p+00})
	b := mat.NewDense(4, 1, []float64{-0x1.b7dfbda19ac41p-03, -0x1.948580b02155dp-01, 0x1.5b0a5a51cd344p-02, -0x1.175d8b54840cap+00})
	c := mat.NewDense(1, 4, []float64{0x1.19c14e8d5ed9dp-01, -0x1.229744638cfd9p-03, -0x1.3d5a94b51e65ep+00, 0x1.4c7b700733db7p-01})
	sys, err := New(a, ioScaledLdexp(b, 442), ioScaledLdexp(c, 586), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AllMargin(sys); err != nil {
		t.Errorf("AllMargin: %v", err)
	}
	if _, err := Margin(sys); err != nil {
		t.Errorf("Margin: %v", err)
	}
}
