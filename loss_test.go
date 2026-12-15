package kafn

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func Test_Loss(t *testing.T) {

	tests := []struct {
		loss          LossType
		input, target [][]float64
		res           float64
	}{
		{
			loss:   LossMeanSquared,
			input:  [][]float64{{0.5, 1.0, 1.5}},
			target: [][]float64{{0.0, 2.0, 2.0}},
			res:    0.5,
		},
	}
	for _, test := range tests {
		loss := GetLoss(test.loss)
		estimate := loss.Cf(test.input, test.target)
		assert.InEpsilon(t, test.res, estimate, 1e-1, fmt.Sprintf("%s estimate: %.2f expected: %.2f", test.loss.String(), estimate, test.res))
		assert.NotEqual(t, "N/A", test.loss.String())
	}

	// Test MeanSquared.F
	ms := MeanSquared{}
	assert.Equal(t, 0.5, ms.F(1.0, 0.0))

	// Test empty slice boundary checks for Cf
	assert.Equal(t, 0.0, ms.Cf(nil, nil))
	assert.Equal(t, 0.0, ms.Cf([][]float64{}, [][]float64{}))
	assert.Equal(t, 0.0, ms.Cf([][]float64{{}}, [][]float64{{}}))

	// Test String representations and default fallback
	assert.Equal(t, "MSE", LossMeanSquared.String())
	assert.Equal(t, "N/A", LossNone.String())
	assert.Equal(t, "N/A", LossType(99).String())
	assert.IsType(t, MeanSquared{}, GetLoss(LossNone))
}
