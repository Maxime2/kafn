package kafn

// GetLoss returns a loss function given a LossType
func GetLoss(loss LossType) Loss {
	switch loss {
	case LossMeanSquared:
		return MeanSquared{}
	}
	return MeanSquared{}
}

// LossType represents a loss function
type LossType int

func (l LossType) String() string {
	if l == LossMeanSquared {
		return "MSE"
	}
	return "N/A"
}

const (
	// LossNone signifies unspecified loss
	LossNone LossType = 0
	// LossMeanSquared is MSE
	LossMeanSquared LossType = 1
)

// Loss is satisfied by loss functions
type Loss interface {
	F(estimate, ideal float64) float64
	Cf(estimate, ideal [][]float64) float64
}

// MeanSquared in MSE loss
type MeanSquared struct{}

// F is MSE(...)
func (l MeanSquared) F(estimate, ideal float64) float64 {
	d := estimate - ideal
	return (d * d) * 0.5
}

// Cf is MSE(...)
func (l MeanSquared) Cf(estimate, ideal [][]float64) float64 {
	if len(estimate) == 0 || len(estimate[0]) == 0 {
		return 0
	}
	var sum float64
	for i := 0; i < len(estimate); i++ {
		estRow := estimate[i]
		idealRow := ideal[i]
		for j := 0; j < len(estRow); j++ {
			diff := estRow[j] - idealRow[j]
			sum += diff * diff
		}
	}
	return sum / float64(len(estimate)*len(estimate[0]))
}
