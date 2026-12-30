package kafn

import (
	"math"

	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
)

func Test_BoundedRegression(t *testing.T) {
	Rand.Seed(0)

	funcs := []func(float64) float64{
		func(x float64) float64 { return math.Sin(x) },
		func(x float64) float64 { return math.Pow(x, 2) },
		func(x float64) float64 { return math.Sqrt(x) },
	}

	for z, f := range funcs {

		data := Examples{}
		for i := 0.0; i < 1; i += 0.05 {
			data = append(data, Example{Input: []float64{i}, Response: []float64{f(i)}})
		}
		n := NewNeural(&Config{
			Inputs:  1,
			Outputs: 1,
		})

		trainer := NewTrainer(n.Config.LossPrecision, 100, runtime.NumCPU())
		trainer.Train(n, data, nil, 15)

		tests := []float64{0.0, 0.1, 0.25, 0.5, 0.75, 0.9}
		for _, x := range tests {
			predict := n.Predict([]float64{x})[0]
			assert.InEpsilon(t, f(x)+1, predict+1, 0.1, "Response: %v; Predict: %v | %v; %v", f(x), predict, x, z)
		}
	}
}

func Test_RegressionLinearOuts(t *testing.T) {
	Rand.Seed(0)

	squares := Examples{}

	for i := 0.0; i < 100.0; i++ {
		squares = append(squares, Example{Input: []float64{i}, Response: []float64{math.Sqrt(1 + i)}})
	}

	n := NewNeural(&Config{
		Inputs:  1,
		Outputs: 1,
	})

	trainer := NewTrainer(n.Config.LossPrecision, 25, runtime.NumCPU())
	trainer.Train(n, squares, squares, 25)

	for i := 0; i < 100; i++ {
		x := float64(i + 1)
		assert.InEpsilon(t, math.Sqrt(x+1)+1, n.Predict([]float64{x})[0]+1, 0.1, "for %+v want: %+v have: %+v\n", x, math.Sqrt(x)+1, n.Predict([]float64{x})[0]+1)
	}
}

func Test_Training(t *testing.T) {
	Rand.Seed(0)

	data := Examples{
		{[]float64{0.1}, []float64{0}},
		{[]float64{0.1}, []float64{0}},
		{[]float64{0.1}, []float64{0}},
		{[]float64{0.9}, []float64{1}},
		{[]float64{0.9}, []float64{1}},
	}

	n := NewNeural(&Config{
		Inputs:  1,
		Outputs: 1,
	})

	trainer := NewTrainer(n.Config.LossPrecision, 0, runtime.NumCPU())
	trainer.Train(n, data, nil, 6)

	v := n.Predict([]float64{0})
	assert.InEpsilon(t, 1.1, v[0]+1, 0.1)
	v = n.Predict([]float64{1})
	assert.InEpsilon(t, 1.9, v[0]+1, 0.1)
}

var data Examples

func init() {
	data = []Example{
		{[]float64{2.7810836, 2.550537003}, []float64{0}},
		{[]float64{1.465489372, 2.362125076}, []float64{0}},
		{[]float64{3.396561688, 4.400293529}, []float64{0}},
		{[]float64{1.38807019, 1.850220317}, []float64{0}},
		{[]float64{3.06407232, 3.005305973}, []float64{0}},
		{[]float64{7.627531214, 2.759262235}, []float64{1}},
		{[]float64{5.332441248, 2.088626775}, []float64{1}},
		{[]float64{6.922596716, 1.77106367}, []float64{1}},
		{[]float64{8.675418651, -0.242068655}, []float64{1}},
		{[]float64{7.673756466, 3.508563011}, []float64{1}},
	}
}

func Test_Prediction(t *testing.T) {
	Rand.Seed(0)

	n := NewNeural(&Config{
		Inputs:  2,
		Outputs: 1,
	})
	trainer := NewTrainer(n.Config.LossPrecision, 1, runtime.NumCPU())

	trainer.Train(n, data, data, 15)

	for _, d := range data {
		assert.InEpsilon(t, n.Predict(d.Input)[0]+1, d.Response[0]+1, 0.1)
	}
}

func Test_CrossVal(t *testing.T) {
	Rand.Seed(0)

	n := NewNeural(&Config{
		Inputs:  2,
		Outputs: 1,
	})

	trainer := NewTrainer(n.Config.LossPrecision, 0, runtime.NumCPU())
	trainer.Train(n, data, data, 15)

	for _, d := range data {
		assert.InEpsilon(t, n.Predict(d.Input)[0]+1, d.Response[0]+1, 0.1)
		assert.InEpsilon(t, 1, crossValidate(n, data)+1, 0.01)
	}
}

func Test_MultiClass(t *testing.T) {
	Rand.Seed(0)

	var data = []Example{
		{[]float64{2.7810836, 2.550537003}, []float64{0.9, 0.1}},
		{[]float64{1.465489372, 2.362125076}, []float64{0.9, 0.1}},
		{[]float64{3.396561688, 4.400293529}, []float64{0.9, 0.1}},
		{[]float64{1.38807019, 1.850220317}, []float64{0.9, 0.1}},
		{[]float64{3.06407232, 3.005305973}, []float64{0.9, 0.1}},
		{[]float64{7.627531214, 2.759262235}, []float64{0.1, 0.9}},
		{[]float64{5.332441248, 2.088626775}, []float64{0.1, 0.9}},
		{[]float64{6.922596716, 1.77106367}, []float64{0.1, 0.9}},
		{[]float64{8.675418651, -0.242068655}, []float64{0.1, 0.9}},
		{[]float64{7.673756466, 3.508563011}, []float64{0.1, 0.9}},
	}

	n := NewNeural(&Config{
		Inputs:        2,
		Outputs:       2,
		Loss:          LossMeanSquared,
		Degree:        1,
		LossPrecision: 12,
	})

	trainer := NewTrainer(n.Config.LossPrecision, 100, runtime.NumCPU())
	trainer.Train(n, data, data, 2000)

	for _, d := range data {
		est := n.Predict(d.Input)
		assert.InEpsilon(t, 1.0, TotalError(est), 0.002)
		if d.Response[0] == 1.0 {
			assert.InEpsilon(t, n.Predict(d.Input)[0]+1, d.Response[0]+1, 0.1)
		} else {
			assert.InEpsilon(t, n.Predict(d.Input)[1]+1, d.Response[1]+1, 0.1)
		}
		assert.InEpsilon(t, 1, crossValidate(n, data)+1, 0.01)
	}

}

func Test_or(t *testing.T) {
	Rand.Seed(0)

	n := NewNeural(&Config{
		Inputs:  2,
		Outputs: 1,
	})
	permutations := Examples{
		{[]float64{0, 0}, []float64{0}},
		{[]float64{1, 0}, []float64{1}},
		{[]float64{0, 1}, []float64{1}},
		{[]float64{1, 1}, []float64{1}},
	}

	trainer := NewTrainer(n.Config.LossPrecision, 10, runtime.NumCPU())

	trainer.Train(n, permutations, permutations, 25)

	for _, perm := range permutations {
		assert.Equal(t, math.Round(n.Predict(perm.Input)[0]), perm.Response[0])
	}
}

func Test_xor(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{
		Inputs:  2,
		Outputs: 1,
	})
	permutations := Examples{
		{[]float64{0, 0}, []float64{0}},
		{[]float64{1, 0}, []float64{1}},
		{[]float64{0, 1}, []float64{1}},
		{[]float64{1, 1}, []float64{0}},
	}

	trainer := NewTrainer(n.Config.LossPrecision, 50, runtime.NumCPU())
	trainer.Train(n, permutations, permutations, 500)

	for _, perm := range permutations {
		assert.InEpsilon(t, n.Predict(perm.Input)[0]+1, perm.Response[0]+1, 0.2, "input: %+v; want: %+v have: %+v\n", perm.Input, n.Predict(perm.Input)[0]+1, perm.Response[0]+1)
	}
}

func Test_essential(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{
		Inputs:        2,
		Outputs:       1,
		Degree:        1,
		LossPrecision: 12,
	})
	permutations := Examples{
		{[]float64{0.1, 0.1}, []float64{0.1}},
		{[]float64{0.9, 0.1}, []float64{0.9}},
		{[]float64{0.1, 0.9}, []float64{0.1}},
		{[]float64{0.9, 0.9}, []float64{0.9}},
	}

	trainer := NewTrainer(n.Config.LossPrecision, 1000, runtime.NumCPU())
	trainer.SetPrefix("essential ")
	n.Dot("essential-test-0.dot")
	trainer.Train(n, permutations, permutations, 5000)

	trainer.Train(n, permutations, permutations, 5000)

	n.Dot("essential-test.dot")
	n.SaveReadable("essential-test.neural")
	trainer.Save("essential-test.trainer")

	for _, perm := range permutations {
		assert.InEpsilon(t, n.Predict(perm.Input)[0]+1, perm.Response[0]+1, 0.2, "input: %+v; want: %+v have: %+v\n", perm.Input, n.Predict(perm.Input)[0]+1, perm.Response[0]+1)
	}
}

func Test_essential_tabulated(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{
		Inputs:        2,
		Outputs:       1,
		Degree:        1,
		LossPrecision: 12,
	})
	permutations := Examples{
		{[]float64{0.1, 0.1}, []float64{0.1}},
		{[]float64{0.9, 0.1}, []float64{0.9}},
		{[]float64{0.1, 0.9}, []float64{0.1}},
		{[]float64{0.9, 0.9}, []float64{0.9}},
	}

	trainer := NewTrainer(n.Config.LossPrecision, 1000, runtime.NumCPU())
	trainer.SetPrefix("essential-tabulated ")
	n.Dot("essential-tabulated-test-0.dot")
	n.SaveReadable("essential-tabulated-test-0.neural")
	trainer.Train(n, permutations, permutations, 5000)

	trainer.Train(n, permutations, permutations, 5000)

	n.Dot("essential-tabulated-test.dot")
	n.SaveReadable("essential-tabulated-test.neural")
	trainer.Save("essential-tabulated-test.trainer")

	for _, perm := range permutations {
		assert.InEpsilon(t, n.Predict(perm.Input)[0]+1, perm.Response[0]+1, 0.2, "input: %+v; want: %+v have: %+v\n", perm.Input, n.Predict(perm.Input)[0]+1, perm.Response[0]+1)
	}
}

func Test_RHW(t *testing.T) {
	Rand.Seed(0)

	c := Config{
		Degree:        1,
		Inputs:        6,
		Outputs:       1,
		LossPrecision: 12,
	}
	n := NewNeural(&c)
	permutations := Examples{
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.1, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.5, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.5, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},

		{[]float64{0.5, 0.1, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.1, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.1, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.5, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, []float64{.5}},
	}

	n.SaveReadable("rhw-test-pre.neural")
	n.Save("rhw-test.dump")
	trainer := NewTrainer(n.Config.LossPrecision, 1, runtime.NumCPU())
	trainer.SetPrefix("RHW ")
	trainer.Train(n, permutations, permutations, 200)
	trainer.Save("rhw-test.trainer")

	n.Dot("rhw-test.dot")
	for _, p := range permutations {
		predict := n.Predict(p.Input)[0]
		assert.InEpsilon(t, 1+p.Response[0], 1+predict, 0.35, "Response: %v; Predict: %v | %v", p.Response[0], predict, p.Input)
	}
	n.SaveReadable("rhw-test-post.neural")

	x := 700.0
	for i := 0; i < 20; i++ {
		r := 1 / (1 + math.Exp(x))
		t.Logf(" oo %v :: %v | %v | %v\n", x, r, 1-r, r*(1-r))
		x += 1.0
	}
	t.Logf(" Of -Inf: %v\n", 1/(1+math.Inf(-1)))

	for x := -10; x > -24; x-- {
		y := math.Pow(10, float64(x))
		t.Logf(" dd %v :: %v  %v\n", x, y, 1.0-y)
	}
}

func Test_RHW_tabulated(t *testing.T) {
	Rand.Seed(0)

	c := Config{
		Degree:        1,
		Inputs:        6,
		Outputs:       1,
		LossPrecision: 12,
	}
	n := NewNeural(&c)
	permutations := Examples{
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.1, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.1, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.5, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.5, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.5, 0.1}, []float64{.5}},
		{[]float64{0.1, 0.5, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},

		{[]float64{0.5, 0.1, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.1, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.1, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.1, 0.5, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.1, 0.5, 0.5}, []float64{.5}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.1, 0.5, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.1, 0.5, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.1, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.1, 0.5}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.1}, []float64{0.1}},
		{[]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, []float64{.5}},
	}

	n.SaveReadable("rhw-tabled-test-pre.neural")
	n.Save("rhw-tabled-test.dump")
	trainer := NewTrainer(n.Config.LossPrecision, 1, runtime.NumCPU())
	trainer.SetPrefix("RHW-tabulated ")
	trainer.Train(n, permutations, permutations, 200)
	trainer.Save("rhw-tabled-test.trainer")

	n.Net("rhw-tabled-test.net")
	n.Dot("rhw-tabled-test.dot")
	for _, p := range permutations {
		predict := n.Predict(p.Input)[0]
		assert.InEpsilon(t, 1+p.Response[0], 1+predict, 0.35, "Response: %v; Predict: %v | %v", p.Response[0], predict, p.Input)
	}
	n.SaveReadable("rhw-tabled-test-post.neural")

}

func Test_Trainer_OptionsAndEdgeCases(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{Inputs: 1, Outputs: 1, Smooth: true})

	// Default precision = 4 when 0 is passed
	trainer := NewTrainer(0, 0, 0)
	trainer.SetPrefix("test-prefix")

	// Early return on empty examples
	assert.NotPanics(t, func() {
		trainer.Train(n, Examples{}, nil, 10)
	})

	// Train with Smooth = true
	ex := Examples{{Input: []float64{0.1}, Response: []float64{0.2}}}
	assert.NotPanics(t, func() {
		trainer.Train(n, ex, ex, 1)
	})
}

func Test_Trainer_ReuseDifferentTopologiesParallel(t *testing.T) {
	Rand.Seed(0)
	trainer := NewTrainer(4, 0, 4)

	makeExamples := func(count, inputs, outputs int) Examples {
		ex := make(Examples, count)
		for i := range ex {
			in := make([]float64, inputs)
			out := make([]float64, outputs)
			for j := range in {
				in[j] = float64(i+j) / float64(count)
			}
			for j := range out {
				out[j] = float64(j+1) * 0.25
			}
			ex[i] = Example{Input: in, Response: out}
		}
		return ex
	}

	// 1. Small network (1 in, 1 out)
	n1 := NewNeural(&Config{Inputs: 1, Outputs: 1})
	ex1 := makeExamples(160, 1, 1)
	assert.NotPanics(t, func() {
		trainer.Train(n1, ex1, ex1, 2)
	})

	// 2. More outputs (1 in, 3 out) - previously panicked on stale workerCtx
	n2 := NewNeural(&Config{Inputs: 1, Outputs: 3})
	ex2 := makeExamples(160, 1, 3)
	assert.NotPanics(t, func() {
		trainer.Train(n2, ex2, ex2, 2)
	})

	// 3. More inputs with same output count (4 in, 3 out) - previously used stale workerCtx & workerLosses[w].loss[0]
	n3 := NewNeural(&Config{Inputs: 4, Outputs: 3})
	ex3 := makeExamples(160, 4, 3)
	assert.NotPanics(t, func() {
		trainer.Train(n3, ex3, ex3, 2)
	})

	// 4. Verify worker contexts match n3 topology
	for _, ctx := range trainer.workerCtx {
		assert.True(t, n3.contextMatches(ctx))
	}
	for _, wl := range trainer.workerLosses {
		assert.True(t, lossMatches(wl.loss, n3.Layers))
	}
}

func Test_Trainer_ZeroErrorDoesNotEvictPoints(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{Inputs: 1, Outputs: 1})
	target := n.Predict([]float64{0.5})[0]
	ex := Examples{{Input: []float64{0.5}, Response: []float64{target}}}

	trainer := NewTrainer(4, 0, 1)
	trainer.Train(n, ex, nil, 5)

	got := n.Predict([]float64{0.5})[0]
	assert.False(t, math.IsNaN(got), "converged example points must not be evicted by Epoch")
	assert.InDelta(t, target, got, 1e-12)
}

func Test_Trainer_ParallelAggregatesDeltas(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{Inputs: 1, Outputs: 1})

	// Build two conflicting targets at the same input across multiple parallel workers.
	// Using enough identical examples (160) ensures P > 1 (parallel path).
	base := n.Predict([]float64{0.5})[0]
	targetA := base + 1.0
	targetB := base - 0.4
	expected := (targetA + targetB) * 0.5

	ex := make(Examples, 160)
	for i := 0; i < 80; i++ {
		ex[i] = Example{Input: []float64{0.5}, Response: []float64{targetA}}
	}
	for i := 80; i < 160; i++ {
		ex[i] = Example{Input: []float64{0.5}, Response: []float64{targetB}}
	}

	trainer := NewTrainer(4, 0, 4)
	trainer.Train(n, ex, nil, 1)

	got := n.Predict([]float64{0.5})[0]
	// With last-writer-wins this would equal targetB (base - 0.4).
	// With summed raw deltas this would explode far away from both targets.
	assert.InDelta(t, expected, got, 1e-9, "parallel epoch must average deltas instead of last-writer-wins")
}
