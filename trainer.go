package kafn

import (
	"math"
	"os"
	"sync"
	"time"

	"github.com/theothertomelliott/acyclic"
)

type workerLoss struct {
	loss [][]float64
}

type synapsePointUpdate struct {
	syn    *SynapseTabulated
	inVal  float64
	newOut float64
}

// OnlineTrainer is a basic, online network trainer
type OnlineTrainer struct {
	*internal
	printer       *StatsPrinter
	verbosity     int
	parallelism   int
	seqCtx        *Context
	workerCtx     []*Context
	workerDeltas  [][]float64
	workerLosses  []workerLoss
	workerUpdates [][]synapsePointUpdate
}

// NewTrainer creates a new trainer
func NewTrainer(precision, verbosity, parallelism int) *OnlineTrainer {
	if precision == 0 {
		precision = 4
	}
	if parallelism < 0 {
		parallelism = 0
	}
	return &OnlineTrainer{
		printer:     NewStatsPrinter(precision),
		verbosity:   verbosity,
		parallelism: parallelism,
	}
}

type internal struct {
	E      [][]float64
	deltas []float64
	loss   Loss
}

func newE(layers []*Layer) [][]float64 {
	E := make([][]float64, len(layers))
	for i, l := range layers {
		E[i] = make([]float64, len(l.Neurons))
	}
	return E
}

func newTraining(layers []*Layer, lossType LossType) *internal {
	var numOut int
	if len(layers) > 0 {
		numOut = len(layers[len(layers)-1].Neurons)
	}
	return &internal{
		E:      newE(layers),
		deltas: make([]float64, numOut),
		loss:   GetLoss(lossType),
	}
}

func (t *OnlineTrainer) initTraining(layers []*Layer, lossType LossType) {
	var numOut int
	if len(layers) > 0 {
		numOut = len(layers[len(layers)-1].Neurons)
	}
	if t.internal != nil && len(t.E) == len(layers) && len(t.deltas) == numOut {
		for i, l := range layers {
			if len(t.E[i]) == len(l.Neurons) {
				for j := range t.E[i] {
					t.E[i][j] = 0
				}
			} else {
				t.E[i] = make([]float64, len(l.Neurons))
			}
		}
		for i := range t.deltas {
			t.deltas[i] = 0
		}
		t.loss = GetLoss(lossType)
		return
	}
	t.internal = newTraining(layers, lossType)
}

func lossMatches(loss [][]float64, layers []*Layer) bool {
	if len(loss) != len(layers) {
		return false
	}
	for i, l := range layers {
		if len(loss[i]) != len(l.Neurons) {
			return false
		}
	}
	return true
}

func (t *OnlineTrainer) getSeqContext(n *Neural) *Context {
	if n.contextMatches(t.seqCtx) {
		return t.seqCtx
	}
	t.seqCtx = n.NewContext()
	return t.seqCtx
}

func (t *OnlineTrainer) ensureWorkers(n *Neural, P, numOut int) {
	if len(t.workerCtx) < P {
		workerCtx := make([]*Context, P)
		copy(workerCtx, t.workerCtx)
		t.workerCtx = workerCtx

		workerDeltas := make([][]float64, P)
		copy(workerDeltas, t.workerDeltas)
		t.workerDeltas = workerDeltas

		workerLosses := make([]workerLoss, P)
		copy(workerLosses, t.workerLosses)
		t.workerLosses = workerLosses

		workerUpdates := make([][]synapsePointUpdate, P)
		copy(workerUpdates, t.workerUpdates)
		t.workerUpdates = workerUpdates
	}
	for w := 0; w < P; w++ {
		if !n.contextMatches(t.workerCtx[w]) {
			t.workerCtx[w] = n.NewContext()
		}
		if len(t.workerDeltas[w]) != numOut {
			t.workerDeltas[w] = make([]float64, numOut)
		}
		if !lossMatches(t.workerLosses[w].loss, n.Layers) {
			t.workerLosses[w] = workerLoss{loss: newE(n.Layers)}
		}
	}
}

// Set new output prefix
func (t *OnlineTrainer) SetPrefix(prefix string) {
	t.printer.SetPrefix(prefix)
}

// Train trains n
func (t *OnlineTrainer) Train(n *Neural, examples, validation Examples, iterations uint32) {
	if len(examples) == 0 {
		return
	}

	t.initTraining(n.Layers, n.Config.Loss)

	if t.verbosity > 0 && len(validation) > 0 {
		t.printer.Init(n)
	}

	ts := time.Now()

	if n.Config.Smooth {
		n.Smooth()
	}

	P := t.parallelism
	if P <= 0 {
		P = 1
	}
	if len(examples) < 128 || P > len(examples)/16 {
		P = max(1, len(examples)/32)
	}

	var seqCtx *Context
	if P <= 1 {
		seqCtx = t.getSeqContext(n)
	}

	outLayerIdx := len(n.Layers) - 1
	numOut := len(n.Layers[outLayerIdx].Neurons)

	var chunks []Examples
	if P > 1 {
		chunks = examples.SplitN(P)
		t.ensureWorkers(n, P, numOut)
	}

	for i := uint32(1); i <= iterations; i++ {
		n.Config.Epoch++
		isReporting := (t.verbosity > 0 && i%uint32(t.verbosity) == 0 && len(validation) > 0) || i == iterations
		if isReporting {
			for k := range t.E {
				for j := range t.E[k] {
					t.E[k][j] = 0
				}
			}
		}
		if P <= 1 {
			for j := 0; j < len(examples); j++ {
				t.learnCtx(n, examples[j], isReporting, seqCtx, outLayerIdx, numOut)
			}
		} else {
			t.trainEpochParallel(n, chunks, isReporting, P, outLayerIdx, numOut)
		}
		if isReporting {
			invLen := 1.0 / float64(len(examples))
			for e := range t.E {
				for j := range t.E[e] {
					t.E[e][j] *= invLen
				}
			}
			if t.verbosity > 0 && i%uint32(t.verbosity) == 0 && len(validation) > 0 {
				n.TotalError = TotalError(t.E[len(n.Layers)-1])
				t.printer.PrintProgress(n, validation, time.Since(ts), i)
			}
		}
		t.epoch(n, uint32(n.Config.Epoch))
	}
	if P <= 1 && seqCtx != nil {
		n.applyContext(seqCtx)
	}
	n.TotalError = TotalError(t.E[len(n.Layers)-1])
}

func (t *OnlineTrainer) trainEpochParallel(n *Neural, chunks []Examples, isReporting bool, P, outLayerIdx, numOut int) {
	var wg sync.WaitGroup
	wg.Add(P)
	for p := 0; p < P; p++ {
		go func(workerIdx int, workerExamples Examples) {
			defer wg.Done()
			ctx := t.workerCtx[workerIdx]
			deltas := t.workerDeltas[workerIdx]
			localE := t.workerLosses[workerIdx].loss

			if isReporting {
				for layerIdx := range localE {
					for neuronIdx := range localE[layerIdx] {
						localE[layerIdx][neuronIdx] = 0
					}
				}
			}

			workerBatch := t.workerUpdates[workerIdx][:0]
			for _, e := range workerExamples {
				err := n.ForwardCtx(e.Input, ctx)
				if err != nil {
					continue
				}

				needsUpdate := false
				outSums := ctx.LayerSums[outLayerIdx]
				for k := 0; k < numOut; k++ {
					errVal := e.Response[k] - outSums[k]
					deltas[k] = errVal
					if isReporting {
						localE[outLayerIdx][k] += t.loss.F(outSums[k], e.Response[k])
					}
					if errVal != 0 {
						needsUpdate = true
					}
				}

				if needsUpdate {
					workerBatch = t.computeSynapseUpdates(n, deltas, ctx, outLayerIdx, workerBatch)
				}
			}

			t.workerUpdates[workerIdx] = workerBatch
		}(p, chunks[p])
	}
	wg.Wait()

	epoch := n.Config.Epoch
	for w := 0; w < P; w++ {
		for _, u := range t.workerUpdates[w] {
			u.syn.AddPoint(u.inVal, u.newOut, epoch)
		}
		t.workerUpdates[w] = t.workerUpdates[w][:0]
	}

	if isReporting {
		for _, wl := range t.workerLosses[:P] {
			for layerIdx := range t.E {
				for neuronIdx := range t.E[layerIdx] {
					t.E[layerIdx][neuronIdx] += wl.loss[layerIdx][neuronIdx]
				}
			}
		}
	}
}

func (t *OnlineTrainer) learnCtx(n *Neural, e Example, recordLoss bool, ctx *Context, outLayerIdx, numOut int) {
	if err := n.ForwardCtx(e.Input, ctx); err != nil {
		return
	}
	outSums := ctx.LayerSums[outLayerIdx]

	needsUpdate := false
	for k := 0; k < numOut; k++ {
		errVal := e.Response[k] - outSums[k]
		t.deltas[k] = errVal
		if recordLoss {
			t.E[outLayerIdx][k] += t.loss.F(outSums[k], e.Response[k])
		}
		if errVal != 0 {
			needsUpdate = true
		}
	}
	if needsUpdate {
		t.updateFromCtx(n, t.deltas, ctx, outLayerIdx)
	}
}

// Set epoch for Tabulated Activations
func (t *OnlineTrainer) epoch(neural *Neural, epoch uint32) {
	for i := len(neural.Layers) - 1; i >= 1; i-- {
		l := neural.Layers[i]
		for _, n := range l.Neurons {
			if l.S == SynapseTypeTabulated {
				for _, s := range n.TabulatedIn {
					s.Epoch(epoch)
				}
			}
		}
	}

}

func (t *OnlineTrainer) computeSynapseUpdates(neural *Neural, errors []float64, ctx *Context, outLayerIdx int, buf []synapsePointUpdate) []synapsePointUpdate {
	l := neural.Layers[outLayerIdx]
	l0Sums := ctx.LayerSums[0]

	for i, n := range l.Neurons {
		numIn := len(n.TabulatedIn)
		if numIn == 0 {
			continue
		}

		tabOut := ctx.TabulatedIn[i]
		bound := math.Copysign(0.5, errors[i]) / float64(numIn) / float64(neural.Config.Epoch+1)
		remainingError := maxAbs(errors[i], bound)

		if numIn == 1 {
			_, newOut := calcSynapseUpdate(0, numIn, tabOut[0], 0, false, remainingError)
			buf = append(buf, synapsePointUpdate{syn: n.TabulatedIn[0], inVal: l0Sums[0], newOut: newOut})
			continue
		}

		// First boundary synapse
		rem, newOut := calcSynapseUpdate(0, numIn, tabOut[0], tabOut[1], true, remainingError)
		remainingError = rem
		buf = append(buf, synapsePointUpdate{syn: n.TabulatedIn[0], inVal: l0Sums[0], newOut: newOut})

		// Interior synapses
		for idx := 1; idx < numIn-1; idx++ {
			synapse := n.TabulatedIn[idx]
			inVal := l0Sums[idx]
			currentOut := tabOut[idx]

			inL := l0Sums[idx-1]
			inR := l0Sums[idx+1]
			outL := tabOut[idx-1]
			outR := tabOut[idx+1]

			distL := math.Abs(inL - inVal)
			distR := math.Abs(inR - inVal)
			zeroL := distL < 1e-15
			zeroR := distR < 1e-15

			var weightedAvg float64
			if zeroL && zeroR {
				weightedAvg = (outL + outR) * 0.5
			} else if zeroL {
				weightedAvg = outL
			} else if zeroR {
				weightedAvg = outR
			} else {
				weightedAvg = (outL*distR + outR*distL) / (distL + distR)
			}
			rem, newOut := calcSynapseUpdate(idx, numIn, currentOut, weightedAvg, true, remainingError)
			remainingError = rem
			buf = append(buf, synapsePointUpdate{syn: synapse, inVal: inVal, newOut: newOut})
		}

		// Last boundary synapse
		_, newOut = calcSynapseUpdate(numIn-1, numIn, tabOut[numIn-1], tabOut[numIn-2], true, remainingError)
		buf = append(buf, synapsePointUpdate{syn: n.TabulatedIn[numIn-1], inVal: l0Sums[numIn-1], newOut: newOut})
	}
	return buf
}

func (t *OnlineTrainer) updateFromCtx(neural *Neural, errors []float64, ctx *Context, outLayerIdx int) {
	l := neural.Layers[outLayerIdx]
	l0Sums := ctx.LayerSums[0]

	for i, n := range l.Neurons {
		numIn := len(n.TabulatedIn)
		if numIn == 0 {
			continue
		}

		tabOut := ctx.TabulatedIn[i]
		bound := math.Copysign(0.5, errors[i]) / float64(numIn) / float64(neural.Config.Epoch+1)
		remainingError := maxAbs(errors[i], bound)

		if numIn == 1 {
			applySynapseUpdateCtx(0, numIn, n.TabulatedIn[0], l0Sums[0], tabOut[0], 0, false, remainingError, neural.Config.Epoch)
			continue
		}

		// First boundary synapse
		remainingError = applySynapseUpdateCtx(0, numIn, n.TabulatedIn[0], l0Sums[0], tabOut[0], tabOut[1], true, remainingError, neural.Config.Epoch)

		// Interior synapses
		for idx := 1; idx < numIn-1; idx++ {
			synapse := n.TabulatedIn[idx]
			inVal := l0Sums[idx]
			currentOut := tabOut[idx]

			inL := l0Sums[idx-1]
			inR := l0Sums[idx+1]
			outL := tabOut[idx-1]
			outR := tabOut[idx+1]

			distL := math.Abs(inL - inVal)
			distR := math.Abs(inR - inVal)
			zeroL := distL < 1e-15
			zeroR := distR < 1e-15

			var weightedAvg float64
			if zeroL && zeroR {
				weightedAvg = (outL + outR) * 0.5
			} else if zeroL {
				weightedAvg = outL
			} else if zeroR {
				weightedAvg = outR
			} else {
				weightedAvg = (outL*distR + outR*distL) / (distL + distR)
			}
			remainingError = applySynapseUpdateCtx(idx, numIn, synapse, inVal, currentOut, weightedAvg, true, remainingError, neural.Config.Epoch)
		}

		// Last boundary synapse
		applySynapseUpdateCtx(numIn-1, numIn, n.TabulatedIn[numIn-1], l0Sums[numIn-1], tabOut[numIn-1], tabOut[numIn-2], true, remainingError, neural.Config.Epoch)
	}
}

func maxAbs(a, b float64) float64 {
	if math.Abs(a) >= math.Abs(b) {
		return a
	}
	return b
}

func calcSynapseUpdate(idx, numIn int, currentOut, weightedAvg float64, hasNeighbours bool, remainingError float64) (float64, float64) {
	gap := remainingError / float64(numIn-idx)
	if hasNeighbours {
		gap = (gap + (weightedAvg - currentOut)) * 0.5
	}
	newOut := currentOut + gap
	if newOut == currentOut && gap != 0 {
		if gap > 0 {
			newOut = math.Nextafter(currentOut, math.Inf(1))
		} else {
			newOut = math.Nextafter(currentOut, math.Inf(-1))
		}
	}
	if newOut == 0 {
		newOut = math.SmallestNonzeroFloat64
	}
	rem := remainingError - (newOut - currentOut)
	return rem, newOut
}

func applySynapseUpdateCtx(idx, numIn int, synapse *SynapseTabulated, inVal, currentOut, weightedAvg float64, hasNeighbours bool, remainingError float64, epoch uint32) float64 {
	rem, newOut := calcSynapseUpdate(idx, numIn, currentOut, weightedAvg, hasNeighbours, remainingError)
	synapse.AddPoint(inVal, newOut, epoch)
	return rem
}

// Save() saves internal of the trainer in readable JSON into file specified
func (t *OnlineTrainer) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	acyclic.Fprint(f, t.internal)
	return nil
}
