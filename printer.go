package kafn

import (
	"fmt"
	"log"
	"sync"
	"text/tabwriter"
	"time"
)

// StatsPrinter prints training progress
type StatsPrinter struct {
	w      *tabwriter.Writer
	prefix string
}

// NewStatsPrinter creates a StatsPrinter
func NewStatsPrinter(precision int) *StatsPrinter {
	width := precision + 10
	if width < 16 {
		width = 16
	}
	return &StatsPrinter{tabwriter.NewWriter(log.Writer(), width, 0, 2, ' ', 0), ""}
}

// SetPrefix set new prefix
func (p *StatsPrinter) SetPrefix(prefix string) {
	p.prefix = prefix
}

// Init initializes printer
func (p *StatsPrinter) Init(n *Neural) {
	if n == nil || n.Config == nil {
		return
	}
	_, _ = fmt.Fprintf(p.w, "%s\tEpochs\tElapsed\tError\tLoss (%s)\n", p.prefix, n.Config.Loss)
	_, _ = fmt.Fprintf(p.w, "%s\t---\t---\t---\t---\n", p.prefix)
	_ = p.w.Flush()
}

// PrintProgress prints the current state of training
func (p *StatsPrinter) PrintProgress(n *Neural, validation Examples, elapsed time.Duration, iteration uint32) {
	var epoch uint32
	precision := 4
	if n != nil && n.Config != nil {
		epoch = n.Config.Epoch
		if n.Config.LossPrecision > 0 {
			precision = n.Config.LossPrecision
		}
	}
	_, _ = fmt.Fprintf(p.w, "%s\t%d (%d)\t%s\t%.*e\t%.*e\n", p.prefix,
		iteration, epoch,
		elapsed.String(),
		precision, n.TotalError,
		precision, crossValidate(n, validation))
	_ = p.w.Flush()
}

func crossValidate(n *Neural, validation Examples) float64 {
	if n == nil || len(validation) == 0 || len(n.Layers) == 0 {
		return 0
	}
	numOut := len(n.Layers[len(n.Layers)-1].Neurons)
	predictions := make([][]float64, len(validation))
	responses := make([][]float64, len(validation))
	predBuf := make([]float64, len(validation)*numOut)

	if len(validation) >= 16 {
		workers := min(8, len(validation))
		chunkSize := (len(validation) + workers - 1) / workers
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			start := w * chunkSize
			end := min(start+chunkSize, len(validation))
			if start >= end {
				continue
			}
			wg.Add(1)
			go func(s, e int) {
				defer wg.Done()
				ctx := n.getContext()
				defer n.ctxPool.Put(ctx)
				for i := s; i < e; i++ {
					predSlice := predBuf[i*numOut : (i+1)*numOut]
					if err := n.PredictIntoCtx(validation[i].Input, predSlice, ctx); err != nil {
						panic(fmt.Sprintf("validation prediction failed: %v", err))
					}
					predictions[i] = predSlice
					responses[i] = validation[i].Response
				}
			}(start, end)
		}
		wg.Wait()
	} else {
		ctx := n.getContext()
		defer n.ctxPool.Put(ctx)
		for i := 0; i < len(validation); i++ {
			predSlice := predBuf[i*numOut : (i+1)*numOut]
			if err := n.PredictIntoCtx(validation[i].Input, predSlice, ctx); err != nil {
				panic(fmt.Sprintf("validation prediction failed: %v", err))
			}
			predictions[i] = predSlice
			responses[i] = validation[i].Response
		}
	}

	if n.Config == nil {
		return GetLoss(LossMeanSquared).Cf(predictions, responses)
	}
	return GetLoss(n.Config.Loss).Cf(predictions, responses)
}
