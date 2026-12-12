// File: internal/inference/pool.go
// Module: inference — sync.Pool allocator for zero-GC RGB/RGBA letterbox & NCHW float32 buffers.
// Inputs: target model input dimensions (width, height).
// Outputs: pooled *image.RGBA canvas and []float32 NCHW tensor buffers.
// Dependencies: image, image/color, sync (standard library only).

package inference

import (
	"image"
	"image/color"
	"sync"
)

// letterboxGray matches Ultralytics / reference ONNX backend RGB(114, 114, 114).
var letterboxGray = color.RGBA{R: 114, G: 114, B: 114, A: 255}

// BufferPool recycles letterbox RGBA images and NCHW float32 tensor slices for one model shape.
type BufferPool struct {
	width      int
	height     int
	tensorPool sync.Pool
	imagePool  sync.Pool
}

// NewBufferPool creates a pool sized for [1, 3, height, width] inference inputs.
func NewBufferPool(width, height int) *BufferPool {
	if width <= 0 {
		width = 416
	}
	if height <= 0 {
		height = 256
	}
	tensorLen := 3 * width * height
	p := &BufferPool{width: width, height: height}
	p.tensorPool = sync.Pool{
		New: func() any {
			buf := make([]float32, tensorLen)
			return &buf
		},
	}
	p.imagePool = sync.Pool{
		New: func() any {
			return image.NewRGBA(image.Rect(0, 0, width, height))
		},
	}
	return p
}

// GetTensor borrows a float32 slice of length 3*width*height from the pool.
func (p *BufferPool) GetTensor() *[]float32 {
	bufPtr := p.tensorPool.Get().(*[]float32)
	needed := 3 * p.width * p.height
	if len(*bufPtr) != needed {
		buf := make([]float32, needed)
		return &buf
	}
	return bufPtr
}

// PutTensor returns a borrowed float32 slice to the pool.
func (p *BufferPool) PutTensor(bufPtr *[]float32) {
	if bufPtr == nil || len(*bufPtr) != 3*p.width*p.height {
		return
	}
	p.tensorPool.Put(bufPtr)
}

// GetImage borrows an RGBA canvas pre-filled with letterbox gray (114, 114, 114).
func (p *BufferPool) GetImage() *image.RGBA {
	img := p.imagePool.Get().(*image.RGBA)
	fillRGBA(img, letterboxGray)
	return img
}

// PutImage returns a borrowed RGBA canvas to the pool.
func (p *BufferPool) PutImage(img *image.RGBA) {
	if img == nil || img.Bounds().Dx() != p.width || img.Bounds().Dy() != p.height {
		return
	}
	p.imagePool.Put(img)
}

func fillRGBA(img *image.RGBA, c color.RGBA) {
	pix := img.Pix
	if len(pix) < 4 {
		return
	}
	pix[0], pix[1], pix[2], pix[3] = c.R, c.G, c.B, c.A
	for bp := 4; bp < len(pix); bp *= 2 {
		copy(pix[bp:], pix[:bp])
	}
}
