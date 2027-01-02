// SPDX-License-Identifier: GPL-3.0-only
// Additional terms: see NOTICE

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"runtime"
	"sync"
)

type V struct{ x, y, z float64 }

func (p V) plus(q V) V           { return V{p.x + q.x, p.y + q.y, p.z + q.z} }
func (p V) minus(q V) V          { return V{p.x - q.x, p.y - q.y, p.z - q.z} }
func (p V) dot(q V) float64      { return p.x*q.x + p.y*q.y + p.z*q.z }
func (p V) times(a float64) V    { return V{p.x * a, p.y * a, p.z * a} }
func (p V) unit() V              { return p.times(1 / math.Sqrt(1e-12+p.dot(p))) }
func (p V) prod(q V) V           { return V{p.x * q.x, p.y * q.y, p.z * q.z} }
func (p V) mix(q V, a float64) V { return p.plus(q.minus(p).times(cl(a))) }
func cl(x float64) float64       { return max(0., min(1., x)) }
func smooth(x float64) float64   { x = cl(x); return x * x * (3 - 2*x) }
func (p V) rgb() color.RGBA {
	return color.RGBA{uint8(min(255., max(0., p.x))), uint8(min(255., max(0., p.y))), uint8(min(255., max(0., p.z))), 255}
}

type Pt struct{ P, N, C V }
type Mat struct {
	C   V
	cat int
}
type Tri struct {
	a, b, c int
	mat     Mat
	real    byte
	lab     [3]byte
	ctr     V
}
type Obj struct {
	name      string
	pts       []Pt
	tris      []Tri
	uv        []float32
	maps      []Map
	which     []int32
	at        []float32
	keys      [][]float32
	top, tall float64
}

// A painted texture; its first row is the lowest.
type Map struct {
	w, h int
	rgb  []byte
}

func (t Map) pixel(x, y int) V {
	k := 3 * (min(t.h-1, max(0, y))*t.w + min(t.w-1, max(0, x)))
	return V{float64(t.rgb[k]), float64(t.rgb[k+1]), float64(t.rgb[k+2])}
}

func (t Map) look(uv []float32, i, j float64) V {
	x := (float64(uv[0])*(1-i-j)+float64(uv[2])*i+float64(uv[4])*j)*float64(t.w) - .5
	y := (float64(uv[1])*(1-i-j)+float64(uv[3])*i+float64(uv[5])*j)*float64(t.h) - .5
	a, b := int(math.Floor(x)), int(math.Floor(y))
	low, high := t.pixel(a, b).mix(t.pixel(a+1, b), x-float64(a)), t.pixel(a, b+1).mix(t.pixel(a+1, b+1), x-float64(a))
	return low.mix(high, y-float64(b))
}

var scene []Obj

var tex []float32
var tw, th int

func sample(u, v float64) float64 {
	x := int((u-math.Floor(u))*float64(tw)) % tw
	y := int((v-math.Floor(v))*float64(th)) % th
	return float64(tex[x+y*tw])
}

var NK, EX int

func readGrow() {
	f, err := os.Open("grow.bin")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	b := bufio.NewReaderSize(f, 1<<20)
	var h [2]int32
	binary.Read(b, binary.LittleEndian, &h)
	NK, EX = int(h[0]), int(h[1])
	for i := range scene {
		o := &scene[i]
		binary.Read(b, binary.LittleEndian, &h)
		if int(h[0]) != len(o.pts) || int(h[1]) != len(o.tris) {
			panic("grow.bin 和 geo.bin 不是一套")
		}
		for k := 0; k < NK; k++ {
			x := make([]float32, len(o.pts)*3)
			binary.Read(b, binary.LittleEndian, x)
			o.keys = append(o.keys, x)
		}
		lab, c := make([]byte, len(o.tris)*3), make([]float32, len(o.tris)*3)
		io.ReadFull(b, lab)
		binary.Read(b, binary.LittleEndian, c)
		for j := range o.tris {
			o.tris[j].lab = [3]byte(lab[j*3 : j*3+3])
			o.tris[j].ctr = V{float64(c[j*3]), float64(c[j*3+1]), float64(c[j*3+2])}
		}
	}
}

// 分区颜色：绕着竖轴走一圈色相
func region(c V, id int) V {
	h := math.Atan2(c.x, -c.y)/(2*math.Pi) + .5
	h = math.Floor(h*22)/22*1.0 + .08*float64((id*7)%5) + .04*math.Mod(math.Floor(c.z/60), 2)
	f := func(o float64) float64 { return .5 + .5*math.Cos(2*math.Pi*(h+o)) }
	g := V{f(0), f(.67), f(.33)}
	return V{70, 66, 72}.plus(g.times(165))
}
func readScene() {
	f, err := os.Open("geo.bin")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	b := bufio.NewReader(f)
	var wh [2]int32
	binary.Read(b, binary.LittleEndian, &wh)
	tw, th = int(wh[0]), int(wh[1])
	tex = make([]float32, tw*th)
	binary.Read(b, binary.LittleEndian, tex)
	for {
		var h [3]int32
		if binary.Read(b, binary.LittleEndian, &h) != nil {
			break
		}
		nm := make([]byte, h[2])
		io.ReadFull(b, nm)
		ob := Obj{name: string(nm)}
		a := make([]float32, h[0]*9)
		binary.Read(b, binary.LittleEndian, a)
		for i := 0; i < len(a); i += 9 {
			ob.pts = append(ob.pts, Pt{V{float64(a[i]), float64(a[i+1]), float64(a[i+2])}, V{float64(a[i+3]), float64(a[i+4]), float64(a[i+5])}, V{float64(a[i+6]), float64(a[i+7]), float64(a[i+8])}})
		}
		t := make([]int32, h[1]*7)
		binary.Read(b, binary.LittleEndian, t)
		for i := 0; i < len(t); i += 7 {
			ob.tris = append(ob.tris, Tri{int(t[i]), int(t[i+1]), int(t[i+2]), Mat{V{float64(t[i+3]), float64(t[i+4]), float64(t[i+5])}, int(t[i+6])}, 7, [3]byte{}, V{}})
		}
		ob.uv = make([]float32, int(h[1])*6)
		binary.Read(b, binary.LittleEndian, ob.uv)
		var maps int32
		binary.Read(b, binary.LittleEndian, &maps)
		for range maps {
			binary.Read(b, binary.LittleEndian, &wh)
			t := Map{int(wh[0]), int(wh[1]), make([]byte, 3*wh[0]*wh[1])}
			io.ReadFull(b, t.rgb)
			ob.maps = append(ob.maps, t)
		}
		if maps > 0 {
			ob.which, ob.at = make([]int32, h[1]), make([]float32, h[1]*6)
			binary.Read(b, binary.LittleEndian, ob.which)
			binary.Read(b, binary.LittleEndian, ob.at)
		}
		lo, hi := 1e9, -1e9
		for _, p := range ob.pts {
			lo, hi = min(lo, p.P.z), max(hi, p.P.z)
		}
		ob.top, ob.tall = lo, hi-lo+1e-6
		scene = append(scene, ob)
	}
}

type Pixel struct {
	depth, wire, fine, hot, raw float64
	reg                         V
	n                           V
	mat                         Mat
	owner                       int
}
type Job struct {
	Out                              string
	Ang, Tilt, Az, El, Cx, Cy, Scale float64
	W, H                             int
	Show                             [][2]float64
	Wire, Clay                       float64
}

const SS = 2
const THROUGH = 30. // how far before the lashes hair may hang and still not hide them, in pixels of the drawing

type W3 struct{ x, y, z, len float64 }

var tint = map[int]V{1: {.90, .62, .60}, 8: {.90, .62, .60}, 9: {.80, .66, .72}, 10: {.8, .55, .55}, 11: {.8, .7, .7}, 3: {.66, .37, .44}, 2: {.77, .66, .74}, 6: {.72, .55, .62}, 4: {.50, .46, .62}, 5: {.72, .46, .44}, 7: {.68, .42, .46}}

const BANDS = 10

func bands(H int, f func(lo, hi int)) {
	var wg sync.WaitGroup
	for b := 0; b < BANDS; b++ {
		wg.Add(1)
		go func() { defer wg.Done(); f(b*H/BANDS, (b+1)*H/BANDS) }()
	}
	wg.Wait()
}
func raster(pos []Pt, W, H int, tris []Tri, put func(k int, z, i, j float64, id int, d W3)) {
	bands(H, func(lo, hi int) { rasterBand(pos, W, lo, hi, tris, put) })
}
func rasterBand(pos []Pt, W, lo, hi int, tris []Tri, put func(k int, z, i, j float64, id int, d W3)) {
	for id, tri := range tris {
		p, q, h := pos[tri.a].P, pos[tri.b].P, pos[tri.c].P
		x0, x1 := max(0, int(math.Ceil(min(p.x, q.x, h.x)))), min(W-1, int(max(p.x, q.x, h.x)))
		y0, y1 := max(lo, int(math.Ceil(min(p.y, q.y, h.y)))), min(hi-1, int(math.Floor(max(p.y, q.y, h.y))))
		if x0 > x1 || y0 > y1 {
			continue
		}
		e, g := q.minus(p), h.minus(p)
		f := e.x*g.y - e.y*g.x
		if math.Abs(f) < 1e-9 {
			continue
		}
		ix, iy, jx, jy := g.y/f, -g.x/f, -e.y/f, e.x/f
		gi, gj, gk := math.Hypot(ix, iy), math.Hypot(jx, jy), math.Hypot(ix+jx, iy+jy)
		alt := 1 / max(gi, gj, gk)
		for y := y0; y <= y1; y++ {
			i := (float64(x0)-p.x)*ix + (float64(y)-p.y)*iy
			j := (float64(x0)-p.x)*jx + (float64(y)-p.y)*jy
			for x := x0; x <= x1; x++ {
				if i >= -1e-6 && j >= -1e-6 && i+j <= 1.000001 {
					put(y*W+x, p.z+i*e.z+j*g.z, i, j, id, W3{i / gi, j / gj, (1 - i - j) / gk, alt})
				}
				i += ix
				j += jx
			}
		}
	}
}
func down(a []V, W, H int, out string) {
	w, h := W/SS, H/SS
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := V{}
			for q := 0; q < SS*SS; q++ {
				c = c.plus(a[(y*SS+q/SS)*W+x*SS+q%SS])
			}
			c = c.times(1. / SS / SS).plus(V{.5, .5, .5})
			img.SetRGBA(x, y, c.rgb())
		}
	}
	f, e := os.Create(out)
	if e != nil {
		panic(e)
	}
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	enc.Encode(f, img)
	f.Close()
}

type Buf struct {
	a       []Pixel
	z       []float32
	A, B, C []V
	sh      []float32
}

func fit[T any](b []T, n int) []T {
	if cap(b) < n {
		return make([]T, n)
	}
	return b[:n]
}
func shoot(jb Job, buf *Buf) {
	W, H := jb.W*SS, jb.H*SS
	zoom := jb.Scale * SS
	sn, cs := math.Sincos(jb.Ang * math.Pi / 180)
	st, ct := math.Sincos(jb.Tilt * math.Pi / 180)
	u, v, w := V{cs, sn, 0}, V{-sn * st, cs * st, ct}, V{sn * ct, -cs * ct, st}
	sa, ca := math.Sincos(jb.Az * math.Pi / 180)
	se, ce := math.Sincos(jb.El * math.Pi / 180)
	L := V{sa * ce, -se, ca * ce}
	// 灯的画面，在相机坐标里
	const M = 2600
	const span = 1000.
	lu := V{L.z, 0, -L.x}.unit()
	lv := V{L.y*lu.z - L.z*lu.y, L.z*lu.x - L.x*lu.z, L.x*lu.y - L.y*lu.x}
	buf.sh = fit(buf.sh, M*M)
	sh := buf.sh
	for i := range sh {
		sh[i] = -1e9
	}
	buf.a = fit(buf.a, W*H)
	a := buf.a
	for i := range a {
		a[i].depth = -500
	}
	toL := func(c V) V { return V{(c.dot(lu)/span + .5) * M, (c.dot(lv)/span + .5) * M, c.dot(L)} }
	for index := range scene {
		o := &scene[index]
		sw := [2]float64{float64(NK - 1), 1}
		if jb.Show != nil {
			sw = jb.Show[index]
		}
		if sw[0] < 0 {
			continue
		}
		k0 := min(NK-2, int(sw[0]))
		kf := sw[0] - float64(k0)
		grown := sw[0] >= float64(NK-1)-1e-6
		K0, K1 := o.keys[k0], o.keys[k0+1]
		flat := 1 - smooth(sw[0]-float64(NK-2))
		pos, lp := make([]Pt, len(o.pts)), make([]Pt, len(o.pts))
		for i, p := range o.pts {
			if !grown {
				g := smooth(kf)
				m := func(j int) float64 { return float64(K0[i*3+j])*(1-g) + float64(K1[i*3+j])*g }
				p.P = V{m(0), m(1), m(2)}
			}
			q := p.P.minus(V{0, 0, 389})
			c := V{u.dot(q), v.dot(q), w.dot(q)}
			lp[i].P = toL(c)
			pos[i] = Pt{V{(c.x-jb.Cx)*zoom + float64(W)/2 - .5, (c.y-jb.Cy)*zoom + float64(H)/2 - .5, c.z}, V{u.dot(p.N), v.dot(p.N), w.dot(p.N)}, p.C}
		}
		raster(lp, M, M, o.tris, func(k int, z, i, j float64, id int, d W3) {
			if float32(z) > sh[k] {
				sh[k] = float32(z)
			}
		})
		raster(pos, W, H, o.tris, func(k int, z, i, j float64, id int, d W3) {
			tri := o.tris[id]
			if !front(z, tri.mat.cat, a[k].depth, a[k].mat.cat) {
				return
			}
			t, r, s := pos[tri.a], pos[tri.b], pos[tri.c]
			n := t.N.times(1 - i - j).plus(r.N.times(i)).plus(s.N.times(j)).unit()
			if flat > 0 {
				e, g := r.P.minus(t.P), s.P.minus(t.P)
				e.z *= zoom
				g.z *= zoom
				fn := V{e.y*g.z - e.z*g.y, e.z*g.x - e.x*g.z, e.x*g.y - e.y*g.x}.unit()
				if fn.z < 0 {
					fn = fn.times(-1)
				}
				if n.z < 0 {
					n = n.times(-1)
				}
				n = n.mix(fn, flat).unit()
			}
			if n.z < 0 {
				n = n.times(-1)
			}
			mat := tri.mat
			if mat.cat != 9 && mat.cat != 10 && t.C.x > 0 && !(mat.cat == 2 && mat.C.x < 90 && t.C.x > 190) {
				mat.C = t.C.times(1 - i - j).plus(r.C.times(i)).plus(s.C.times(j))
			}
			if ob := &scene[index]; ob.which != nil && ob.which[id] > 0 {
				mat.C = ob.maps[ob.which[id]-1].look(ob.at[id*6:], i, j)
			}
			wire, hot := 1e9, 0.
			for q, dd := range [3]float64{d.y, d.z, d.x} {
				lv := int(tri.lab[q])
				if lv == 255 {
					continue
				}
				born := float64(EX - 2 + lv)
				if lv > 0 && sw[0] <= born {
					continue
				}
				if dd < wire {
					wire = dd
				}
				if lv > 0 && sw[0] < born+1.15 && dd < [4]float64{2.4, 2.4, 1.7, 1.1}[lv]*SS {
					hot = max(hot, cl((born+1.15-sw[0])*4)*cl([4]float64{2.4, 2.4, 1.7, 1.1}[lv]*SS-dd)*[4]float64{1, 1, .85, .6}[lv])
				}
			}
			raw := 0.
			p0z := o.pts[tri.a].P.z*(1-i-j) + o.pts[tri.b].P.z*i + o.pts[tri.c].P.z*j
			p0z = (p0z - o.top) / o.tall
			px := o.pts[tri.a].P.x
			if jb.Show != nil && sw[1] < 1 {
				raw = smooth(((p0z+.06*math.Sin(px/9))-(sw[1]*1.25-.1))*9 + .5)
			}
			if mat.cat == 3 {
				uv := o.uv[id*6:]
				mat.C = mat.C.mix(V{255, 215, 161}, sample(float64(uv[0])*(1-i-j)+float64(uv[2])*i+float64(uv[4])*j, float64(uv[1])*(1-i-j)+float64(uv[3])*i+float64(uv[5])*j))
			}
			a[k] = Pixel{z, wire, d.len, hot, raw, region(tri.ctr, index), n, mat, index}
		})
	}
	buf.z = fit(buf.z, W*H)
	zs := buf.z
	for k := range a {
		zs[k] = float32(a[k].depth)
	}
	type step struct {
		v         V
		d, dx, dy int
		r         float64
	}
	steps := []step{}
	for j := 0; j < 8; j++ {
		sn, cs := math.Sincos(float64(j)*math.Pi/4 + .2)
		for _, r := range []float64{2, 6, 15, 36} {
			dx, dy := int(math.Round(cs*r*zoom)), int(math.Round(sn*r*zoom))
			steps = append(steps, step{V{float64(dx) / zoom, float64(dy) / zoom, 0}, dx + dy*W, dx, dy, r})
		}
	}
	buf.A, buf.B, buf.C = fit(buf.A, W*H), fit(buf.B, W*H), fit(buf.C, W*H)
	A, B, C := buf.A, buf.B, buf.C
	bgA, bgB := V{46, 44, 43}, V{46, 44, 43}
	white := V{255, 255, 255}
	hv := L.plus(V{0, 0, 1}).unit()
	lw := max(1, int(.55*zoom+.5))
	bands(H, func(lo, hi int) {
		for y := lo; y < hi; y++ {
			for x := 0; x < W; x++ {
				i := x + y*W
				p := a[i]
				A[i], B[i], C[i] = bgA.times(1.06-.14*float64(y)/float64(H)), bgB, bgB
				edge, outer := 0., 0.
				for _, d := range [][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}} {
					X, Y := x+d[0]*lw, y+d[1]*lw
					if X < 0 || Y < 0 || X >= W || Y >= H {
						continue
					}
					q := a[Y*W+X]
					if p.depth < -400 {
						continue
					}
					if q.depth < -400 {
						outer = 1
						continue
					}
					if q.mat.cat == 11 && p.mat.cat == 3 {
						continue // no outline round a brow that is drawn upon hair
					}
					dz := p.depth - q.depth
					edge = max(edge, cl((dz-1.5)/6), .46*cl((1-p.n.dot(q.n)-.27)*2))
					if p.owner != q.owner && dz >= 0 && !(p.mat.cat == 8 && q.mat.cat >= 9) {
						edge = max(edge, .5)
					}
				}
				if p.depth < -400 {
					continue
				}
				n, cat, c := p.n, p.mat.cat, p.mat.C
				occ, prev := 0., 0.
				for j, s := range steps {
					X, Y := x+s.dx, y+s.dy
					if X >= 0 && Y >= 0 && X < W && Y < H {
						if q := zs[i+s.d]; q > -400 {
							d := s.v
							d.z = float64(q) - p.depth
							prev = max(prev, max(0., n.dot(d.unit())-.08)*cl(1-math.Abs(d.z)/90))
						}
					}
					if j%4 == 3 {
						occ += prev * .125
						prev = 0
					}
				}
				face := cat == 8 || cat == 1 || cat >= 9
				cp := V{(float64(x)+.5-float64(W)/2)/zoom + jb.Cx, (float64(y)+.5-float64(H)/2)/zoom + jb.Cy, p.depth}
				off := 2.2
				if cat >= 9 {
					off = 5
				}
				l := toL(cp.plus(n.times(off)))
				open := 0.
				for q := 0; q < 9; q++ {
					X, Y := int(l.x)+(q%3-1)*2, int(l.y)+(q/3-1)*2
					if X < 0 || Y < 0 || X >= M || Y >= M || float64(sh[Y*M+X]) < l.z+2.0 {
						open += 1. / 9
					}
				}
				nl := n.dot(L)
				if face {
					nl += .35 // drawn faces stay light to the jaw line: a band of shadow under the chin makes them heavy
				}
				cast := smooth((open - .25) * 2)
				if cat >= 8 {
					cast = .62 + .38*cast // hair throws a light shadow on a face, or it cuts the look in two
				}
				lit := smooth((nl-.02)/.10) * cast
				soft := lit*(.55+.45*cl(nl)) + .0
				t, ok := tint[cat]
				if !ok {
					t = V{.77, .62, .66}
				}
				base := c
				switch {
				case face:
					base = c.mix(V{222, 130, 108}, .25*occ)
				case cat == 3:
					base = c.mix(V{179, 49, 16}, .85*occ)
				case cat == 4:
					base = c.mix(V{22, 13, 15}, .6*occ)
				default:
					base = c.mix(V{185, 103, 72}, .55*occ)
				}
				sp := math.Pow(max(0., n.dot(hv)), 40) * lit
				if cat == 5 {
					base = base.plus(V{70, 70, 50}.times(sp))
				} else if cat == 3 || cat == 4 {
					base = base.plus(V{30, 24, 18}.times(sp))
				}
				col := base.prod(t).mix(base, lit)
				rim := smooth((.36-n.z)*5) * lit
				if !face {
					col = col.mix(white, .16*rim)
				}
				if cat >= 9 {
					edge = 0
				} else if cat == 2 {
					edge *= .3
				} else if cat == 6 {
					edge *= .1
				} else if cat == 8 {
					edge *= .78
				} else {
					edge *= .85
				}
				A[i] = col.mix(V{60, 22, 20}, max(edge, outer))
				line := cl(1.15*SS*.5 + .5 - p.wire)
				if p.raw > 0 {
					f := p.reg.times(.50 + .34*soft + .22*n.z).times(1 - .35*occ)
					f = f.mix(V{16, 15, 18}, (.25+.6*smooth((p.fine-1.5)/6))*line)
					f = f.mix(V{70, 255, 90}, p.hot)
					A[i] = A[i].mix(f, p.raw)
				}
				g := V{88, 104, 150}.times(.62+.38*n.z).mix(V{236, 214, 200}, soft).times(1 - .55*occ).plus(white.times(.10 * sp))
				B[i] = g
				C[i] = g.mix(V{18, 20, 30}, (.14+.68*smooth((p.fine-2)/9))*cl(1.25*SS*.5+.5-p.wire))
			}
		}
	})
	down(A, W, H, jb.Out+"_a.png")
	if jb.Show == nil || jb.Clay > 0 {
		down(B, W, H, jb.Out+"_b.png")
		down(C, W, H, jb.Out+"_c.png")
	}
}

// front says whether a thing hides the one already there. Lashes and brows are drawn upon hair that hangs just before
// them, as they are in drawings: an eye cut off by a lock has no look.
func front(z float64, cat int, was float64, old int) bool {
	if cat == 11 && old == 3 {
		return z+THROUGH > was
	}
	if cat == 3 && old == 11 {
		return z > was+THROUGH
	}
	return z > was
}

func main() {
	readScene()
	readGrow()
	runtime.GOMAXPROCS(10)
	var jobs []Job
	if e := json.NewDecoder(os.Stdin).Decode(&jobs); e != nil {
		panic(e)
	}
	ch := make(chan Job)
	var wg sync.WaitGroup
	for i := 0; i < 1; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := &Buf{}
			for j := range ch {
				shoot(j, buf)
			}
		}()
	}
	for _, j := range jobs {
		ch <- j
	}
	close(ch)
	wg.Wait()
	fmt.Println("拍了", len(jobs))
}
