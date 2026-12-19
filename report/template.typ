// Gaya IEEE satu kolom: penomoran bagian Romawi, TABEL Romawi di atas, Gambar di bawah, acuan numerik IEEE.
#import "@preview/cetz:0.4.2"

#let serif = ("TeX Gyre Termes", "Times New Roman", "Liberation Serif")
#let fmt(v, d) = {
  let s = str(calc.round(float(v), digits: d))
  let (a, b) = if s.contains(".") { s.split(".") } else { (s, "") }
  let neg = a.starts-with("-") or a.starts-with("−")
  let digits = a.trim("-", at: start).trim("−", at: start)
  let out = ""
  for (i, c) in digits.clusters().enumerate() {
    if i > 0 and calc.rem(digits.len() - i, 3) == 0 { out += "." }
    out += c
  }
  if d > 0 { out += "," + b + "0" * (d - b.len()) }
  if neg { "−" + out } else { out }
}

#let laporan(judul: "", penulis: (), afiliasi: [], abstrak: [], kunci: (), body) = {
  set document(title: judul, author: penulis)
  set page(
    paper: "a4",
    margin: (x: 2.2cm, top: 2.2cm, bottom: 2.2cm),
    header: context if counter(page).get().first() > 1 {
      set text(8pt)
      [Gunawan dan Wibowo: Percepatan Deteksi Anomali 1-NN #h(1fr) #counter(page).display()]
    },
  )
  set text(font: serif, size: 10.5pt, lang: "id", hyphenate: true)
  show math.equation: set text(font: ("TeX Gyre Termes Math", "New Computer Modern Math"))
  show raw: set text(font: "Liberation Mono", size: 0.88em)
  set par(justify: true, first-line-indent: 1em, leading: 0.58em, spacing: 0.58em)
  set math.equation(numbering: "(1)", supplement: [])
  show math.equation.where(block: true): set block(above: 0.9em, below: 0.9em)
  show ref: it => {
    let el = it.element
    if el != none and el.func() == math.equation {
      link(el.location(), numbering("(1)", ..counter(math.equation).at(el.location())))
    } else if el != none and el.func() == heading {
      let n = counter(heading).at(el.location())
      link(el.location(), [Bagian~#numbering("I", n.at(0))#if n.len() > 1 [-#numbering("A", n.at(1))]])
    } else { it }
  }
  set list(indent: 1em, spacing: 0.6em)
  set enum(indent: 1em, spacing: 0.6em, numbering: "1)")

  set heading(numbering: (..n) => {
    let p = n.pos()
    if p.len() == 1 { numbering("I.", ..p) } else if p.len() == 2 { numbering("A.", p.at(1)) } else { numbering("1)", p.at(2)) }
  }, supplement: [Bagian])
  show heading: set text(size: 10.5pt, weight: "regular")
  show heading.where(level: 1): it => {
    set align(center)
    block(above: 1.5em, below: 0.8em, sticky: true, {
      if it.numbering != none { counter(heading).display(it.numbering); h(0.5em) }
      smallcaps(it.body)
    })
  }
  show heading.where(level: 2): it => block(above: 1.1em, below: 0.65em, sticky: true, emph({
    if it.numbering != none { counter(heading).display(it.numbering); h(0.5em) }
    it.body
  }))

  set figure(placement: auto)
  show figure: set block(above: 1.3em, below: 1.3em)
  show figure.where(kind: table): set figure(supplement: [Tabel], numbering: "I")
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.where(kind: image): set figure(supplement: [Gambar])
  show figure.where(kind: table): set block(breakable: false)
  show figure.caption: it => {
    set text(8.5pt)
    set par(first-line-indent: 0em, leading: 0.5em)
    if it.kind == table {
      set align(center)
      block(below: 0.6em, sticky: true, [TABEL #context it.counter.display("I") \ #smallcaps(it.body)])
    } else {
      block(above: 0.7em, width: 94%, align(left, [Gambar #context it.counter.display("1"). #it.body]))
    }
  }
  show table: set text(8.5pt)
  show table: set par(justify: false, first-line-indent: 0em, leading: 0.48em)
  set table(stroke: none, inset: (x: 5pt, y: 3pt))

  align(center, {
    set par(first-line-indent: 0em, justify: false)
    text(19pt, judul, hyphenate: false)
    v(0.9em)
    text(11.5pt, penulis.join(" dan "))
    v(0.15em)
    text(9.5pt, emph(afiliasi))
    v(0.8em)
  })
  show regex("\b([Mm]emory bank|[Bb]rute force|[Dd]ivide and conquer|[Gg]reedy|[Dd]ivide|[Cc]onquer|[Bb]atch|[Tt]ile|[Pp]robe|[Qq]uery|[Ff]loat(32|64)|[Ff]allback)\b"): it => emph(it)
  v(0.3em)
  {
    set text(9.5pt, weight: "bold")
    set par(first-line-indent: 0em)
    [#emph[Abstrak.] #abstrak]
    v(0.5em)
    [#emph[Kata kunci:] #kunci.join(", ").]
  }
  v(0.4em)
  body
}

// Tabel dengan garis horizontal gaya IEEE (ganda di atas, tunggal di bawah judul kolom dan di akhir).
#let tabel(cols, head, rows, al: auto) = table(
  columns: cols,
  align: if al == auto { (x, y) => if x == 0 { left + horizon } else { center + horizon } } else { al },
  table.hline(stroke: 0.5pt), table.hline(stroke: 0.5pt, y: 0),
  table.header(..head.map(h => strong(h)), table.hline(stroke: 0.5pt)),
  ..rows.flatten(),
  table.hline(stroke: 0.5pt),
)

#let cnt-alg = counter("alg")
#let algoritma(judul, masuk, keluar, baris) = {
  cnt-alg.step()
  block(width: 100%, breakable: false, above: 1.2em, below: 1.2em, {
    set text(9.5pt)
    set par(first-line-indent: 0em, justify: false)
    line(length: 100%, stroke: 0.8pt)
    v(-0.35em)
    [*Algoritma #context cnt-alg.display("1")* #h(0.4em) #judul]
    v(-0.35em)
    line(length: 100%, stroke: 0.4pt)
    [*Masukan:* #masuk \ *Keluaran:* #keluar]
    v(0.1em)
    grid(columns: (1.6em, 1fr), row-gutter: 0.5em,
      ..baris.enumerate().map(((i, b)) => (align(right, text(8pt)[#(i + 1):#h(0.5em)]), pad(left: b.at(0) * 1.3em, b.at(1)))).flatten())
    v(-0.2em)
    line(length: 100%, stroke: 0.8pt)
  })
}

#let cnt-prop = counter("prop")
#let proposisi(isi, label: "Proposisi") = {
  cnt-prop.step()
  block(above: 0.9em, below: 0.7em, {
    set par(first-line-indent: 0em)
    [_#label #context cnt-prop.display("1")._ #isi]
  })
}
#let bukti(isi) = block(above: 0.6em, below: 0.9em, { set par(first-line-indent: 0em); [_Bukti._ #isi #h(1fr) #box(width: 0.55em, height: 0.55em, stroke: 0.5pt)] })

// ---------- Simbol diagram alir (ISO 5807), garis alir tanpa mata panah: arah baku atas ke bawah, kiri ke kanan ----------
#let S = 0.6pt + black
#let fc(body, scale: 1) = {
  set text(8.5pt)
  set par(justify: false, first-line-indent: 0em, leading: 0.42em, spacing: 0.42em)
  cetz.canvas(length: 1cm * scale, body)
}
// Teks dipusatkan pada kotak w x h dan diperkecil otomatis bila tidak muat, sehingga tidak pernah keluar dari simbol.
#let isi(x, y, w, h, t) = cetz.draw.content((x, y), box(width: w * 1cm, height: h * 1cm, align(center + horizon, context {
  let ukuran = 8.5pt
  let isi-teks(u) = text(size: u, hyphenate: false, top-edge: "cap-height", bottom-edge: "baseline", t)
  while ukuran > 5pt and (measure(isi-teks(ukuran), width: w * 1cm).height > h * 1cm or measure(isi-teks(ukuran), width: w * 1cm).width > w * 1cm) { ukuran -= 0.25pt }
  isi-teks(ukuran)
})))
#let terminal(x, y, t, w: 2.2, h: 0.6) = { import cetz.draw: *; rect((x - w / 2, y - h / 2), (x + w / 2, y + h / 2), radius: h / 2, stroke: S, fill: white); isi(x, y, w - 0.4, h - 0.15, t) }
#let proses(x, y, t, w: 5, h: 0.8) = { import cetz.draw: *; rect((x - w / 2, y - h / 2), (x + w / 2, y + h / 2), stroke: S, fill: white); isi(x, y, w - 0.5, h - 0.2, t) }
#let data(x, y, t, w: 5, h: 0.8, s: 0.3) = { import cetz.draw: *; line((x - w / 2 + s, y + h / 2), (x + w / 2, y + h / 2), (x + w / 2 - s, y - h / 2), (x - w / 2, y - h / 2), close: true, stroke: S, fill: white); isi(x, y, w - 1.1, h - 0.2, t) }
#let keputusan(x, y, t, w: 4.4, h: 1.7) = { import cetz.draw: *; line((x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y), close: true, stroke: S, fill: white); isi(x, y, w * 0.58, h * 0.42, t) }
#let ulang(x, y, t, w: 5, h: 0.75, c: 0.2) = { import cetz.draw: *; line((x - w / 2, y - h / 2), (x - w / 2, y + h / 2 - c), (x - w / 2 + c, y + h / 2), (x + w / 2 - c, y + h / 2), (x + w / 2, y + h / 2 - c), (x + w / 2, y - h / 2), close: true, stroke: S, fill: white); isi(x, y, w - 0.5, h - 0.2, t) }
#let akhir-ulang(x, y, t, w: 5, h: 0.75, c: 0.2) = { import cetz.draw: *; line((x - w / 2, y + h / 2), (x - w / 2, y - h / 2 + c), (x - w / 2 + c, y - h / 2), (x + w / 2 - c, y - h / 2), (x + w / 2, y - h / 2 + c), (x + w / 2, y + h / 2), close: true, stroke: S, fill: white); isi(x, y, w - 0.5, h - 0.2, t) }
#let konektor(x, y, t) = { import cetz.draw: *; circle((x, y), radius: 0.27, stroke: S, fill: white); content((x, y), t) }
#let garis(..p) = cetz.draw.line(..p, stroke: S)
#let titik(x, y) = cetz.draw.circle((x, y), radius: 0.055, fill: black, stroke: none)
#let teks(x, y, t, a: "center") = cetz.draw.content((x, y), t, anchor: a)
