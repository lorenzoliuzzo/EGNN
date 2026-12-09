// Shared by the report and the deck: numbers from the code, and the drafting marks.
// Compile from the repository root with `--root .` so the paths below resolve.

// Copied from ~/projects/tfim/report/common.typ (branch d3-statics, 2026-12-04); only this
// import path differs.
#import "slides_conf.typ": ink, muted, accent, rule-color

#let numbers = json("../results/numbers.json")

// Decimal places that show the uncertainty to one significant figure.
#let _places(err) = calc.max(0, -calc.floor(calc.log(err, base: 10)))

#let _fixed(x, places) = {
  let s = str(calc.round(x, digits: places))
  if places == 0 { return s }
  let parts = s.split(".")
  let decimals = if parts.len() > 1 { parts.at(1) } else { "" }
  parts.at(0) + "." + decimals + "0" * (places - decimals.len())
}

// `num("statics.hc_inflection.open.N16")` prints 0.91 ± 0.02; a bare number prints with
// `digits` places. A key missing from numbers.json fails the build (and the test), except
// in a draft (`--input draft=1`), which marks it in red so text can precede its run.
#let draft = sys.inputs.at("draft", default: "0") == "1"
#let num(key, digits: 3, sci: false) = {
  if draft and key not in numbers {
    return text(fill: red, weight: "bold")[⟨#key⟩]
  }
  let v = numbers.at(key)
  if sci {
    // Values spanning many decades (variational errors): one-digit mantissa.
    let x = if type(v) == dictionary { v.value } else { v }
    let e = calc.floor(calc.log(calc.abs(x), base: 10))
    let m = calc.round(x / calc.pow(10.0, e), digits: 1)
    return $#str(m) times 10^(#str(e))$
  }
  if type(v) == dictionary {
    let p = _places(v.err)
    $#_fixed(v.value, p) plus.minus #_fixed(v.err, p)$
  } else {
    $#_fixed(v, digits)$
  }
}

// While drafting, each section opens with its storyboard claim in a box; the final text
// states the claim in its first sentence and the box goes.
#let claim(row, body) = block(
  width: 100%,
  inset: (x: 0.8em, y: 0.6em),
  stroke: (left: 2pt + accent),
  fill: rgb("#F7F1EC"),
)[#text(fill: accent, weight: "bold", size: 0.85em)[Row #row] #h(0.4em) #body]
