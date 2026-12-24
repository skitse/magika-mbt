///|
fn main {
  let model = @nn.Model::load()
  for arg in @env.args() {
    if !arg.has_prefix("x:") {
      continue
    }
    let content = Bytes::makei((arg.length() - 2) / 2, i => {
      (hex(arg, 2 + i * 2) * 16 + hex(arg, 3 + i * 2)).to_byte()
    })
    for
      mode in [
        @feature.HighConfidence,
        @feature.MediumConfidence,
        @feature.BestGuess,
      ] {
      let p = match @feature.extract(content) {
        Ready(p) => p
        NeedsModel(ids) => @feature.resolve(model.predict(ids), mode~)
      }
      println(
        "R \{p.dl.label} \{p.output.label} \{p.score.reinterpret_as_uint()}",
      )
    }
  }
}

///|
fn hex(s : String, i : Int32) -> Int32 {
  let c = s[i].to_int()
  if c <= '9' {
    c - '0'
  } else {
    c - 'a' + 10
  }
}
