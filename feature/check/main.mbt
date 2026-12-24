///|
/// 只给 `tools/check_feature.py` 用：从标准输入一行读一个请求，一行写一个回答。
///
/// ```
/// w <beg> <end> <block> <padding> <内容>   指定尺寸取编号
/// x <内容>                                 extract
/// r <模式> <214 个概率>                    resolve
/// ```
///
/// 内容是十六进制（空内容就是空串）；概率是每个单精度数的 32 位模式，各 8 个十六进制字符。
extern "C" fn read_byte() -> Int = "getchar"

///|
/// 读到文件末尾返回 `None`。请求里只有 ASCII。
fn read_line() -> String? {
  let line = StringBuilder::new()
  let mut c = read_byte()
  if c < 0 {
    return None
  }
  while c >= 0 && c != '\n' {
    line.write_char(c.unsafe_to_char())
    c = read_byte()
  }
  Some(line.to_string())
}

///|
fn hex_digit(c : UInt16) -> Int {
  let c = c.to_int()
  if c >= 'a' {
    c - 'a' + 10
  } else {
    c - '0'
  }
}

///|
fn unhex(text : String) -> Bytes {
  Bytes::makei(text.length() / 2, i => {
    (hex_digit(text[2 * i]) * 16 + hex_digit(text[2 * i + 1])).to_byte()
  })
}

///|
fn join_ids(ids : FixedArray[Int]) -> String {
  let out = StringBuilder::new()
  for i in 0..<ids.length() {
    if i > 0 {
      out.write_char(',')
    }
    out.write_string(ids[i].to_string())
  }
  out.to_string()
}

///|
fn show_type(t : @feature.ContentType) -> String {
  let extensions = StringBuilder::new()
  for i in 0..<t.extensions.length() {
    if i > 0 {
      extensions.write_char(',')
    }
    extensions.write_string(t.extensions[i])
  }
  "\{t.label}\t\{t.mime_type}\t\{t.group}\t\{t.description}\t\{extensions.to_string()}\t\{t.is_text}"
}

///|
fn show(p : @feature.Prediction) -> String {
  let reason = match p.overwrite_reason {
    NoOverwrite => "none"
    LowConfidence => "low_confidence"
    OverwriteMap => "overwrite_map"
  }
  "\{show_type(p.dl)}\t\{show_type(p.output)}\t\{p.score.reinterpret_as_uint()}\t\{reason}"
}

///|
fn answer(fields : Array[String]) -> String raise {
  match fields {
    ["w", beg, end, block, padding, content] =>
      join_ids(
        @window.ids(
          unhex(content),
          beg_size=@string.parse_int(beg),
          end_size=@string.parse_int(end),
          block_size=@string.parse_int(block),
          padding=@string.parse_int(padding),
        ),
      )
    ["x", content] =>
      match @feature.extract(unhex(content)) {
        Ready(p) => "R\t\{show(p)}"
        NeedsModel(ids) => "M\t\{join_ids(ids)}"
      }
    ["r", mode, bits] => {
      let mode : @feature.Mode = match mode {
        "high_confidence" => HighConfidence
        "medium_confidence" => MediumConfidence
        "best_guess" => BestGuess
        _ => fail("unknown mode")
      }
      let raw = unhex(bits)
      let scores = Array::makei(raw.length() / 4, i => {
        let mut word = 0
        for j in 0..<4 {
          word = (word << 8) | raw[4 * i + j].to_int()
        }
        Float::reinterpret_from_int(word)
      })
      show(@feature.resolve(scores, mode~))
    }
    _ => fail("unknown request")
  }
}

///|
fn main {
  while read_line() is Some(line) {
    let fields = [for field in line.split(" ") => field.to_owned()]
    let reply = answer(fields) catch { e => "error\t\{e}" }
    println(reply)
  }
}
