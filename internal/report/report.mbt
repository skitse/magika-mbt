///|
/// 命令行工具的输出：同一个结果排成文本、自定义格式、JSON、带颜色。
/// 只拼字符串，不碰文件。写法照 magika 1.0.3 自带的命令行（rust/cli/src/main.rs）。
pub(all) enum Outcome {
  /// 按内容识别出来的
  Content(@feature.Prediction)
  /// 目录、软链接
  Inode(@feature.ContentType)
  /// 读不了
  Failed(message~ : String, status~ : String)
}

///|
/// 出错时没有类别，各个字段都填 `error`。
fn output_type(outcome : Outcome) -> @feature.ContentType? {
  match outcome {
    Content(p) => Some(p.output)
    Inode(t) => Some(t)
    Failed(..) => None
  }
}

///|
fn score_of(outcome : Outcome) -> Float {
  match outcome {
    Content(p) => p.score
    _ => 1.0
  }
}

///|
/// 保留 `digits` 位小数，一半时取偶。单精度数乘 100 或 1000 在双精度里没有舍入误差。
fn fixed(value : Float, digits : Int32) -> String {
  let mut scale = 1
  for _ in 0..<digits {
    scale *= 10
  }
  let exact = value.to_double() * scale.to_double()
  let mut n = exact.to_int()
  let rest = exact - n.to_double()
  if rest > 0.5 || (rest == 0.5 && n % 2 == 1) {
    n += 1
  }
  let fraction = (n % scale).to_string()
  "\{n / scale}.\{"0".repeat(digits - fraction.length())}\{fraction}"
}

///|
/// 不带格式参数时用的模板。
pub fn default_template(mime~ : Bool, label~ : Bool, score~ : Bool) -> String {
  let what = if mime { "%m" } else if label { "%l" } else { "%d (%g)" }
  let percent = if score { " %S" } else { "" }
  "%p: \{what}%b\{percent}"
}

///|
fn placeholder(
  out : StringBuilder,
  c : Char,
  path : String,
  outcome : Outcome,
) -> Unit {
  let t = output_type(outcome)
  match c {
    'p' => out.write_string(path)
    'l' =>
      match t {
        Some(t) => out.write_string(t.label)
        None => out.write_string("error")
      }
    'd' =>
      match (t, outcome) {
        (Some(t), _) => out.write_string(t.description)
        (None, Failed(message~, ..)) => out.write_string(message)
        _ => ()
      }
    'g' =>
      match t {
        Some(t) => out.write_string(t.group)
        None => out.write_string("error")
      }
    'm' =>
      match t {
        Some(t) => out.write_string(t.mime_type)
        None => out.write_string("error")
      }
    'e' => {
      out.write_char('[')
      if t is Some(t) {
        for i in 0..<t.extensions.length() {
          if i > 0 {
            out.write_char(',')
          }
          out.write_string(t.extensions[i])
        }
      }
      out.write_char(']')
    }
    's' => out.write_string(fixed(score_of(outcome), 2))
    'S' => {
      let percent : Float = (100.0 : Float) * score_of(outcome)
      out.write_string("\{percent.to_int()}%")
    }
    'b' =>
      if outcome is Content(p) && p.overwrite_reason is LowConfidence {
        out.write_string(
          " [Low-confidence model best-guess: \{p.dl.description} (\{p.dl.group}), score=\{fixed(p.score, 3)}]",
        )
      }
    _ => out.write_char(c)
  }
}

///|
/// 展开 `--format` 的模板。末尾单独的 `%` 丢掉。
pub fn text(path : String, outcome : Outcome, template : String) -> String {
  let out = StringBuilder()
  let mut percent = false
  for c in template {
    if percent {
      placeholder(out, c, path, outcome)
      percent = false
    } else if c == '%' {
      percent = true
    } else {
      out.write_char(c)
    }
  }
  out.to_string()
}

///|
fn type_json(t : @feature.ContentType) -> Json {
  // 键按字母顺序放，官方的输出是这个顺序
  Json::object({
    "description": Json::string(t.description),
    "extensions": Json::array([ for e in t.extensions => Json::string(e) ]),
    "group": Json::string(t.group),
    "is_text": Json::boolean(t.is_text),
    "label": Json::string(t.label),
    "mime_type": Json::string(t.mime_type),
  })
}

///|
/// 分数截到三位小数（按单精度算），整数要带 `.0`。
fn score_json(score : Float) -> Json {
  let thousandths : Float = score * (1000.0 : Float)
  let cut : Float = thousandths.trunc() / (1000.0 : Float)
  let value = cut.to_double()
  let digits = value.to_string()
  let repr = if digits.contains(".") || digits.contains("e") {
    digits
  } else {
    "\{digits}.0"
  }
  Json::number(value, repr~)
}

///|
/// 一个结果的 JSON。`undefined` 是没跑模型时 `dl` 填的类型。
/// `indent` 为 0 时排成一行。
pub fn json(
  path : String,
  outcome : Outcome,
  undefined~ : @feature.ContentType,
  indent~ : Int32,
) -> String {
  let result = match outcome {
    Failed(status~, ..) => Json::object({ "status": Json::string(status) })
    Content(p) => ok_json(p.dl, p.output, p.score)
    Inode(t) => ok_json(undefined, t, 1.0)
  }
  Json::object({ "path": Json::string(path), "result": result }).stringify(
    indent~,
  )
}

///|
fn ok_json(
  dl : @feature.ContentType,
  output : @feature.ContentType,
  score : Float,
) -> Json {
  Json::object({
    "status": Json::string("ok"),
    "value": Json::object({
      "dl": type_json(dl),
      "output": type_json(output),
      "score": score_json(score),
    }),
  })
}

///|
/// 按类别分组上色。终端不支持真彩色时换成最接近的 16 色。
pub fn paint(line : String, outcome : Outcome, truecolor~ : Bool) -> String {
  let style = match output_type(outcome) {
    None => "1;31"
    Some(t) => {
      // 真彩色、16 色里最接近的、要不要加粗
      let (rgb, basic, bold) = match t.group {
        "application" => ("244;63;94", "91", "")
        "archive" => ("245;158;11", "33", "")
        "audio" => ("132;204;22", "33", "")
        "code" => ("139;92;246", "94", "")
        "document" => ("59;130;246", "94", "")
        "executable" => ("236;72;153", "35", "")
        "image" => ("6;182;212", "36", "")
        "video" => ("16;185;129", "36", "")
        _ => ("204;204;204", "37", "1;")
      }
      let color = if truecolor { "38;2;\{rgb}" } else { basic }
      "\{bold}\{color}"
    }
  }
  "\u{1b}[\{style}m\{line}\u{1b}[0m"
}
