///|
/// 取特征和识别规则：把文件内容变成编号，再把概率变成最后的类别。
/// 不管模型怎么算。和官方 Python 包 magika 1.0.3（模型 `standard_v3_3`）一致。
///
/// 接法只有两步：
///
/// ```
/// let prediction = match @feature.extract(content) {
///   Ready(prediction) => prediction // 空文件、内容太少：不用跑模型
///   NeedsModel(ids) => @feature.resolve(run_model(ids), mode=HighConfidence)
/// }
/// ```
///
/// - `extract` 给出 2048 个编号，每个是 0 到 255 的字节值，或者表示“没有内容”的 256。
/// - `resolve` 收 214 个概率，顺序就是官方配置里 `target_labels_space` 的顺序。
///
/// `types_gen.mbt` 由 `tools/gen_types.py` 从官方配置生成，不要手改。

///|
/// 要多大把握才相信模型。
pub(all) enum Mode {
  /// 每一类用自己的阈值（默认）
  HighConfidence
  /// 所有类用同一个较低的阈值
  MediumConfidence
  /// 总是相信模型
  BestGuess
}

///|
/// 最后报的类别为什么和模型给的不一样。官方名称依次是
/// `none`、`low_confidence`、`overwrite_map`。
pub(all) enum OverwriteReason {
  NoOverwrite
  LowConfidence
  OverwriteMap
}

///|
/// 一种内容类型。
pub struct ContentType {
  label : String
  mime_type : String
  group : String
  description : String
  extensions : ReadOnlyArray[String]
  is_text : Bool
}

///|
pub struct Prediction {
  /// 模型给的类别；没跑模型时是 `undefined`
  dl : ContentType
  /// 最后报给用户的类别
  output : ContentType
  score : Float
  overwrite_reason : OverwriteReason
}

///|
pub enum Extracted {
  /// 不用跑模型，结果已经定了
  Ready(Prediction)
  /// 要跑模型的编号，长度 2048
  NeedsModel(FixedArray[Int32])
}

///|
/// 把文件内容变成模型的输入；空文件和内容太少的文件直接给结果。
///
/// 只看开头和结尾各 4096 字节：超过 8192 字节的文件，把这两块接起来传进来，
/// 结果和传全部内容一样，不必整个读进内存。
pub fn extract(content : BytesView) -> Extracted {
  if content.length() == 0 {
    return Ready(without_model(type_empty))
  }
  if content.length() >= min_file_size_for_dl {
    let ids = @window.ids(
      content,
      beg_size~,
      end_size~,
      block_size~,
      padding=padding_token,
    )
    // 去掉前面的空白后不足 min_file_size_for_dl 个字节的，也不进模型
    if ids[min_file_size_for_dl - 1] != padding_token {
      return NeedsModel(ids)
    }
  }
  let end = if content.length() < block_size {
    content.length()
  } else {
    block_size
  }
  // 第一块是合法的 UTF-8 就算文本；被块边界切断的字符算不合法
  let guess = try @utf8.decode(content[:end]) catch {
    _ => type_unknown
  } noraise {
    _ => type_txt
  }
  Ready(without_model(guess))
}

///|
fn without_model(output : ContentType) -> Prediction {
  { dl: type_undefined, output, score: 1.0, overwrite_reason: NoOverwrite, }
}

///|
/// 把模型给出的 214 个概率变成结果。长度不对是调用方的错，直接中止。
pub fn resolve(
  scores : ArrayView[Float],
  mode~ : Mode = HighConfidence,
) -> Prediction {
  guard scores.length() == model_types.length() else {
    abort("resolve: scores must have one entry per model label")
  }
  // 并列时取第一个
  let mut best = 0
  for i in 1..<scores.length() {
    if scores[i] > scores[best] {
      best = i
    }
  }
  let dl = model_types[best]
  let score = scores[best]
  let renamed = overwrite(dl)
  let threshold = match mode {
    HighConfidence => high_confidence_threshold(dl.label)
    MediumConfidence => medium_confidence_threshold
    BestGuess => 0.0
  }
  // 按双精度比：单精度里最接近 0.9 的数小于 0.9
  let trusted = score.to_double() >= threshold
  let output = if trusted {
    renamed
  } else if renamed.is_text {
    type_txt
  } else {
    type_unknown
  }
  let overwrite_reason = if output.label == dl.label {
    NoOverwrite
  } else if trusted {
    OverwriteMap
  } else {
    LowConfidence
  }
  { dl, output, score, overwrite_reason, }
}
