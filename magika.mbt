///|
/// 看内容判断文件类型，不看扩展名。和 Google Magika 的 Python 包 1.0.3
/// （模型 `standard_v3_3`）一致。纯 MoonBit，模型权重编在包里，不读任何文件。
///
/// 接口只有一个函数：
///
/// ```
/// let result = @magika.identify(content)
/// result.output.label       // "python"
/// result.output.description // "Python source"
/// result.score              // 0.99…
/// ```
///
/// - `content`：文件的全部内容。只用到开头和结尾各 4096 字节：超过 8192 字节的文件，
///   把这两块接起来传进来，结果和传全部内容一样，不必整个读进内存。
/// - `mode`：要多大把握才相信模型，默认 `HighConfidence`，和官方一致。
/// - `output` 是该报给用户的类别；`dl` 是模型原本给的类别，没跑模型时是 `undefined`。
///   空文件和内容太少的文件不跑模型。
///
/// 第一次需要跑模型时装载权重，之后一直复用。按路径识别（目录、软链接、读文件）
/// 在命令行工具 `cmd/magika` 里，不在这个包里。
pub fn identify(
  content : BytesView,
  mode~ : @feature.Mode = HighConfidence,
) -> @feature.Prediction {
  match @feature.extract(content) {
    Ready(prediction) => prediction
    NeedsModel(ids) => @feature.resolve(model.force().predict(ids), mode~)
  }
}

///|
let model : @lazy.Lazy[@nn.Model] = @lazy.Lazy(() => @nn.Model::load())

///|
pub using @feature {
  type ContentType,
  type Mode,
  type OverwriteReason,
  type Prediction,
}
